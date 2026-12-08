"""固定音色加法合成，输出 16 kHz 单声道 PCM16。

关键不变量
----------
所有振荡器相位都以"谱首全局样点序号 n"为自变量计算
（``phase = 2*pi*f*n/SR``），而不是在缓冲区内逐样本累加相位。
因此：

* 长音跨越变速点时，振荡器相位始终从原起音连续（频率由该拍格处的
  BPM 决定，速度只改变拍格->时间映射，不会重置相位）；
* 长音落在选段开头时，延续原起音的相位，不会在选段边界重新过零；
* 相邻选段各自合成的 PCM 直接拼接，与一次取同样范围逐位相同。

实现上每个音符只在其实际激活的局部区间内分配工作数组，
静音段与稀疏谱的开销极低，整段一小时也可渲染。
"""

from __future__ import annotations

import io
import math
import wave
from fractions import Fraction
from typing import Sequence

import numpy as np

from .timing import TempoMap

SAMPLE_RATE = 16_000

# 固定音色：基波 + 二/三/四/五次谐波，增益归一为 1。
_HARMONICS: tuple[tuple[int, float], ...] = (
    (1, 1.0),
    (3, 0.45),
    (2, 0.25),
    (4, 0.12),
    (5, 0.055),
)
_gain_sum = sum(g for _, g in _HARMONICS)
_HARMONICS = tuple((h, g / _gain_sum) for h, g in _HARMONICS)

_ATTACK_SAMPLES = max(1, round(0.005 * SAMPLE_RATE))   # 5 ms 起音
_RELEASE_SAMPLES = max(1, round(0.010 * SAMPLE_RATE))  # 10 ms 释音
_TWO_PI = 2.0 * math.pi


def _floor_samples(time_seconds: Fraction) -> int:
    """累计时长向下取整到样点。"""
    return math.floor(time_seconds * SAMPLE_RATE)


def _note_frequency(midi_pitch: int) -> float:
    """十二平均律，A4 = MIDI 69 = 440 Hz。"""
    return 440.0 * 2.0 ** ((midi_pitch - 69) / 12.0)


def render_segment(
    tmap: TempoMap,
    notes: Sequence[tuple[int, int, int]],
    start_tick: int,
    end_tick: int,
    total_ticks: int,
) -> np.ndarray:
    """渲染选段 [start_tick, end_tick)，返回 int16 一维数组。

    静音同样占用时长：缓冲区长度由选段时间跨度唯一决定。
    区间为含起格、不含止格。
    """
    if not 0 <= start_tick < end_tick <= total_ticks:
        raise ValueError("选段区间非法，需满足 0 <= start_tick < end_tick <= total_ticks")

    t_start = tmap.time_at(start_tick)
    t_end = tmap.time_at(end_tick)
    n0 = _floor_samples(t_start)
    # 段长 = 两端"累计时长向下取整到样点"之差：
    # 相邻段 [a,b)、[b,c) 长度之和恒等于整段 [a,c)，
    # 这是"按速度表计算累计时长，再向下取整到样点"的直接推论。
    length = _floor_samples(t_end) - n0
    if length <= 0:
        length = 1

    # float32 混音：同一全局样点在任意选段窗口中按相同音符顺序累加，
    # 结果确定，跨段拼接仍逐位一致；内存比 float64 减半。
    mix = np.zeros(length, dtype=np.float32)

    for note_start, note_end, pitch in notes:
        if note_end <= start_tick or note_start >= end_tick:
            continue  # 与选段无交集

        on_time = tmap.time_at(note_start)
        off_time = tmap.time_at(note_end)
        # 起：累计时长向下取整；止排他上界取 ceil（Fraction 精确运算）：
        # 止刻恰为整样点时该样点不含（含起不含止），非整样点时含此前最后一个样点。
        n_on = _floor_samples(on_time)
        n_off = math.ceil(off_time * SAMPLE_RATE)

        # 夹到当前选段对应的全局样点窗口 [n0, n0 + length)
        lo = max(n_on, n0)
        hi = min(n_off, n0 + length)
        if lo >= hi:
            continue
        local_lo, local_hi = lo - n0, hi - n0
        global_idx = np.arange(lo, hi, dtype=np.int64)  # 相对谱首的全局样点序号

        # 用全局样点序号算相位：任意选段内同一样点得到完全相同的值。
        freq = _note_frequency(pitch)
        voice = np.zeros(hi - lo, dtype=np.float32)
        for harmonic, gain in _HARMONICS:
            phase = _TWO_PI * freq * harmonic * global_idx / SAMPLE_RATE
            voice += np.float32(gain) * np.sin(phase.astype(np.float32))

        # 包络只取决于"距原起音的样点数"，跨段渲染结果一致。
        attack = _ATTACK_SAMPLES
        release = _RELEASE_SAMPLES
        note_len = n_off - n_on
        if note_len < attack + release:
            half = note_len // 2
            attack = max(1, half)
            release = max(1, note_len - attack)
        since_onset = global_idx - n_on
        env = np.ones(hi - lo, dtype=np.float32)
        rise = since_onset < attack
        env[rise] = np.maximum(since_onset[rise], 0) / attack
        fall_pos = n_off - global_idx
        fall = fall_pos < release
        env[fall] = np.minimum(env[fall], np.maximum(fall_pos[fall], 0) / release)

        mix[local_lo:local_hi] += voice * env

    # 多音叠加后限幅，再四舍五入到 PCM16（rint 是确定的银行家舍入）。
    # 分块转换避免为整段再分配一份等长浮点临时数组。
    np.clip(mix, -1.0, 1.0, out=mix)
    pcm = np.empty(length, dtype=np.int16)
    block_size = 1_000_000
    for lo in range(0, length, block_size):
        hi = min(lo + block_size, length)
        pcm[lo:hi] = np.rint(mix[lo:hi] * 32767.0).astype(np.int16)
    return pcm


def encode_wav(pcm: np.ndarray) -> bytes:
    """把 int16 单声道样点编码为 16 kHz PCM16 WAV（小端；本机小端时零拷贝）。"""
    buffer = io.BytesIO()
    frames = pcm.tobytes() if pcm.dtype.byteorder in ("<", "|") else pcm.astype("<i2").tobytes()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(frames)
    return buffer.getvalue()
