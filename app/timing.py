"""速度表与拍格 -> 绝对时长的换算。

所有时长都用 :class:`fractions.Fraction` 精确表示，避免浮点漂移；
到样点层再按题目要求向下取整（或对音符边界用向上取整）。
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

TICKS_PER_QUARTER = 480
MAX_SCORE_SECONDS = 3600  # 整谱最长一小时


@dataclass(frozen=True)
class TempoPoint:
    tick: int
    bpm: int


class TempoMap:
    """不可变速度表，提供拍格到谱首累计时长的精确换算。"""

    def __init__(self, points: Iterable[TempoPoint]):
        pts = tuple(points)
        if not pts:
            raise ValueError("速度表不能为空")
        if pts[0].tick != 0:
            raise ValueError("速度表必须从第 0 格开始")
        for prev, cur in zip(pts, pts[1:]):
            if cur.tick <= prev.tick:
                raise ValueError("速度表拍格必须严格递增")
            if cur.bpm < 1:
                raise ValueError("BPM 必须为正整数")
        if pts[0].bpm < 1:
            raise ValueError("BPM 必须为正整数")
        self.points: tuple[TempoPoint, ...] = pts
        self._ticks = [p.tick for p in pts]
        # 每个变速点处的累计时长（Fraction）
        cum: list[Fraction] = [Fraction(0)]
        for i in range(1, len(pts)):
            prev, cur = pts[i - 1], pts[i]
            seconds_per_tick = Fraction(60, prev.bpm * TICKS_PER_QUARTER)
            cum.append(cum[-1] + (cur.tick - prev.tick) * seconds_per_tick)
        self._cum = cum

    @property
    def total_points(self) -> int:
        return len(self.points)

    def time_at(self, tick: int) -> Fraction:
        """从谱首（第 0 格、时刻 0）到 ``tick`` 的累计时长（秒，精确分数）。"""
        if tick < 0:
            raise ValueError("拍格不能为负")
        i = bisect.bisect_right(self._ticks, tick) - 1
        point = self.points[i]
        seconds_per_tick = Fraction(60, point.bpm * TICKS_PER_QUARTER)
        return self._cum[i] + (tick - point.tick) * seconds_per_tick


def validate_score_payload(
    total_ticks: int,
    tempos: Sequence[TempoPoint],
    note_ranges: Sequence[tuple[int, int, int]],
) -> TempoMap:
    """校验整谱输入，返回构建好的 :class:`TempoMap`；不合法时抛 ValueError。

    ``note_ranges`` 元素为 ``(start_tick, end_tick, midi_pitch)``，
    区间均为含起格、不含止格。
    """
    if total_ticks <= 0:
        raise ValueError("总拍格 total_ticks 必须为正整数")
    if not tempos:
        raise ValueError("速度表不能为空")
    if tempos[0].tick != 0:
        raise ValueError("速度表必须从第 0 格开始")
    for prev, cur in zip(tempos, tempos[1:]):
        if cur.tick <= prev.tick:
            raise ValueError("速度表拍格必须严格递增且不可重复")
    if tempos[-1].tick >= total_ticks:
        raise ValueError("变速点必须位于总拍格之内（不含终止格）")
    for p in tempos:
        if p.bpm < 1:
            raise ValueError("BPM 必须为正整数")

    tmap = TempoMap(tempos)
    total_seconds = tmap.time_at(total_ticks)
    if total_seconds > MAX_SCORE_SECONDS:
        raise ValueError(
            f"整谱时长 {float(total_seconds):.3f}s 超过一小时上限 "
            f"{MAX_SCORE_SECONDS}s"
        )

    for idx, (start, end, pitch) in enumerate(note_ranges):
        if start < 0 or end <= start or end > total_ticks:
            raise ValueError(
                f"第 {idx} 个音符区间非法：需满足 0 <= start_tick < "
                f"end_tick <= total_ticks（{start=}, {end=}, {total_ticks=}）"
            )
        if not 0 <= pitch <= 127:
            raise ValueError(f"第 {idx} 个音符 MIDI 音高须在 0..127 之间")
    return tmap
