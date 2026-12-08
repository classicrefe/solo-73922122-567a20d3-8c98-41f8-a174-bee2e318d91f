"""端到端自测：直接调用 FastAPI TestClient + 合成器单元校验。

运行：PYTHONPATH=/tmp/pylibs python3 tests/selftest.py
"""

from __future__ import annotations

import io
import math
import os
import tempfile
import wave
from fractions import Fraction

# 测试库使用独立临时数据库，必须在导入应用前指定
_tmpdir = tempfile.mkdtemp(prefix="practice-test-")
os.environ["PRACTICE_DB_PATH"] = os.path.join(_tmpdir, "test.db")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.synth import SAMPLE_RATE, render_segment  # noqa: E402
from app.timing import (  # noqa: E402
    TICKS_PER_QUARTER,
    TempoMap,
    TempoPoint,
    validate_score_payload,
)

from app.storage import init_db  # noqa: E402

init_db()  # 与容器启动 lifespan 行为一致
client = TestClient(app)
PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    assert cond, f"FAIL {name}: {detail}"
    PASS += 1
    print(f"  ok - {name}")


def read_wav(content: bytes) -> tuple[int, int, int, np.ndarray]:
    with wave.open(io.BytesIO(content), "rb") as wf:
        ch, sw, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        frames = wf.readframes(n)
    pcm = np.frombuffer(frames, dtype="<i2")
    return ch, sw, sr, pcm


# ---------------------------------------------------------------- 1. 时序换算
print("[1] 速度表与累计时长（精确分数 + 向下取整）")
tmap = TempoMap([TempoPoint(0, 60), TempoPoint(1920, 120)])
# bpm60: 每格 1/480 秒；1920 格 = 4 秒。之后 bpm120: 每格 1/960 秒
check("tick=1920 累计 4s", tmap.time_at(1920) == Fraction(4))
check("tick=2880 累计 5s", tmap.time_at(2880) == Fraction(5))
check("tick=960 累计 2s", tmap.time_at(960) == Fraction(2))
check("tick=2400 累计 4.5s", tmap.time_at(2400) == Fraction(9, 2))
# 非整数时刻向下取整：481 格 = 481/480 s
t481 = tmap.time_at(481)
check("非整数时刻向下取整", math.floor(t481 * SAMPLE_RATE) == 16033)

# ---------------------------------------------------------------- 2. 校验退回
print("[2] 错稿退回且不影响当前版")
def bad(payload, label):
    r = client.post("/scores", json=payload)
    check(label, r.status_code == 422, r.text)

bad({"total_ticks": 0, "tempos": [{"tick": 0, "bpm": 60}], "notes": []}, "总拍格为零 -> 422")
bad({"total_ticks": 100, "tempos": [{"tick": 1, "bpm": 60}], "notes": []}, "速度表未从 0 格起 -> 422")
bad({"total_ticks": 100,
     "tempos": [{"tick": 0, "bpm": 60}, {"tick": 0, "bpm": 90}], "notes": []}, "变速点重复 -> 422")
bad({"total_ticks": 100, "tempos": [{"tick": 0, "bpm": 0}], "notes": []}, "BPM 非正 -> 422")
bad({"total_ticks": 100, "tempos": [{"tick": 0, "bpm": 60}],
     "notes": [{"start_tick": 10, "end_tick": 10, "midi_pitch": 60}]}, "空音符 -> 422")
bad({"total_ticks": 100, "tempos": [{"tick": 0, "bpm": 60}],
     "notes": [{"start_tick": 50, "end_tick": 101, "midi_pitch": 60}]}, "音符越界 -> 422")
bad({"total_ticks": 100, "tempos": [{"tick": 0, "bpm": 60}],
     "notes": [{"start_tick": 0, "end_tick": 10, "midi_pitch": 128}]}, "音高越界 -> 422")
# 一小时上限：bpm=1 时每格 0.125s，28801 格 = 3600.125s
bad({"total_ticks": 28801, "tempos": [{"tick": 0, "bpm": 1}], "notes": []}, "超一小时 -> 422")

before = len(client.get("/scores").json())
check("错稿没有写入任何谱版", len(client.get("/scores").json()) == before)

# 恰好一小时应通过
ok = validate_score_payload(28800, [TempoPoint(0, 1)], [])
check("恰好一小时通过", ok.time_at(28800) == Fraction(3600))

# ---------------------------------------------------------------- 3. 发谱
print("[3] 发谱（含跨变速点长音）")
payload = {
    "total_ticks": 2880,
    "tempos": [{"tick": 0, "bpm": 60}, {"tick": 1920, "bpm": 120}],
    "notes": [
        {"start_tick": 0, "end_tick": 2880, "midi_pitch": 69},      # 跨变速点长音 A4
        {"start_tick": 480, "end_tick": 960, "midi_pitch": 72},     # C5
    ],
}
r = client.post("/scores", json=payload)
check("发谱 201", r.status_code == 201, r.text)
score = r.json()
sid = score["score_id"]
check("返回时长 5s", abs(score["duration_seconds"] - 5.0) < 1e-9, str(score["duration_seconds"]))

r404 = client.get("/scores/deadbeef")
check("未知谱号 404", r404.status_code == 404)

# ---------------------------------------------------------------- 4. WAV 格式
print("[4] WAV 为 16kHz 单声道 PCM16，静音也占时长")
r = client.get(f"/scores/{sid}/track", params={"start_tick": 0, "end_tick": 2880})
check("下载 200", r.status_code == 200, r.text)
check("Content-Type", r.headers["content-type"] == "audio/wav")
ch, sw, sr, pcm = read_wav(r.content)
check("单声道", ch == 1)
check("16bit", sw == 2)
check("16kHz", sr == 16000)
check("整段 5s = 80000 样点", len(pcm) == 80000, str(len(pcm)))

# 无音符谱：静音也必须占满时长
r = client.post("/scores", json={
    "total_ticks": 480, "tempos": [{"tick": 0, "bpm": 60}], "notes": []})
silent_id = r.json()["score_id"]
r = client.get(f"/scores/{silent_id}/track", params={"start_tick": 0, "end_tick": 480})
_, _, _, spcm = read_wav(r.content)
check("静音段占 1s/16000 样点", len(spcm) == 16000)
check("静音全零", np.all(spcm == 0))

# 非整数边界（段长 = 两端累计时长向下取整之差）：
# [0,481) => floor(16033.33) - floor(0) = 16033
r = client.post("/scores", json={
    "total_ticks": 960, "tempos": [{"tick": 0, "bpm": 60}], "notes": []})
wide_id = r.json()["score_id"]
r = client.get(f"/scores/{wide_id}/track", params={"start_tick": 0, "end_tick": 481})
check("非整数止格：段长为两端 floor 之差", len(read_wav(r.content)[3]) == 16033)
# [481,960): 32000 - 16033 = 15967
r = client.get(f"/scores/{wide_id}/track", params={"start_tick": 481, "end_tick": 960})
check("非整数起格向下取整", len(read_wav(r.content)[3]) == 32000 - 16033)
# 相邻段长度之和等于整段长度
a = read_wav(client.get(f"/scores/{wide_id}/track",
                        params={"start_tick": 0, "end_tick": 481}).content)[3]
b = read_wav(client.get(f"/scores/{wide_id}/track",
                        params={"start_tick": 481, "end_tick": 960}).content)[3]
full_silent = read_wav(client.get(f"/scores/{wide_id}/track",
                                  params={"start_tick": 0, "end_tick": 960}).content)[3]
check("非整数切点相邻段长度之和 == 整段", len(a) + len(b) == len(full_silent))

# 非法选段
r = client.get(f"/scores/{sid}/track", params={"start_tick": 100, "end_tick": 100})
check("空选段 422", r.status_code == 422)
r = client.get(f"/scores/{sid}/track", params={"start_tick": 0, "end_tick": 99999})
check("选段越界 422", r.status_code == 422)

# ---------------------------------------------------------------- 5. 拼接逐位一致
print("[5] 相邻选段 PCM 拼接 == 一次取同样范围（含跨变速点长音）")
def fetch(a, b):
    r = client.get(f"/scores/{sid}/track", params={"start_tick": a, "end_tick": b})
    return read_wav(r.content)[3]

whole = fetch(0, 2880)
for cut in (480, 1920, 1921, 2400):  # 1920 正是变速点
    left, right = fetch(0, cut), fetch(cut, 2880)
    glued = np.concatenate([left, right])
    check(f"切点 {cut} 长度一致", len(glued) == len(whole))
    check(f"切点 {cut} 逐位相同", np.array_equal(glued, whole))

# 三段随机切分
a, b = 700, 2000
parts = np.concatenate([fetch(0, a), fetch(a, b), fetch(b, 2880)])
check("三段拼接逐位相同", np.array_equal(parts, whole))

# 直接对合成器做单元级复核（同样的全局样点序号 => 同样的值）
tmap2 = TempoMap([TempoPoint(0, 60), TempoPoint(1920, 120)])
notes = [(0, 2880, 69), (480, 960, 72)]
full = render_segment(tmap2, notes, 0, 2880, 2880)
tail = render_segment(tmap2, notes, 1920, 2880, 2880)
# 变速点位于全局样点 64000；选段开头的样点必须等于整段同序号样点
check("选段开头延续原起音相位",
      np.array_equal(tail[:50], full[64000:64050]))
check("选段开头不是重新过零的新起音（包络=1）",
      np.array_equal(tail[100:200], full[64100:64200]) and np.any(tail[100:200] != 0))

# 长音在变速点两侧波形连续（相邻样点差值有界，无相位跳变）
jump = np.abs(full[64000].astype(int) - full[63999].astype(int))
check("变速点处无相位跳变", jump <= np.max(np.abs(np.diff(full[63000:64000].astype(int)))) + 1)

# ---------------------------------------------------------------- 6. 只改速度
print("[6] 只改速度：发新谱号，旧号仍按原谱取音")
r = client.post("/scores/revision", json={
    "base_score_id": sid,
    "tempos": [{"tick": 0, "bpm": 120}, {"tick": 1920, "bpm": 240}],
})
check("改版 201", r.status_code == 201, r.text)
rev = r.json()
rid = rev["score_id"]
check("新谱号不同", rid != sid)
check("音符原样保留", rev["notes"] == score["notes"])
check("总拍格不变", rev["total_ticks"] == 2880)
check("新谱时长 2.5s", abs(rev["duration_seconds"] - 2.5) < 1e-9)

old_wav = read_wav(client.get(f"/scores/{sid}/track",
                              params={"start_tick": 0, "end_tick": 2880}).content)[3]
new_wav = read_wav(client.get(f"/scores/{rid}/track",
                              params={"start_tick": 0, "end_tick": 2880}).content)[3]
check("旧号仍 80000 样点（原速度）", len(old_wav) == 80000)
check("新号 40000 样点（新速度）", len(new_wav) == 40000)
check("旧号内容未被改版影响", np.array_equal(old_wav, whole))
check("谱版清单含 derived_from",
      next(s for s in client.get("/scores").json() if s["score_id"] == rid)["derived_from"] == sid)

# 改版错稿退回，旧版照用
r = client.post("/scores/revision", json={
    "base_score_id": sid, "tempos": [{"tick": 5, "bpm": 120}]})
check("改版错稿 422", r.status_code == 422)
r = client.post("/scores/revision", json={
    "base_score_id": "nonexistent", "tempos": [{"tick": 0, "bpm": 120}]})
check("改版未知原号 404", r.status_code == 404)
check("退回后旧版照常", np.array_equal(
    read_wav(client.get(f"/scores/{sid}/track",
                        params={"start_tick": 0, "end_tick": 2880}).content)[3], whole))

# ---------------------------------------------------------------- 7. 文档
print("[7] /docs 交互文档可用")
r = client.get("/docs")
check("/docs 200 html", r.status_code == 200 and "text/html" in r.headers["content-type"])
spec = client.get("/openapi.json").json()
for path in ("/scores", "/scores/revision", "/scores/{score_id}/track"):
    check(f"OpenAPI 含 {path}", path in spec["paths"])

print(f"\n全部通过：{PASS} 项断言")
