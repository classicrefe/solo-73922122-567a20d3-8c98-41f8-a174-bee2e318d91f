"""FastAPI 跟练音轨接口。

接口一览（详见 /docs 交互文档）：

* ``POST /scores``                 发谱（错稿 422 退回，不影响当前版）
* ``POST /scores/revision``        只改速度：交原谱号 + 新速度表，发新谱号
* ``GET  /scores``                 谱版清单
* ``GET  /scores/{score_id}``      谱版详情
* ``GET  /scores/{score_id}/track``  下载选段 16 kHz 单声道 PCM16 WAV
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse

from .models import (
    NoteOut,
    ScoreCreateIn,
    ScoreOut,
    ScoreSummaryOut,
    TempoOut,
    TempoRevisionIn,
)
from .storage import get_conn, init_db, insert_score, list_scores, load_score
from .synth import SAMPLE_RATE, encode_wav, render_segment
from .timing import TempoMap, TempoPoint, validate_score_payload


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="合奏跟练音轨接口",
    description=(
        "谱务录入总拍格、从第 0 格起的整数 BPM 速度表和各音起止拍格；"
        "凭谱号任选一段下载 16 kHz 单声道 PCM16 WAV。"
        "所有区间均为含起格、不含止格。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(ValueError)
async def value_error_handler(_request, exc: ValueError) -> JSONResponse:
    # 业务校验失败统一为 422 退回
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _build_score_out(
    score_id: str,
    total_ticks: int,
    tmap: TempoMap,
    notes: list[tuple[int, int, int]],
) -> ScoreOut:
    return ScoreOut(
        score_id=score_id,
        total_ticks=total_ticks,
        duration_seconds=float(tmap.time_at(total_ticks)),
        tempos=[TempoOut(tick=p.tick, bpm=p.bpm) for p in tmap.points],
        notes=[
            NoteOut(start_tick=s, end_tick=e, midi_pitch=m) for s, e, m in notes
        ],
    )


@app.post("/scores", response_model=ScoreOut, status_code=201)
def create_score(payload: ScoreCreateIn) -> ScoreOut:
    tempos = [TempoPoint(t.tick, t.bpm) for t in payload.tempos]
    notes = [(n.start_tick, n.end_tick, n.midi_pitch) for n in payload.notes]
    # 先全量校验：错稿在此抛错，数据库不写入任何内容
    tmap = validate_score_payload(payload.total_ticks, tempos, notes)
    with get_conn() as conn:
        score_id = insert_score(conn, payload.total_ticks, tempos, notes)
    return _build_score_out(score_id, payload.total_ticks, tmap, notes)


@app.post("/scores/revision", response_model=ScoreOut, status_code=201)
def revise_tempos(payload: TempoRevisionIn) -> ScoreOut:
    """只改速度：沿用原谱的总拍格与音符，新速度表生成新谱号，旧号不变。"""
    with get_conn() as conn:
        loaded = load_score(conn, payload.base_score_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="原谱号不存在")
        total_ticks, _old_tempos, notes = loaded
        new_tempos = [TempoPoint(t.tick, t.bpm) for t in payload.tempos]
        # 新速度表同样全量校验（含一小时上限），失败则旧版照常可用
        tmap = validate_score_payload(total_ticks, new_tempos, notes)
        score_id = insert_score(
            conn, total_ticks, new_tempos, notes,
            derived_from=payload.base_score_id,
        )
    return _build_score_out(score_id, total_ticks, tmap, notes)


@app.get("/scores", response_model=list[ScoreSummaryOut])
def get_score_list() -> list[ScoreSummaryOut]:
    with get_conn() as conn:
        rows = list_scores(conn)
        result = []
        for r in rows:
            loaded = load_score(conn, r["score_id"])
            assert loaded is not None
            total_ticks, tempos, _notes = loaded
            tmap = TempoMap(tempos)
            result.append(
                ScoreSummaryOut(
                    score_id=r["score_id"],
                    total_ticks=total_ticks,
                    duration_seconds=float(tmap.time_at(total_ticks)),
                    derived_from=r["derived_from"],
                )
            )
    return result


@app.get("/scores/{score_id}", response_model=ScoreOut)
def get_score(score_id: str) -> ScoreOut:
    with get_conn() as conn:
        loaded = load_score(conn, score_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="谱号不存在")
        total_ticks, tempos, notes = loaded
    tmap = TempoMap(tempos)
    return _build_score_out(score_id, total_ticks, tmap, notes)


@app.get("/scores/{score_id}/track")
def download_track(
    score_id: str,
    start_tick: int = Query(..., ge=0, description="选段起拍格（含）"),
    end_tick: int = Query(..., ge=1, description="选段止拍格（不含）"),
) -> Response:
    with get_conn() as conn:
        loaded = load_score(conn, score_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail="谱号不存在")
        total_ticks, tempos, notes = loaded
    tmap = TempoMap(tempos)
    try:
        pcm = render_segment(tmap, notes, start_tick, end_tick, total_ticks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    wav_bytes = encode_wav(pcm)
    filename = f"{score_id}_{start_tick}_{end_tick}.wav"
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "sample_rate_hz": str(SAMPLE_RATE)}
