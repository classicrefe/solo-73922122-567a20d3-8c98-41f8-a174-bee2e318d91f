"""Pydantic 请求/响应模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TempoIn(BaseModel):
    tick: int = Field(..., ge=0, description="变速点拍格（第 0 格为谱首）")
    bpm: int = Field(..., ge=1, description="该点起的整数 BPM")


class NoteIn(BaseModel):
    start_tick: int = Field(..., ge=0)
    end_tick: int = Field(..., ge=1)
    midi_pitch: int = Field(..., ge=0, le=127)


class ScoreCreateIn(BaseModel):
    total_ticks: int = Field(..., gt=0, description="总拍格（含起不含止）")
    tempos: list[TempoIn] = Field(..., min_length=1)
    notes: list[NoteIn] = Field(default_factory=list)


class TempoRevisionIn(BaseModel):
    """只改速度：给出原谱号与新速度表，发新谱号；旧号仍按原谱取音。"""

    base_score_id: str = Field(..., min_length=1)
    tempos: list[TempoIn] = Field(..., min_length=1)


class NoteOut(BaseModel):
    start_tick: int
    end_tick: int
    midi_pitch: int


class TempoOut(BaseModel):
    tick: int
    bpm: int


class ScoreOut(BaseModel):
    score_id: str
    total_ticks: int
    duration_seconds: float
    tempos: list[TempoOut]
    notes: list[NoteOut]


class ScoreSummaryOut(BaseModel):
    score_id: str
    total_ticks: int
    duration_seconds: float
    derived_from: str | None = None
