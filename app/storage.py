"""SQLite 谱版存储。

谱版一经写入即不可变：改速度只会插入一条新谱版，旧谱号仍按原谱取音。
错稿在校验阶段就被拒绝，不会写入任何数据，当前版不受影响。
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import contextmanager
from typing import Iterator, Sequence

from .timing import TempoPoint

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scores (
    score_id      TEXT PRIMARY KEY,
    total_ticks   INTEGER NOT NULL,
    derived_from  TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS tempos (
    score_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    tick     INTEGER NOT NULL,
    bpm      INTEGER NOT NULL,
    PRIMARY KEY (score_id, position)
);
CREATE TABLE IF NOT EXISTS notes (
    score_id    TEXT NOT NULL,
    position    INTEGER NOT NULL,
    start_tick  INTEGER NOT NULL,
    end_tick    INTEGER NOT NULL,
    midi_pitch  INTEGER NOT NULL,
    PRIMARY KEY (score_id, position)
);
"""


def default_db_path() -> str:
    return os.environ.get("PRACTICE_DB_PATH", "/data/practice.db")


def _connect(db_path: str) -> sqlite3.Connection:
    directory = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db(db_path: str | None = None) -> None:
    path = db_path or default_db_path()
    conn = _connect(path)
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()


@contextmanager
def get_conn(db_path: str | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or default_db_path()
    conn = _connect(path)
    try:
        yield conn
    finally:
        conn.close()


def insert_score(
    conn: sqlite3.Connection,
    total_ticks: int,
    tempos: Sequence[TempoPoint],
    notes: Sequence[tuple[int, int, int]],
    derived_from: str | None = None,
) -> str:
    """在单个事务内写入完整谱版，返回新谱号。"""
    score_id = uuid.uuid4().hex
    try:
        conn.execute(
            "INSERT INTO scores(score_id, total_ticks, derived_from) VALUES (?, ?, ?)",
            (score_id, total_ticks, derived_from),
        )
        conn.executemany(
            "INSERT INTO tempos(score_id, position, tick, bpm) VALUES (?, ?, ?, ?)",
            [(score_id, i, p.tick, p.bpm) for i, p in enumerate(tempos)],
        )
        conn.executemany(
            "INSERT INTO notes(score_id, position, start_tick, end_tick, midi_pitch)"
            " VALUES (?, ?, ?, ?, ?)",
            [(score_id, i, s, e, m) for i, (s, e, m) in enumerate(notes)],
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return score_id


def load_score(
    conn: sqlite3.Connection, score_id: str
) -> tuple[int, list[TempoPoint], list[tuple[int, int, int]]] | None:
    row = conn.execute(
        "SELECT total_ticks FROM scores WHERE score_id = ?", (score_id,)
    ).fetchone()
    if row is None:
        return None
    total_ticks = int(row["total_ticks"])
    tempo_rows = conn.execute(
        "SELECT tick, bpm FROM tempos WHERE score_id = ? ORDER BY position",
        (score_id,),
    ).fetchall()
    note_rows = conn.execute(
        "SELECT start_tick, end_tick, midi_pitch FROM notes"
        " WHERE score_id = ? ORDER BY position",
        (score_id,),
    ).fetchall()
    tempos = [TempoPoint(int(r["tick"]), int(r["bpm"])) for r in tempo_rows]
    notes = [
        (int(r["start_tick"]), int(r["end_tick"]), int(r["midi_pitch"]))
        for r in note_rows
    ]
    return total_ticks, tempos, notes


def list_scores(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT score_id, total_ticks, derived_from FROM scores ORDER BY created_at"
        ).fetchall()
    )
