import json
import sqlite3
from contextlib import closing

from app.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY,
    created TEXT DEFAULT CURRENT_TIMESTAMP,
    filename TEXT, source TEXT,
    tb_score REAL, uncertainty REAL, result TEXT,
    reasons TEXT, per_model TEXT,
    review_label INTEGER, review_note TEXT, reviewed_at TEXT,
    exported INTEGER DEFAULT 0
)"""


def connect():
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def _row(r) -> dict:
    d = dict(r)
    d["reasons"] = json.loads(d["reasons"] or "[]")
    d["per_model"] = json.loads(d["per_model"] or "{}")
    return d


def save(filename: str, source: str, out: dict) -> int:
    with closing(connect()) as con, con:
        cur = con.execute(
            "INSERT INTO scans (filename, source, tb_score, uncertainty, result, reasons, per_model)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (filename, source, out["tb_score"], out["uncertainty"], out["result"],
             json.dumps(out["reasons"]), json.dumps(out["per_model"])),
        )
        return cur.lastrowid


def get(scan_id: int):
    with closing(connect()) as con:
        r = con.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return _row(r) if r else None


def recent(limit: int = 30) -> list:
    with closing(connect()) as con:
        return [_row(r) for r in con.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,))]


def review(scan_id: int, label: int, note: str) -> bool:
    with closing(connect()) as con, con:
        cur = con.execute(
            "UPDATE scans SET review_label = ?, review_note = ?, reviewed_at = CURRENT_TIMESTAMP,"
            " exported = 0 WHERE id = ?",
            (label, note, scan_id),
        )
        return cur.rowcount == 1


def to_export() -> list:
    with closing(connect()) as con:
        return [_row(r) for r in con.execute(
            "SELECT * FROM scans WHERE review_label IS NOT NULL AND exported = 0")]


def mark_exported(ids: list) -> None:
    with closing(connect()) as con, con:
        con.executemany("UPDATE scans SET exported = 1 WHERE id = ?", [(i,) for i in ids])