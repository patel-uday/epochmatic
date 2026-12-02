from __future__ import annotations

import json
import sqlite3
import uuid

from .config import home
from .util import now

TERMINAL = {"complete", "failed", "cancelled"}


class Store:
    def __init__(self):
        self.conn = sqlite3.connect(home() / "state.sqlite3", timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, created TEXT, updated TEXT,
          state TEXT, spec TEXT, detail TEXT DEFAULT '{}');
        CREATE TABLE IF NOT EXISTS segments(id TEXT PRIMARY KEY, job_id TEXT, provider TEXT,
          created TEXT, state TEXT, reservation REAL, handle TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, job_id TEXT, at TEXT,
          kind TEXT, message TEXT);
        """)
        self.conn.commit()

    def create(self, spec: dict, state="queued") -> str:
        job_id = uuid.uuid4().hex[:12]
        with self.conn:
            self.conn.execute(
                "INSERT INTO jobs VALUES(?,?,?,?,?,?)",
                (job_id, now(), now(), state, json.dumps(spec), "{}"),
            )
        return job_id

    def job(self, job_id: str) -> dict:
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown job ID")
        return self._decode(row)

    @staticmethod
    def _decode(row) -> dict:
        result = dict(row)
        for field in ("spec", "detail", "handle"):
            if field in result:
                result[field] = json.loads(result[field] or "{}")
        return result

    def jobs(self) -> list[dict]:
        return [self._decode(r) for r in self.conn.execute("SELECT * FROM jobs ORDER BY created")]

    def update(self, job_id: str, state=None, **detail):
        job = self.job(job_id)
        job["detail"].update(detail)
        with self.conn:
            self.conn.execute(
                "UPDATE jobs SET state=?,updated=?,detail=? WHERE id=?",
                (state or job["state"], now(), json.dumps(job["detail"]), job_id),
            )

    def event(self, job_id: str, kind: str, message: str):
        with self.conn:
            self.conn.execute(
                "INSERT INTO events(job_id,at,kind,message) VALUES(?,?,?,?)", (job_id, now(), kind, message)
            )

    def events(self, job_id: str, limit=30) -> list[dict]:
        return [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM events WHERE job_id=? ORDER BY seq DESC LIMIT ?", (job_id, limit)
            )
        ][::-1]

    def segments(self, job_id=None, active=False) -> list[dict]:
        clauses, args = [], []
        if job_id:
            clauses.append("job_id=?")
            args.append(job_id)
        if active:
            clauses.append("state IN ('launching','running','uncertain','collecting')")
        query = "SELECT * FROM segments" + (" WHERE " + " AND ".join(clauses) if clauses else "")
        return [self._decode(r) for r in self.conn.execute(query + " ORDER BY created", args)]

    def reserve(
        self, job_id: str, provider: str, reservation: float, capacity: float, slots: int, detail: dict
    ) -> str | None:
        # One transaction prevents oversubscription by competing commands/controllers.
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            active = self.segments(active=True)
            used = sum(s["reservation"] for s in active if s["provider"] == provider)
            count = sum(s["provider"] == provider for s in active)
            if any(s["job_id"] == job_id for s in active) or count >= slots or used + reservation > capacity:
                self.conn.rollback()
                return None
            sid = uuid.uuid4().hex[:16]
            self.conn.execute(
                "INSERT INTO segments VALUES(?,?,?,?,?,?,?,?)",
                (sid, job_id, provider, now(), "launching", reservation, "{}", json.dumps(detail)),
            )
            self.conn.commit()
            return sid
        except BaseException:
            self.conn.rollback()
            raise

    def segment_update(self, sid, state=None, handle=None, **detail):
        segment = next(s for s in self.segments() if s["id"] == sid)
        segment["detail"].update(detail)
        with self.conn:
            self.conn.execute(
                "UPDATE segments SET state=?,handle=?,detail=? WHERE id=?",
                (
                    state or segment["state"],
                    json.dumps(handle if handle is not None else segment["handle"]),
                    json.dumps(segment["detail"]),
                    sid,
                ),
            )
