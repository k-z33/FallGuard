"""SQLite event log and audit trail."""
import sqlite3
import threading
import time
from pathlib import Path


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, "
                             "camera TEXT, kind TEXT, ack_by TEXT, ack_ts REAL)")
            self._db.execute("CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, ts REAL, "
                             "user TEXT, action TEXT)")

    def add_event(self, camera: str, kind: str) -> int:
        with self._lock, self._db:
            return self._db.execute("INSERT INTO events(ts,camera,kind) VALUES(?,?,?)",
                                    (time.time(), camera, kind)).lastrowid

    def events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
            return [dict(r) for r in rows]

    def fall_times(self, since: float) -> list[float]:
        with self._lock:
            rows = self._db.execute("SELECT ts FROM events WHERE kind='FALL' AND ts>=?", (since,))
            return [r["ts"] for r in rows]

    def has_open_alarm(self) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM events WHERE kind IN ('FALL','HELP','NO_RESPONSE') "
                                    "AND ack_by IS NULL").fetchone() is not None

    def acknowledge(self, event_id: int, user: str) -> bool:
        with self._lock, self._db:
            done = self._db.execute("UPDATE events SET ack_by=?, ack_ts=? WHERE id=? AND ack_by IS NULL",
                                    (user, time.time(), event_id)).rowcount
            if done:
                self._db.execute("INSERT INTO audit(ts,user,action) VALUES(?,?,?)",
                                 (time.time(), user, f"ack event {event_id}"))
            return bool(done)

    def audit(self, user: str, action: str):
        with self._lock, self._db:
            self._db.execute("INSERT INTO audit(ts,user,action) VALUES(?,?,?)", (time.time(), user, action))
