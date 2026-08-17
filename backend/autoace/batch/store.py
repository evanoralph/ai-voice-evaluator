"""SQLite persistence for batches and per-file statuses."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("autoace.batch.store")

STATUSES = ("Pending", "Processing", "Completed", "Failed")


class BatchStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init()
        logger.info("batch_store_init db=%s", self.db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    root_path TEXT NOT NULL,
                    current_file TEXT,
                    validation_json TEXT,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    result_json TEXT,
                    meta_json TEXT,
                    FOREIGN KEY(batch_id) REFERENCES batches(id)
                );
                """
            )

    def create_batch(self, root_path: Path) -> str:
        batch_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO batches (id, created_at, status, root_path) VALUES (?, ?, ?, ?)",
                (batch_id, now, "Pending", str(root_path)),
            )
        logger.info("batch_created id=%s root=%s", batch_id, root_path)
        return batch_id

    def set_validation(self, batch_id: str, validation: dict) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE batches SET validation_json=? WHERE id=?",
                (json.dumps(validation), batch_id),
            )
        logger.info("batch_validation_saved id=%s", batch_id)

    def add_files(self, batch_id: str, names: list[str], failed: list[tuple[str, str]]) -> None:
        with self._lock, self._connect() as conn:
            for name in names:
                conn.execute(
                    "INSERT INTO files (batch_id, name, status) VALUES (?, ?, ?)",
                    (batch_id, name, "Pending"),
                )
            for name, err in failed:
                conn.execute(
                    "INSERT INTO files (batch_id, name, status, error) VALUES (?, ?, ?, ?)",
                    (batch_id, name, "Failed", err),
                )
        logger.info("batch_files_added id=%s pending=%s failed=%s", batch_id, len(names), len(failed))

    def set_batch_status(self, batch_id: str, status: str, current_file: str | None = None, error: str | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE batches SET status=?, current_file=?, error=? WHERE id=?",
                (status, current_file, error, batch_id),
            )
        logger.info("batch_status id=%s status=%s current=%s", batch_id, status, current_file)

    def set_file_status(self, batch_id: str, name: str, status: str, error: str | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE files SET status=?, error=? WHERE batch_id=? AND name=?",
                (status, error, batch_id, name),
            )
        logger.info("file_status batch=%s name=%s status=%s error=%s", batch_id, name, status, error)

    def set_file_result(self, batch_id: str, name: str, result: dict, meta: dict) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE files SET status=?, result_json=?, meta_json=?, error=NULL WHERE batch_id=? AND name=?",
                ("Completed", json.dumps(result), json.dumps(meta), batch_id, name),
            )
        logger.info("file_completed batch=%s name=%s", batch_id, name)

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
            if not row:
                return None
            files = conn.execute("SELECT * FROM files WHERE batch_id=? ORDER BY id", (batch_id,)).fetchall()
        files_d = [dict(f) for f in files]
        for f in files_d:
            if f.get("result_json"):
                f["result"] = json.loads(f["result_json"])
            if f.get("meta_json"):
                f["meta"] = json.loads(f["meta_json"])
        done = sum(1 for f in files_d if f["status"] in ("Completed", "Failed"))
        total = len(files_d)
        batch = dict(row)
        if batch.get("validation_json"):
            batch["validation"] = json.loads(batch["validation_json"])
        batch["files"] = files_d
        batch["processed"] = done
        batch["total"] = total
        batch["percent"] = int(100 * done / total) if total else 0
        return batch

    def list_results(self, batch_id: str) -> list[dict]:
        batch = self.get_batch(batch_id)
        if not batch:
            return []
        out = []
        for f in batch["files"]:
            if f["status"] == "Completed" and f.get("result"):
                out.append({"name": f["name"], "result_json": f["result"]})
        return out
