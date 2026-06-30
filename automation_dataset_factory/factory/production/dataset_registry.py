import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4


_LOCAL = threading.local()


def _get_conn(db_path: str) -> sqlite3.Connection:
    current = getattr(_LOCAL, "conn", None)
    current_path = getattr(_LOCAL, "db_path", None)
    if current is not None and current_path == db_path:
        return current
    if current is not None:
        try:
            current.close()
        except Exception:
            pass
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    _LOCAL.conn = conn
    _LOCAL.db_path = db_path
    return conn


def close_connection():
    current = getattr(_LOCAL, "conn", None)
    if current is not None:
        try:
            current.close()
        except Exception:
            pass
    _LOCAL.conn = None
    _LOCAL.db_path = None


class DatasetRegistry:
    def __init__(self, db_path: str = "datasets/index.db"):
        if db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = os.path.abspath(db_path)
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        conn = _get_conn(self.db_path)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                record_count INTEGER DEFAULT 0,
                token_count INTEGER DEFAULT 0,
                domain_histogram TEXT DEFAULT '{}',
                backend_histogram TEXT DEFAULT '{}',
                difficulty_histogram TEXT DEFAULT '{}',
                task_family_histogram TEXT DEFAULT '{}',
                quality_stats TEXT DEFAULT '{}',
                metadata_json TEXT DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_datasets_sha256 ON datasets(sha256);
        """)
        conn.commit()

    def _compute_hash(self, path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def register_dataset(self, path: str, record_count: int = 0, token_count: int = 0,
                         domain_histogram: Optional[Dict[str, int]] = None,
                         backend_histogram: Optional[Dict[str, int]] = None,
                         difficulty_histogram: Optional[Dict[str, int]] = None,
                         task_family_histogram: Optional[Dict[str, int]] = None,
                         quality_stats: Optional[Dict[str, Any]] = None,
                         metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        abs_path = os.path.abspath(path)
        sha256 = self._compute_hash(abs_path) if os.path.exists(abs_path) else ""
        dataset_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        conn = _get_conn(self.db_path)
        conn.execute(
            """INSERT INTO datasets (id, sha256, path, created_at, record_count, token_count,
               domain_histogram, backend_histogram, difficulty_histogram,
               task_family_histogram, quality_stats, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                dataset_id, sha256, abs_path, now, record_count, token_count,
                json.dumps(domain_histogram or {}),
                json.dumps(backend_histogram or {}),
                json.dumps(difficulty_histogram or {}),
                json.dumps(task_family_histogram or {}),
                json.dumps(quality_stats or {}),
                json.dumps(metadata or {}),
            ),
        )
        conn.commit()
        return {"id": dataset_id, "sha256": sha256, "path": abs_path, "created_at": now, "record_count": record_count}

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            return None
        return dict(row)

    def find_by_hash(self, sha256: str) -> Optional[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        row = conn.execute("SELECT * FROM datasets WHERE sha256 = ?", (sha256,)).fetchone()
        if row is None:
            return None
        return dict(row)

    def find_by_path(self, path: str) -> Optional[Dict[str, Any]]:
        abs_path = os.path.abspath(path)
        conn = _get_conn(self.db_path)
        row = conn.execute("SELECT * FROM datasets WHERE path = ?", (abs_path,)).fetchone()
        if row is None:
            return None
        return dict(row)

    def list_datasets(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def update_stats(self, dataset_id: str, record_count: Optional[int] = None, token_count: Optional[int] = None):
        conn = _get_conn(self.db_path)
        updates = []
        params = []
        if record_count is not None:
            updates.append("record_count = ?")
            params.append(record_count)
        if token_count is not None:
            updates.append("token_count = ?")
            params.append(token_count)
        if updates:
            params.append(dataset_id)
            conn.execute(f"UPDATE datasets SET {', '.join(updates)} WHERE id = ?", tuple(params))
            conn.commit()

    def delete_dataset(self, dataset_id: str):
        conn = _get_conn(self.db_path)
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        conn.commit()

    def scan_jsonl_stream(self, path: str) -> Dict[str, Any]:
        abs_path = os.path.abspath(path)
        if not os.path.exists(abs_path):
            return {"error": f"File not found: {abs_path}"}
        from ..ir.models import SFTRecord, SFTMetadata
        record_count = 0
        token_estimate = 0
        domains: Dict[str, int] = {}
        backends: Dict[str, int] = {}
        difficulties: Dict[str, int] = {}
        task_families: Dict[str, int] = {}
        quality_scores: list = []
        with open(abs_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record_count += 1
                try:
                    d = json.loads(line)
                    md = d.get("metadata", {}) or {}
                    dom = d.get("domain", "") or md.get("domain", "") or "unknown"
                    domains[dom] = domains.get(dom, 0) + 1
                    bk = md.get("backend", "") or "unknown"
                    backends[bk] = backends.get(bk, 0) + 1
                    diff = d.get("difficulty", "") or md.get("curriculum_level", "") or "INTERMEDIATE"
                    difficulties[diff] = difficulties.get(diff, 0) + 1
                    tf = md.get("task_family", "") or d.get("task", "") or "unknown"
                    task_families[tf] = task_families.get(tf, 0) + 1
                    qs = md.get("quality_score", 1.0)
                    quality_scores.append(qs)
                    token_estimate += len(str(d.get("instruction", ""))) // 4
                    token_estimate += len(str(d.get("output", ""))) // 4
                except (json.JSONDecodeError, KeyError):
                    pass
        quality_stats = {}
        if quality_scores:
            quality_stats["count"] = len(quality_scores)
            quality_stats["mean"] = round(sum(quality_scores) / len(quality_scores), 4)
            quality_stats["min"] = round(min(quality_scores), 4)
            quality_stats["max"] = round(max(quality_scores), 4)
        return self.register_dataset(
            path=abs_path,
            record_count=record_count,
            token_count=token_estimate,
            domain_histogram=domains,
            backend_histogram=backends,
            difficulty_histogram=difficulties,
            task_family_histogram=task_families,
            quality_stats=quality_stats,
        )
