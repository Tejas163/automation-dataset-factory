import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .orchestrator import OrchestratorConfig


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


class TrainingRegistry:
    def __init__(self, db_path: str = "training_registry.db"):
        if db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = os.path.abspath(db_path)
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        conn = _get_conn(self.db_path)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS training_registry (
                run_id TEXT PRIMARY KEY,
                base_model TEXT NOT NULL,
                lora_rank INTEGER DEFAULT 0,
                learning_rate REAL DEFAULT 0.0,
                epochs INTEGER DEFAULT 0,
                batch_size INTEGER DEFAULT 0,
                gradient_accumulation INTEGER DEFAULT 0,
                sequence_length INTEGER DEFAULT 0,
                optimizer TEXT DEFAULT '',
                scheduler TEXT DEFAULT '',
                hardware_profile TEXT DEFAULT '',
                best_checkpoint_path TEXT DEFAULT '',
                final_checkpoint_path TEXT DEFAULT '',
                training_duration_seconds REAL DEFAULT 0.0,
                validation_loss REAL DEFAULT 0.0,
                validation_perplexity REAL DEFAULT 0.0,
                benchmark_score REAL DEFAULT 0.0,
                benchmark_accuracy REAL DEFAULT 0.0,
                total_steps INTEGER DEFAULT 0,
                tokens_processed INTEGER DEFAULT 0,
                samples_per_second REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS training_checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER DEFAULT 0,
                path TEXT NOT NULL,
                loss REAL DEFAULT 0.0,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES training_registry(run_id)
            );
        """)
        conn.commit()

    def register_training(self, run_id: str, config: OrchestratorConfig) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        conn = _get_conn(self.db_path)
        conn.execute(
            """INSERT OR REPLACE INTO training_registry
               (run_id, base_model, lora_rank, learning_rate, epochs, batch_size,
                gradient_accumulation, sequence_length, optimizer, scheduler,
                hardware_profile, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id, config.model_name_or_path, config.lora_r, config.learning_rate,
                config.num_train_epochs, config.batch_size, config.gradient_accumulation_steps,
                config.max_seq_length, "adamw_torch", "cosine",
                config.hardware_profile, now, now,
            ),
        )
        conn.commit()
        return {"run_id": run_id, "base_model": config.model_name_or_path, "created_at": now}

    def update_training_result(self, run_id: str, validation_loss: float = 0.0,
                                benchmark_score: float = 0.0, total_steps: int = 0,
                                tokens_processed: int = 0, samples_per_second: float = 0.0,
                                training_duration: float = 0.0,
                                best_checkpoint: str = "", final_checkpoint: str = ""):
        now = datetime.now(timezone.utc).isoformat()
        conn = _get_conn(self.db_path)
        conn.execute(
            """UPDATE training_registry SET
               validation_loss=?, benchmark_score=?, total_steps=?,
               tokens_processed=?, samples_per_second=?, training_duration_seconds=?,
               best_checkpoint_path=?, final_checkpoint_path=?, updated_at=?
               WHERE run_id=?""",
            (validation_loss, benchmark_score, total_steps, tokens_processed,
             samples_per_second, training_duration, best_checkpoint, final_checkpoint,
             now, run_id),
        )
        conn.commit()

    def log_checkpoint(self, run_id: str, step: int, path: str, loss: float = 0.0):
        conn = _get_conn(self.db_path)
        conn.execute(
            "INSERT INTO training_checkpoints (run_id, step, path, loss, timestamp) VALUES (?, ?, ?, ?, ?)",
            (run_id, step, path, loss, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()

    def get_training(self, run_id: str) -> Optional[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        row = conn.execute("SELECT * FROM training_registry WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        checkpoints = conn.execute(
            "SELECT * FROM training_checkpoints WHERE run_id = ? ORDER BY step ASC",
            (run_id,),
        ).fetchall()
        result["checkpoints"] = [dict(c) for c in checkpoints]
        return result

    def list_trainings(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        rows = conn.execute(
            "SELECT * FROM training_registry ORDER BY created_at DESC LIMIT ?", (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_best_checkpoint(self, run_id: str) -> Optional[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        row = conn.execute(
            "SELECT * FROM training_checkpoints WHERE run_id = ? ORDER BY loss ASC LIMIT 1",
            (run_id,),
        ).fetchone()
        return dict(row) if row else None

    def delete_training(self, run_id: str):
        conn = _get_conn(self.db_path)
        conn.execute("DELETE FROM training_checkpoints WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM training_registry WHERE run_id = ?", (run_id,))
        conn.commit()
