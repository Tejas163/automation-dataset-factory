import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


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


class EvaluationRegistry:
    def __init__(self, db_path: str = "evaluation_registry.db"):
        if db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = os.path.abspath(db_path)
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        conn = _get_conn(self.db_path)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS evaluation_registry (
                run_id TEXT PRIMARY KEY,
                planning_accuracy REAL DEFAULT 0.0,
                backend_generation_accuracy REAL DEFAULT 0.0,
                repair_accuracy REAL DEFAULT 0.0,
                translation_accuracy REAL DEFAULT 0.0,
                execution_prediction REAL DEFAULT 0.0,
                graph_reasoning REAL DEFAULT 0.0,
                security_review REAL DEFAULT 0.0,
                tool_selection REAL DEFAULT 0.0,
                latency_ms REAL DEFAULT 0.0,
                tokens_per_second REAL DEFAULT 0.0,
                memory_usage_mb REAL DEFAULT 0.0,
                overall_score REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                details_json TEXT DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS evaluation_backend_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                backend TEXT NOT NULL,
                accuracy REAL DEFAULT 0.0,
                precision REAL DEFAULT 0.0,
                recall REAL DEFAULT 0.0,
                f1 REAL DEFAULT 0.0,
                latency_ms REAL DEFAULT 0.0,
                num_samples INTEGER DEFAULT 0,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES evaluation_registry(run_id)
            );
        """)
        conn.commit()

    def register_evaluation(self, run_id: str, results: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        overall = results.get("overall", {})
        per_backend = results.get("results", {})
        conn = _get_conn(self.db_path)
        conn.execute(
            """INSERT OR REPLACE INTO evaluation_registry
               (run_id, planning_accuracy, backend_generation_accuracy, repair_accuracy,
                translation_accuracy, execution_prediction, graph_reasoning,
                security_review, tool_selection, latency_ms, tokens_per_second,
                memory_usage_mb, overall_score, created_at, updated_at, details_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                overall.get("planning_accuracy", 0.0),
                overall.get("backend_generation_accuracy", 0.0),
                overall.get("repair_accuracy", 0.0),
                overall.get("translation_accuracy", 0.0),
                overall.get("execution_prediction", 0.0),
                overall.get("graph_reasoning", 0.0),
                overall.get("security_review", 0.0),
                overall.get("tool_selection", 0.0),
                overall.get("latency_ms", 0.0),
                overall.get("tokens_per_second", 0.0),
                overall.get("memory_usage_mb", 0.0),
                overall.get("overall_score", 0.0),
                now, now, json.dumps(per_backend),
            ),
        )
        for backend_key, br in per_backend.items():
            if isinstance(br, dict):
                conn.execute(
                    """INSERT INTO evaluation_backend_scores
                       (run_id, backend, accuracy, precision, recall, f1, latency_ms, num_samples, timestamp)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id, backend_key,
                        br.get("overall_accuracy", br.get("accuracy", 0.0)),
                        br.get("precision", 0.0), br.get("recall", 0.0),
                        br.get("f1", 0.0), br.get("latency_ms", 0.0),
                        br.get("num_samples", 0), now,
                    ),
                )
        conn.commit()
        return {"run_id": run_id, "overall_score": overall.get("overall_score", 0.0), "created_at": now}

    def get_evaluation(self, run_id: str) -> Optional[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        row = conn.execute("SELECT * FROM evaluation_registry WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        backends = conn.execute(
            "SELECT * FROM evaluation_backend_scores WHERE run_id = ?", (run_id,),
        ).fetchall()
        result["backend_scores"] = [dict(b) for b in backends]
        return result

    def list_evaluations(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = _get_conn(self.db_path)
        rows = conn.execute(
            "SELECT * FROM evaluation_registry ORDER BY created_at DESC LIMIT ?", (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_best_by_metric(self, metric: str = "overall_score", limit: int = 10) -> List[Dict[str, Any]]:
        valid_metrics = {"overall_score", "planning_accuracy", "repair_accuracy",
                         "translation_accuracy", "execution_prediction",
                         "graph_reasoning", "security_review", "tool_selection"}
        if metric not in valid_metrics:
            metric = "overall_score"
        conn = _get_conn(self.db_path)
        rows = conn.execute(
            f"SELECT * FROM evaluation_registry ORDER BY {metric} DESC LIMIT ?", (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_evaluation(self, run_id: str):
        conn = _get_conn(self.db_path)
        conn.execute("DELETE FROM evaluation_backend_scores WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM evaluation_registry WHERE run_id = ?", (run_id,))
        conn.commit()
