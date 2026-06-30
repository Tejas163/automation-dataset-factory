import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


_LOCAL = threading.local()


def _get_connection(db_path: str) -> sqlite3.Connection:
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
    conn.execute("PRAGMA foreign_keys=ON")
    _LOCAL.conn = conn
    _LOCAL.db_path = db_path
    return conn


def close_connection():
    """Close the thread-local database connection.

    Closes and clears the active SQLite connection for the current thread,
    releasing any associated resources.
    """
    current = getattr(_LOCAL, "conn", None)
    if current is not None:
        try:
            current.close()
        except Exception:
            pass
    _LOCAL.conn = None
    _LOCAL.db_path = None


class ExperimentDatabase:
    """Manages the experiment tracking database via SQLite.

    Provides CRUD operations for experiments, runs, metrics, and artifacts
    stored in a local SQLite database.

    Attributes:
        db_path: Absolute path to the SQLite database file.
    """

    def __init__(self, db_path: str = "experiments.db"):
        if db_path == ":memory:":
            self.db_path = ":memory:"
        else:
            self.db_path = os.path.abspath(db_path)
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        conn = _get_connection(self.db_path)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                tags TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                config_json TEXT DEFAULT '{}',
                metrics_json TEXT DEFAULT '{}',
                hardware_json TEXT DEFAULT '{}',
                loss_history TEXT DEFAULT '[]',
                eval_history TEXT DEFAULT '[]',
                checkpoint_history TEXT DEFAULT '[]',
                artifacts_json TEXT DEFAULT '[]',
                git_commit_hash TEXT DEFAULT '',
                dataset_id TEXT DEFAULT '',
                dataset_hash TEXT DEFAULT '',
                tokens_processed INTEGER DEFAULT 0,
                samples_per_second REAL DEFAULT 0.0,
                start_time TEXT,
                end_time TEXT,
                elapsed_seconds REAL DEFAULT 0.0,
                base_model TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived INTEGER DEFAULT 0,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id)
            );
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER DEFAULT 0,
                key TEXT NOT NULL,
                value REAL NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                path TEXT NOT NULL,
                type TEXT NOT NULL,
                size_bytes INTEGER DEFAULT 0,
                hash TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                metadata_json TEXT DEFAULT '{}',
                FOREIGN KEY (run_id) REFERENCES runs(id)
            );
            CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
            CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id);
            CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);
        """)
        conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute a SQL query and return the cursor.

        Args:
            sql: SQL statement to execute.
            params: Query parameters for placeholder substitution.

        Returns:
            The sqlite3 Cursor object.
        """
        conn = _get_connection(self.db_path)
        return conn.execute(sql, params)

    def executemany(self, sql: str, params_list: List[tuple]):
        """Execute a SQL statement against many parameter sets.

        Args:
            sql: SQL statement to execute.
            params_list: List of parameter tuples, one per execution.
        """
        conn = _get_connection(self.db_path)
        conn.executemany(sql, params_list)
        conn.commit()

    def commit(self):
        """Commit the current transaction."""
        _get_connection(self.db_path).commit()

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
        """Fetch a single row as a dictionary.

        Args:
            sql: SQL SELECT statement.
            params: Query parameters.

        Returns:
            A dictionary of the first matching row, or None if no results.
        """
        row = self.execute(sql, params).fetchone()
        if row is None:
            return None
        return dict(row)

    def fetchall(self, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
        """Fetch all matching rows as a list of dictionaries.

        Args:
            sql: SQL SELECT statement.
            params: Query parameters.

        Returns:
            List of dictionaries, one per row.
        """
        return [dict(r) for r in self.execute(sql, params).fetchall()]

    def close(self):
        """Close the database connection for the current thread."""
        if hasattr(_LOCAL, "conn") and _LOCAL.conn is not None:
            _LOCAL.conn.close()
            _LOCAL.conn = None
