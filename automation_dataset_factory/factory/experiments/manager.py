import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .database import ExperimentDatabase
from .config import ExperimentConfig, RunConfig
from .run import ExperimentRun, RunStatus
from .artifact import ExperimentArtifact, ArtifactType
from .comparison import RunComparison


class ExperimentManager:
    """High-level manager for experiment lifecycle and database operations.

    Provides methods to create, query, update, archive, and delete experiments
    and their associated runs, metrics, and artifacts.
    """

    def __init__(self, db_path: str = "experiments.db"):
        """Initialize the manager with a database path.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db = ExperimentDatabase(db_path)

    def create_experiment(self, name: str, description: str = "", tags: Optional[List[str]] = None, config: Optional[ExperimentConfig] = None) -> Dict[str, Any]:
        """Create a new experiment.

        Args:
            name: Experiment name.
            description: Optional description.
            tags: Optional list of classification tags.
            config: Optional ExperimentConfig.

        Returns:
            Dictionary with the new experiment id, name, description, tags, and created_at.
        """
        now = datetime.now(timezone.utc).isoformat()
        exp_id = str(uuid4())
        if config:
            config.name = name
            config.description = description
            if tags:
                config.tags = tags
        else:
            config = ExperimentConfig(name=name, description=description, tags=tags or [])
        self.db.execute(
            "INSERT INTO experiments (id, name, description, tags, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (exp_id, name, description, json.dumps(tags or []), now, now),
        )
        self.db.commit()
        return {"id": exp_id, "name": name, "description": description, "tags": tags or [], "created_at": now}

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve an experiment by ID.

        Args:
            experiment_id: The experiment UUID.

        Returns:
            Dictionary of experiment fields, or None if not found.
        """
        return self.db.fetchone("SELECT * FROM experiments WHERE id = ?", (experiment_id,))

    def list_experiments(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        """List all experiments, optionally including archived ones.

        Args:
            include_archived: If True, archived experiments are included.

        Returns:
            List of experiment dictionaries ordered by creation date descending.
        """
        if include_archived:
            return self.db.fetchall("SELECT * FROM experiments ORDER BY created_at DESC")
        return self.db.fetchall("SELECT * FROM experiments WHERE archived = 0 ORDER BY created_at DESC")

    def update_experiment(self, experiment_id: str, name: Optional[str] = None, description: Optional[str] = None, tags: Optional[List[str]] = None):
        """Update fields of an existing experiment.

        Only provided fields (name, description, tags) are updated.

        Args:
            experiment_id: The experiment UUID.
            name: New name, or None to leave unchanged.
            description: New description, or None to leave unchanged.
            tags: New tags list, or None to leave unchanged.
        """
        now = datetime.now(timezone.utc).isoformat()
        updates = []
        params = []
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        if description is not None:
            updates.append("description = ?")
            params.append(description)
        if tags is not None:
            updates.append("tags = ?")
            params.append(json.dumps(tags))
        updates.append("updated_at = ?")
        params.append(now)
        params.append(experiment_id)
        self.db.execute(f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?", tuple(params))
        self.db.commit()

    def archive_experiment(self, experiment_id: str):
        """Soft-delete an experiment by setting its archived flag.

        Args:
            experiment_id: The experiment UUID.
        """
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute("UPDATE experiments SET archived = 1, updated_at = ? WHERE id = ?", (now, experiment_id))
        self.db.commit()

    def restore_experiment(self, experiment_id: str):
        """Restore a previously archived experiment.

        Args:
            experiment_id: The experiment UUID.
        """
        now = datetime.now(timezone.utc).isoformat()
        self.db.execute("UPDATE experiments SET archived = 0, updated_at = ? WHERE id = ?", (now, experiment_id))
        self.db.commit()

    def start_run(self, experiment_id: str, config: Optional[RunConfig] = None) -> ExperimentRun:
        """Create and start a new run within an experiment.

        Generates the run, captures hardware and git info, inserts it
        into the database, and transitions it to RUNNING status.

        Args:
            experiment_id: The parent experiment UUID.
            config: Optional RunConfig for this run.

        Returns:
            The new ExperimentRun instance.
        """
        run = ExperimentRun.create(experiment_id, config)
        if config:
            run.config = config
        run.start()
        row = run.to_dict()
        self.db.execute(
            """INSERT INTO runs (id, experiment_id, status, config_json, metrics_json, hardware_json,
               loss_history, eval_history, checkpoint_history, artifacts_json,
               git_commit_hash, dataset_id, dataset_hash, tokens_processed, samples_per_second,
               start_time, end_time, elapsed_seconds, base_model, created_at, updated_at, archived)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["id"], row["experiment_id"], row["status"],
                json.dumps(row["config"]), json.dumps(row["metrics"]), json.dumps(row["hardware"]),
                json.dumps(row["loss_history"]), json.dumps(row["eval_history"]),
                json.dumps(row["checkpoint_history"]), json.dumps(row["artifacts"]),
                row["git_commit_hash"], row["dataset_id"], row["dataset_hash"],
                row["tokens_processed"], row["samples_per_second"],
                row["start_time"], row["end_time"], row["elapsed_seconds"],
                row["base_model"], row["created_at"], row["updated_at"],
                1 if row["archived"] else 0,
            ),
        )
        self.db.commit()
        return run

    def get_run(self, run_id: str) -> Optional[ExperimentRun]:
        """Retrieve a run by its ID.

        Args:
            run_id: The run UUID.

        Returns:
            ExperimentRun instance, or None if not found.
        """
        row = self.db.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if row is None:
            return None
        return self._row_to_run(row)

    def list_runs(self, experiment_id: Optional[str] = None, status: Optional[str] = None, include_archived: bool = False) -> List[ExperimentRun]:
        """List runs with optional filtering by experiment and status.

        Args:
            experiment_id: Optional experiment UUID to filter by.
            status: Optional status string to filter by.
            include_archived: If True, archived runs are included.

        Returns:
            List of ExperimentRun instances ordered by creation date descending.
        """
        conditions = []
        params = []
        if experiment_id:
            conditions.append("experiment_id = ?")
            params.append(experiment_id)
        if status:
            conditions.append("status = ?")
            params.append(status)
        if not include_archived:
            conditions.append("archived = 0")
        where = " AND ".join(conditions) if conditions else "1=1"
        rows = self.db.fetchall(f"SELECT * FROM runs WHERE {where} ORDER BY created_at DESC", tuple(params))
        return [self._row_to_run(r) for r in rows]

    def update_run(self, run: ExperimentRun):
        """Persist all fields of a run to the database.

        Args:
            run: The ExperimentRun instance to save.
        """
        row = run.to_dict()
        self.db.execute(
            """UPDATE runs SET status=?, config_json=?, metrics_json=?, hardware_json=?,
               loss_history=?, eval_history=?, checkpoint_history=?, artifacts_json=?,
               git_commit_hash=?, dataset_id=?, dataset_hash=?, tokens_processed=?,
               samples_per_second=?, start_time=?, end_time=?, elapsed_seconds=?,
               base_model=?, updated_at=?, archived=?
               WHERE id=?""",
            (
                row["status"], json.dumps(row["config"]), json.dumps(row["metrics"]),
                json.dumps(row["hardware"]), json.dumps(row["loss_history"]),
                json.dumps(row["eval_history"]), json.dumps(row["checkpoint_history"]),
                json.dumps(row["artifacts"]),
                row["git_commit_hash"], row["dataset_id"], row["dataset_hash"],
                row["tokens_processed"], row["samples_per_second"],
                row["start_time"], row["end_time"], row["elapsed_seconds"],
                row["base_model"], row["updated_at"], 1 if row["archived"] else 0,
                row["id"],
            ),
        )
        self.db.commit()

    def finish_run(self, run_id: str, status: RunStatus = RunStatus.COMPLETED, metrics: Optional[Dict[str, float]] = None):
        """Mark a run as finished with the given status and optional final metrics.

        Args:
            run_id: The run UUID.
            status: Final status (default COMPLETED).
            metrics: Optional final metrics to merge into the run.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.finish(status)
        if metrics:
            run.metrics.update(metrics)
        self.update_run(run)

    def log_metric(self, run_id: str, key: str, value: float, step: int = 0):
        """Log a scalar metric for a run and persist to the database.

        Args:
            run_id: The run UUID.
            key: Metric name.
            value: Metric value.
            step: Training step number.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.log_metric(key, value)
        self.db.execute(
            "INSERT INTO metrics (run_id, step, key, value, timestamp) VALUES (?, ?, ?, ?, ?)",
            (run_id, step, key, value, datetime.now(timezone.utc).isoformat()),
        )
        self.db.commit()
        self.update_run(run)

    def log_loss(self, run_id: str, loss: float, step: int):
        """Log a loss value for a run.

        Args:
            run_id: The run UUID.
            loss: Loss value.
            step: Training step number.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.log_loss(loss, step)
        self.db.execute(
            "INSERT INTO metrics (run_id, step, key, value, timestamp) VALUES (?, ?, ?, ?, ?)",
            (run_id, step, "loss", loss, datetime.now(timezone.utc).isoformat()),
        )
        self.db.commit()
        self.update_run(run)

    def log_eval(self, run_id: str, metrics: Dict[str, float], step: int):
        """Log evaluation metrics for a run.

        Each metric is stored with an "eval_" prefix in the metrics table.

        Args:
            run_id: The run UUID.
            metrics: Dictionary of evaluation metric key-value pairs.
            step: Training step number.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.log_eval(metrics, step)
        for key, value in metrics.items():
            self.db.execute(
                "INSERT INTO metrics (run_id, step, key, value, timestamp) VALUES (?, ?, ?, ?, ?)",
                (run_id, step, f"eval_{key}", value, datetime.now(timezone.utc).isoformat()),
            )
        self.db.commit()
        self.update_run(run)

    def log_checkpoint(self, run_id: str, path: str, step: int, metric: float = 0.0):
        """Log a checkpoint event for a run.

        Args:
            run_id: The run UUID.
            path: Filesystem path to the checkpoint.
            step: Training step number.
            metric: Associated metric value.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.log_checkpoint(path, step, metric)
        self.update_run(run)

    def log_artifact(self, run_id: str, path: str, artifact_type: ArtifactType = ArtifactType.OTHER, metadata: Optional[Dict[str, Any]] = None) -> Optional[ExperimentArtifact]:
        """Log a file artifact for a run.

        Creates an ExperimentArtifact, persists it to the database,
        and attaches it to the run.

        Args:
            run_id: The run UUID.
            path: Filesystem path to the artifact file.
            artifact_type: Categorization of the artifact.
            metadata: Optional key-value metadata.

        Returns:
            The ExperimentArtifact instance, or None if the run was not found.
        """
        run = self.get_run(run_id)
        if run is None:
            return None
        artifact = ExperimentArtifact.create(run_id, path, artifact_type, metadata)
        run.add_artifact(artifact)
        self.db.execute(
            "INSERT INTO artifacts (id, run_id, path, type, size_bytes, hash, created_at, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (artifact.id, artifact.run_id, artifact.path, artifact.type.value, artifact.size_bytes, artifact.hash, artifact.created_at, json.dumps(artifact.metadata)),
        )
        self.db.commit()
        self.update_run(run)
        return artifact

    def get_metrics(self, run_id: str) -> List[Dict[str, Any]]:
        """Retrieve all logged metrics for a run.

        Args:
            run_id: The run UUID.

        Returns:
            List of metric dictionaries ordered by step ascending.
        """
        return self.db.fetchall("SELECT * FROM metrics WHERE run_id = ? ORDER BY step ASC", (run_id,))

    def get_artifacts(self, run_id: str) -> List[Dict[str, Any]]:
        """Retrieve all artifacts for a run.

        Args:
            run_id: The run UUID.

        Returns:
            List of artifact dictionaries.
        """
        return self.db.fetchall("SELECT * FROM artifacts WHERE run_id = ?", (run_id,))

    def archive_run(self, run_id: str):
        """Soft-delete a run by setting its archived flag.

        Args:
            run_id: The run UUID.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.archived = True
        run.updated_at = datetime.now(timezone.utc).isoformat()
        self.update_run(run)

    def restore_run(self, run_id: str):
        """Restore a previously archived run.

        Args:
            run_id: The run UUID.
        """
        run = self.get_run(run_id)
        if run is None:
            return
        run.archived = False
        run.updated_at = datetime.now(timezone.utc).isoformat()
        self.update_run(run)

    def get_best_run(self, experiment_id: str, metric: str = "val_loss") -> Optional[ExperimentRun]:
        """Find the best completed run for an experiment by a given metric.

        Lower-is-better metrics: val_loss, loss, perplexity.
        Higher-is-better otherwise.

        Args:
            experiment_id: The experiment UUID.
            metric: Metric name to optimize for.

        Returns:
            The best ExperimentRun, or None if no completed runs exist.
        """
        runs = self.list_runs(experiment_id, status="completed")
        if not runs:
            return None
        lower_is_better = metric in ("val_loss", "loss", "perplexity")
        best = None
        best_val = float("inf") if lower_is_better else float("-inf")
        for run in runs:
            val = run.metrics.get(metric)
            if val is None:
                continue
            if lower_is_better:
                if val < best_val:
                    best_val = val
                    best = run
            else:
                if val > best_val:
                    best_val = val
                    best = run
        return best

    def compare_runs(self, run_ids: List[str]) -> RunComparison:
        """Compare multiple runs by their IDs.

        Args:
            run_ids: List of run UUIDs to compare.

        Returns:
            RunComparison instance with the matching runs.
        """
        runs = []
        for rid in run_ids:
            run = self.get_run(rid)
            if run:
                runs.append(run)
        return RunComparison(runs)

    def delete_run(self, run_id: str):
        """Permanently delete a run and all associated metrics and artifacts.

        Args:
            run_id: The run UUID.
        """
        self.db.execute("DELETE FROM metrics WHERE run_id = ?", (run_id,))
        self.db.execute("DELETE FROM artifacts WHERE run_id = ?", (run_id,))
        self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        self.db.commit()

    def delete_experiment(self, experiment_id: str):
        """Permanently delete an experiment and all its runs.

        Args:
            experiment_id: The experiment UUID.
        """
        runs = self.list_runs(experiment_id)
        for run in runs:
            self.delete_run(run.id)
        self.db.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        self.db.commit()

    def _row_to_run(self, row: Dict[str, Any]) -> ExperimentRun:
        config = RunConfig.from_dict(json.loads(row.get("config_json", "{}")))
        artifacts = [ExperimentArtifact.from_dict(a) for a in json.loads(row.get("artifacts_json", "[]"))]
        status_str = row.get("status", "pending")
        status = RunStatus(status_str) if status_str in RunStatus._value2member_map_ else RunStatus.PENDING
        return ExperimentRun(
            id=row["id"],
            experiment_id=row["experiment_id"],
            status=status or RunStatus.PENDING,
            config=config,
            metrics=json.loads(row.get("metrics_json", "{}")),
            hardware=json.loads(row.get("hardware_json", "{}")),
            loss_history=json.loads(row.get("loss_history", "[]")),
            eval_history=json.loads(row.get("eval_history", "[]")),
            checkpoint_history=json.loads(row.get("checkpoint_history", "[]")),
            artifacts=artifacts,
            git_commit_hash=row.get("git_commit_hash", ""),
            dataset_id=row.get("dataset_id", ""),
            dataset_hash=row.get("dataset_hash", ""),
            tokens_processed=row.get("tokens_processed", 0),
            samples_per_second=row.get("samples_per_second", 0.0),
            start_time=row.get("start_time"),
            end_time=row.get("end_time"),
            elapsed_seconds=row.get("elapsed_seconds", 0.0),
            base_model=row.get("base_model", ""),
            created_at=row.get("created_at", ""),
            updated_at=row.get("updated_at", ""),
            archived=bool(row.get("archived", 0)),
        )
