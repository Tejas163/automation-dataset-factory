import json
import time
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .config import RunConfig
from .artifact import ExperimentArtifact


class RunStatus(str, Enum):
    """Enum representing the possible states of an experiment run.

    Attributes:
        PENDING: Run has been created but not started.
        RUNNING: Run is currently executing.
        COMPLETED: Run finished successfully.
        FAILED: Run encountered an error.
        ARCHIVED: Run has been archived.
        CANCELLED: Run was cancelled before completion.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"
    CANCELLED = "cancelled"


def _get_git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


def _get_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"gpu": [], "ram_gb": 0, "cpu_count": 0}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 1)
        info["cpu_count"] = psutil.cpu_count(logical=True)
    except ImportError:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["gpu"].append({
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 1),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
    except ImportError:
        pass
    return info


@dataclass
class ExperimentRun:
    """Represents a single training run within an experiment.

    Tracks the run lifecycle (pending, running, completed, failed),
    captures metrics, loss/eval history, checkpoints, artifacts,
    and hardware information.

    Attributes:
        id: Unique run identifier (UUID).
        experiment_id: Foreign key to the parent experiment.
        status: Current run status from RunStatus enum.
        config: RunConfig with training hyperparameters.
        metrics: Dictionary of final metric key-value pairs.
        hardware: Dictionary describing GPU, RAM, and CPU hardware.
        loss_history: List of per-step loss entries.
        eval_history: List of per-step evaluation metric entries.
        checkpoint_history: List of checkpoint entries.
        artifacts: List of ExperimentArtifact objects.
        git_commit_hash: Git commit hash at run creation time.
        dataset_id: Identifier of the dataset used.
        dataset_hash: Hash of the dataset content.
        tokens_processed: Total number of tokens processed.
        samples_per_second: Throughput in samples per second.
        start_time: ISO 8601 timestamp when the run started.
        end_time: ISO 8601 timestamp when the run ended.
        elapsed_seconds: Total wall-clock duration in seconds.
        base_model: Name or path of the base model.
        created_at: ISO 8601 timestamp of run creation.
        updated_at: ISO 8601 timestamp of last update.
        archived: Whether the run has been archived.
    """

    id: str = ""
    experiment_id: str = ""
    status: RunStatus = RunStatus.PENDING
    config: RunConfig = field(default_factory=RunConfig)
    metrics: Dict[str, float] = field(default_factory=dict)
    hardware: Dict[str, Any] = field(default_factory=dict)
    loss_history: List[Dict[str, Any]] = field(default_factory=list)
    eval_history: List[Dict[str, Any]] = field(default_factory=list)
    checkpoint_history: List[Dict[str, Any]] = field(default_factory=list)
    artifacts: List[ExperimentArtifact] = field(default_factory=list)
    git_commit_hash: str = ""
    dataset_id: str = ""
    dataset_hash: str = ""
    tokens_processed: int = 0
    samples_per_second: float = 0.0
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    elapsed_seconds: float = 0.0
    base_model: str = ""
    created_at: str = ""
    updated_at: str = ""
    archived: bool = False

    @classmethod
    def create(cls, experiment_id: str, config: Optional[RunConfig] = None) -> "ExperimentRun":
        """Create a new ExperimentRun with auto-generated fields.

        Generates a UUID, captures hardware info, the current git hash,
        and sets timestamps.

        Args:
            experiment_id: The parent experiment ID.
            config: Optional RunConfig; uses defaults if omitted.

        Returns:
            A new ExperimentRun instance in PENDING status.
        """
        now = datetime.now(timezone.utc).isoformat()
        return cls(
            id=str(uuid4()),
            experiment_id=experiment_id,
            status=RunStatus.PENDING,
            config=config or RunConfig(),
            hardware=_get_hardware_info(),
            git_commit_hash=_get_git_commit_hash(),
            base_model=(config or RunConfig()).base_model,
            created_at=now,
            updated_at=now,
        )

    def start(self):
        """Transition the run to RUNNING status and record the start time."""
        self.status = RunStatus.RUNNING
        self.start_time = datetime.now(timezone.utc).isoformat()
        self.updated_at = self.start_time

    def finish(self, status: RunStatus = RunStatus.COMPLETED):
        """Mark the run as finished with the given status.

        Records the end time and computes elapsed seconds.

        Args:
            status: Final status (default COMPLETED).
        """
        self.status = status
        self.end_time = datetime.now(timezone.utc).isoformat()
        if self.start_time:
            start = datetime.fromisoformat(self.start_time)
            end = datetime.fromisoformat(self.end_time)
            self.elapsed_seconds = (end - start).total_seconds()
        self.updated_at = self.end_time

    def log_metric(self, key: str, value: float):
        """Log a scalar metric for this run.

        Args:
            key: Metric name.
            value: Metric value.
        """
        self.metrics[key] = value
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def log_loss(self, loss: float, step: int):
        """Log a loss value at a given training step.

        Args:
            loss: Loss value.
            step: Training step number.
        """
        self.loss_history.append({"step": step, "loss": loss, "timestamp": datetime.now(timezone.utc).isoformat()})
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def log_eval(self, metrics: Dict[str, float], step: int):
        """Log evaluation metrics at a given training step.

        Args:
            metrics: Dictionary of evaluation metric key-value pairs.
            step: Training step number.
        """
        entry = {"step": step, "metrics": metrics, "timestamp": datetime.now(timezone.utc).isoformat()}
        self.eval_history.append(entry)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def log_checkpoint(self, path: str, step: int, metric: float = 0.0):
        """Log a checkpoint event.

        Args:
            path: Filesystem path to the checkpoint.
            step: Training step at which the checkpoint was saved.
            metric: Associated evaluation metric value.
        """
        entry = {"path": path, "step": step, "metric": metric, "timestamp": datetime.now(timezone.utc).isoformat()}
        self.checkpoint_history.append(entry)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def add_artifact(self, artifact: ExperimentArtifact):
        """Attach an artifact to this run.

        Args:
            artifact: An ExperimentArtifact instance.
        """
        self.artifacts.append(artifact)
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the run to a dictionary.

        Truncates history lists to sensible limits for storage.

        Returns:
            Dictionary representation of the run.
        """
        return {
            "id": self.id,
            "experiment_id": self.experiment_id,
            "status": self.status.value if isinstance(self.status, RunStatus) else self.status,
            "config": self.config.to_dict(),
            "metrics": self.metrics,
            "hardware": self.hardware,
            "loss_history": self.loss_history[-1000:] if len(self.loss_history) > 1000 else self.loss_history,
            "eval_history": self.eval_history[-500:] if len(self.eval_history) > 500 else self.eval_history,
            "checkpoint_history": self.checkpoint_history[-200:] if len(self.checkpoint_history) > 200 else self.checkpoint_history,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "git_commit_hash": self.git_commit_hash,
            "dataset_id": self.dataset_id,
            "dataset_hash": self.dataset_hash,
            "tokens_processed": self.tokens_processed,
            "samples_per_second": self.samples_per_second,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "elapsed_seconds": self.elapsed_seconds,
            "base_model": self.base_model,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "archived": self.archived,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentRun":
        """Create an ExperimentRun from a dictionary.

        Handles deserialization of nested RunConfig, artifacts, and status.

        Args:
            d: Dictionary containing run fields.

        Returns:
            A new ExperimentRun instance.
        """
        config = RunConfig.from_dict(d.get("config", {}))
        artifacts = [ExperimentArtifact.from_dict(a) for a in d.get("artifacts", [])]
        status_str = d.get("status", "pending")
        status = RunStatus(status_str) if isinstance(status_str, str) and status_str in RunStatus._value2member_map_ else RunStatus.PENDING
        return cls(
            id=d.get("id", ""),
            experiment_id=d.get("experiment_id", ""),
            status=status or RunStatus.PENDING,
            config=config,
            metrics=d.get("metrics", {}),
            hardware=d.get("hardware", {}),
            loss_history=d.get("loss_history", []),
            eval_history=d.get("eval_history", []),
            checkpoint_history=d.get("checkpoint_history", []),
            artifacts=artifacts,
            git_commit_hash=d.get("git_commit_hash", ""),
            dataset_id=d.get("dataset_id", ""),
            dataset_hash=d.get("dataset_hash", ""),
            tokens_processed=d.get("tokens_processed", 0),
            samples_per_second=d.get("samples_per_second", 0.0),
            start_time=d.get("start_time"),
            end_time=d.get("end_time"),
            elapsed_seconds=d.get("elapsed_seconds", 0.0),
            base_model=d.get("base_model", ""),
            created_at=d.get("created_at", ""),
            updated_at=d.get("updated_at", ""),
            archived=bool(d.get("archived", False)),
        )
