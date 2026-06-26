import json
import os
import shutil
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class CheckpointInfo:
    path: str = ""
    step: int = 0
    epoch: int = 0
    stage: str = ""
    timestamp: str = ""
    loss: Optional[float] = None
    metric: Optional[float] = None
    is_best: bool = False
    is_latest: bool = False
    file_size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "step": self.step,
            "epoch": self.epoch,
            "stage": self.stage,
            "timestamp": self.timestamp,
            "loss": self.loss,
            "metric": self.metric,
            "is_best": self.is_best,
            "is_latest": self.is_latest,
            "file_size_bytes": self.file_size_bytes,
        }


@dataclass
class CheckpointState:
    version: str = "2.0"
    stage: str = "stage_1"
    epoch: int = 0
    global_step: int = 0
    best_loss: float = float("inf")
    best_metric: float = 0.0
    best_step: int = 0
    best_epoch: int = 0
    completed_stages: List[str] = field(default_factory=list)
    checkpoint_paths: Dict[str, str] = field(default_factory=dict)
    current_stage_records_processed: int = 0
    timestamp: str = ""
    additional: Dict[str, Any] = field(default_factory=dict)


class TrainingCheckpoint:
    def __init__(self, base_dir: str = "checkpoints/trainer", keep_last_n: int = 3):
        self.base_dir = os.path.abspath(base_dir)
        self.keep_last_n = keep_last_n
        self._lock = threading.Lock()
        self._state = CheckpointState(timestamp=datetime.utcnow().isoformat())
        self._checkpoints: List[CheckpointInfo] = []
        os.makedirs(self.base_dir, exist_ok=True)

    @property
    def state_path(self) -> str:
        return os.path.join(self.base_dir, "state.json")

    def save_state(self, _locked: bool = False):
        if _locked:
            self._state.timestamp = datetime.utcnow().isoformat()
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(asdict(self._state), f, indent=2, default=str)
            if os.path.exists(self.state_path):
                os.replace(tmp, self.state_path)
            else:
                os.rename(tmp, self.state_path)
        else:
            with self._lock:
                self.save_state(_locked=True)

    def _save_state_locked(self):
        self.save_state(_locked=True)

    def load_state(self) -> Optional[CheckpointState]:
        if not os.path.exists(self.state_path):
            return None
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            state = CheckpointState(
                version=data.get("version", "2.0"),
                stage=data.get("stage", "stage_1"),
                epoch=data.get("epoch", 0),
                global_step=data.get("global_step", 0),
                best_loss=data.get("best_loss", float("inf")),
                best_metric=data.get("best_metric", 0.0),
                best_step=data.get("best_step", 0),
                best_epoch=data.get("best_epoch", 0),
                completed_stages=data.get("completed_stages", []),
                checkpoint_paths=data.get("checkpoint_paths", {}),
                current_stage_records_processed=data.get("current_stage_records_processed", 0),
                timestamp=data.get("timestamp", ""),
                additional=data.get("additional", {}),
            )
            self._state = state
            return state
        except Exception:
            return None

    def save_model_checkpoint(
        self,
        step: int,
        epoch: int,
        stage: str,
        loss: Optional[float] = None,
        metric: Optional[float] = None,
    ) -> CheckpointInfo:
        ckpt_dir = os.path.join(self.base_dir, f"checkpoint-{step}")
        os.makedirs(ckpt_dir, exist_ok=True)

        info = CheckpointInfo(
            path=ckpt_dir,
            step=step,
            epoch=epoch,
            stage=stage,
            timestamp=datetime.utcnow().isoformat(),
            loss=loss,
            metric=metric,
            is_best=False,
            is_latest=True,
        )
        self._checkpoints.append(info)
        self._prune_old()

        with self._lock:
            self._state.global_step = step
            self._state.epoch = epoch
            self._state.stage = stage
            self._state.checkpoint_paths["latest"] = ckpt_dir
            if loss is not None and loss < self._state.best_loss:
                self._state.best_loss = loss
                self._state.best_step = step
                self._state.best_epoch = epoch
                info.is_best = True
                self._state.checkpoint_paths["best"] = ckpt_dir
            if metric is not None and metric > self._state.best_metric:
                self._state.best_metric = metric
            self.save_state(_locked=True)

        return info

    def mark_stage_complete(self, stage: str):
        with self._lock:
            if stage not in self._state.completed_stages:
                self._state.completed_stages.append(stage)
            self.save_state(_locked=True)

    def set_current_stage_records(self, count: int):
        with self._lock:
            self._state.current_stage_records_processed = count
            self.save_state(_locked=True)

    def get_best_checkpoint(self) -> Optional[str]:
        return self._state.checkpoint_paths.get("best")

    def get_latest_checkpoint(self) -> Optional[str]:
        return self._state.checkpoint_paths.get("latest")

    def get_stage_checkpoint(self, stage: str) -> Optional[str]:
        return self._state.checkpoint_paths.get(f"stage_{stage}")

    def set_stage_checkpoint(self, stage: str, path: str):
        with self._lock:
            self._state.checkpoint_paths[f"stage_{stage}"] = path
            self.save_state(_locked=True)

    def get_state(self) -> CheckpointState:
        return self._state

    def get_checkpoints(self) -> List[CheckpointInfo]:
        return sorted(self._checkpoints, key=lambda x: x.step)

    def _prune_old(self):
        if self.keep_last_n <= 0:
            return
        epoch_checkpoints = [
            c for c in self._checkpoints
            if c.is_latest and not c.is_best
        ]
        epoch_checkpoints.sort(key=lambda x: x.step, reverse=True)
        for old in epoch_checkpoints[self.keep_last_n:]:
            if os.path.isdir(old.path):
                shutil.rmtree(old.path, ignore_errors=True)
            self._checkpoints.remove(old)

    def clear(self):
        if os.path.isdir(self.base_dir):
            shutil.rmtree(self.base_dir, ignore_errors=True)
        self._checkpoints.clear()
        self._state = CheckpointState(timestamp=datetime.utcnow().isoformat())
        os.makedirs(self.base_dir, exist_ok=True)
