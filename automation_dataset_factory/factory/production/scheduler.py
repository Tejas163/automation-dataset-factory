import os
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Set
from datetime import datetime
from ..checkpoints.engine import CheckpointManager, CheckpointState


@dataclass
class ProductionSchedule:
    repo_url: str = ""
    branch: str = "main"
    license: str = ""
    source: str = "git"
    status: str = "pending"
    error: str = ""
    records_generated: int = 0
    elapsed: float = 0.0
    workflows_found: int = 0


class ProductionScheduler:
    def __init__(self, checkpoint_path: str):
        self.checkpointer = CheckpointManager(path=checkpoint_path)
        self._schedule: List[ProductionSchedule] = []

    def load_or_create(self, repos: List) -> List[ProductionSchedule]:
        state = self.checkpointer.load()
        if state:
            self._schedule = self._deserialize_schedule(state.corpus_config)
        if not self._schedule:
            self._schedule = self._build_schedule(repos)

        unprocessed = [s for s in self._schedule if s.status == "pending"]
        return unprocessed

    def _build_schedule(self, repos: List) -> List[ProductionSchedule]:
        schedule = []
        for repo in repos:
            url = repo.url if hasattr(repo, "url") else (repo if isinstance(repo, str) else repo.get("url", ""))
            branch = repo.branch if hasattr(repo, "branch") else "main"
            lic = repo.license if hasattr(repo, "license") else ""
            source = repo.source if hasattr(repo, "source") else "git"
            schedule.append(ProductionSchedule(
                repo_url=url, branch=branch, license=lic, source=source,
            ))
        return schedule

    def _deserialize_schedule(self, data: dict) -> List[ProductionSchedule]:
        items = data.get("schedule", []) if isinstance(data, dict) else []
        return [ProductionSchedule(**item) for item in items]

    def _serialize_schedule(self) -> dict:
        return {"schedule": [asdict(s) for s in self._schedule]}

    def save_checkpoint(self):
        state = self.checkpointer.get_state()
        state.corpus_config = self._serialize_schedule()
        state.timestamp = datetime.utcnow().isoformat()
        processed = sum(1 for s in self._schedule if s.status == "completed")
        failed = sum(1 for s in self._schedule if s.status == "failed")
        state.stats.repos_processed = processed
        state.stats.repos_failed = failed
        self.checkpointer.save()

    def mark_started(self, url: str):
        for s in self._schedule:
            if s.repo_url == url:
                s.status = "running"
                break

    def mark_completed(self, url: str, records: int = 0, workflows: int = 0, elapsed: float = 0.0):
        for s in self._schedule:
            if s.repo_url == url:
                s.status = "completed"
                s.records_generated = records
                s.workflows_found = workflows
                s.elapsed = elapsed
                break

    def mark_failed(self, url: str, error: str):
        for s in self._schedule:
            if s.repo_url == url:
                s.status = "failed"
                s.error = error
                break

    def get_summary(self) -> Dict[str, int]:
        return {
            "total": len(self._schedule),
            "completed": sum(1 for s in self._schedule if s.status == "completed"),
            "failed": sum(1 for s in self._schedule if s.status == "failed"),
            "running": sum(1 for s in self._schedule if s.status == "running"),
            "pending": sum(1 for s in self._schedule if s.status == "pending"),
        }
