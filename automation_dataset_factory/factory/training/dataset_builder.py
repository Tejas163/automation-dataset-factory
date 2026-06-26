import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from ..ir.models import SFTRecord, SFTMetadata
from ..production.sharding import read_shard, list_shards, ShardInfo
from ..checkpoints.engine import CheckpointManager, CheckpointState
from .validation import TrainingValidator, TrainingValidationResult


@dataclass
class DatasetBuilderConfig:
    dataset_dir: str = "dataset"
    splits: List[str] = field(default_factory=lambda: ["train", "validation", "test"])
    checkpoint_path: str = "checkpoints/training"
    validate: bool = True
    deduplicate: bool = True


@dataclass
class BuilderProgress:
    total_shards: int = 0
    processed_shards: int = 0
    total_records: int = 0
    validated_records: int = 0
    duplicate_records: int = 0
    corrupt_records: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_shards": self.total_shards,
            "processed_shards": self.processed_shards,
            "total_records": self.total_records,
            "validated_records": self.validated_records,
            "duplicate_records": self.duplicate_records,
            "corrupt_records": self.corrupt_records,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


class DatasetBuilder:
    def __init__(self, config: Optional[DatasetBuilderConfig] = None):
        self.config = config or DatasetBuilderConfig()
        self.validator = TrainingValidator()
        self.progress = BuilderProgress()
        self._checkpoint = CheckpointManager(self.config.checkpoint_path)
        self._start_time = time.time()
        self._processed_shard_paths: Set[str] = set()

    def _load_checkpoint(self) -> Set[str]:
        state = self._checkpoint.load()
        if state is not None:
            self._processed_shard_paths = set(state.processed_urls)
        return self._processed_shard_paths

    def save_checkpoint(self):
        state = self._checkpoint.get_state()
        state.processed_urls = list(self._processed_shard_paths)
        state.stats.records_written = self.progress.validated_records
        state.stats.elapsed_seconds = time.time() - self._start_time
        self._checkpoint.save()

    def build_stream(self) -> Iterator[SFTRecord]:
        self._load_checkpoint()
        self.validator.reset()
        self._start_time = time.time()

        all_shards: List[ShardInfo] = []
        for split in self.config.splits:
            shards = list_shards(os.path.join(self.config.dataset_dir, split))
            for s in shards:
                s.split = split
            all_shards.extend(shards)

        self.progress.total_shards = len(all_shards)

        for shard in all_shards:
            shard_path = shard.path
            if shard_path in self._processed_shard_paths:
                self.progress.processed_shards += 1
                continue

            try:
                for record in self._process_shard(shard_path):
                    if self.config.validate:
                        is_valid, errors = self.validator.validate_record(record)
                        if not is_valid:
                            self.progress.corrupt_records += 1
                            continue

                    if self.config.deduplicate:
                        if self.validator.is_duplicate(record):
                            self.progress.duplicate_records += 1
                            continue

                    self.progress.validated_records += 1
                    yield record
                    self.progress.total_records += 1

                self._processed_shard_paths.add(shard_path)
                self.progress.processed_shards += 1

                if self.progress.processed_shards % 5 == 0:
                    self.save_checkpoint()
            except Exception:
                self.progress.corrupt_records += 1
                continue

        self.progress.elapsed_seconds = time.time() - self._start_time
        self.save_checkpoint()

    def _process_shard(self, shard_path: str) -> Iterator[SFTRecord]:
        yield from read_shard(shard_path)

    def get_progress(self) -> BuilderProgress:
        return self.progress

    def get_validation_result(self) -> TrainingValidationResult:
        return self.validator.get_result()

    def reset(self):
        self.validator.reset()
        self.progress = BuilderProgress()
        self._processed_shard_paths.clear()
