import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from ..ir.models import SFTRecord


@dataclass
class BalancerConfig:
    target_distribution: str = "uniform"
    max_samples_per_class_ratio: float = 1.5
    min_samples_per_class: int = 10
    oversample: bool = True
    undersample: bool = True
    seed: int = 42


@dataclass
class BalanceResult:
    records: List[SFTRecord]
    original_counts: Dict[str, int]
    balanced_counts: Dict[str, int]
    dropped: int = 0
    duplicated: int = 0


class BalancerEngine:
    def __init__(self, config: Optional[BalancerConfig] = None):
        self.config = config or BalancerConfig()
        self.rng = random.Random(config.seed)

    def balance(self, records: List[SFTRecord], dimensions: Optional[List[str]] = None) -> BalanceResult:
        dimensions = dimensions or ["domain", "difficulty", "task_family"]
        combined_key = "___".join(dimensions)

        groups: Dict[str, List[SFTRecord]] = {}
        for rec in records:
            key_parts = []
            for dim in dimensions:
                if dim == "task_family":
                    key_parts.append(rec.metadata.task_family or "unknown")
                elif dim == "domain":
                    key_parts.append(rec.domain or "unknown")
                elif dim == "difficulty":
                    key_parts.append(rec.difficulty or "INTERMEDIATE")
                elif dim == "backend":
                    key_parts.append(rec.metadata.backend or "unknown")
                else:
                    key_parts.append(str(getattr(rec.metadata, dim, "unknown")))
            key = "|".join(key_parts)
            groups.setdefault(key, []).append(rec)

        original_counts = {k: len(v) for k, v in groups.items()}
        max_count = max(len(v) for v in groups.values()) if groups else 1
        target = int(max_count / self.config.max_samples_per_class_ratio)
        if target < self.config.min_samples_per_class:
            target = max(len(records) // max(1, len(groups)), self.config.min_samples_per_class)

        balanced: List[SFTRecord] = []
        dropped = 0
        duplicated = 0
        for key, group in groups.items():
            if len(group) > target and self.config.undersample:
                sampled = self.rng.sample(group, min(target, len(group)))
                dropped += len(group) - len(sampled)
            elif len(group) < target and self.config.oversample:
                sampled = list(group)
                while len(sampled) < target:
                    sampled.append(self.rng.choice(group))
                    duplicated += 1
            else:
                sampled = list(group)
            balanced.extend(sampled)

        self.rng.shuffle(balanced)
        return BalanceResult(
            records=balanced,
            original_counts={k: original_counts.get(k, 0) for k in sorted(original_counts)},
            balanced_counts=self._count_by(balanced, dimensions),
            dropped=dropped,
            duplicated=duplicated,
        )

    def balance_by_field(self, records: List[SFTRecord], field: str = "difficulty", target_per_class: Optional[int] = None) -> BalanceResult:
        groups: Dict[str, List[SFTRecord]] = {}
        for rec in records:
            val = self._get_field(rec, field)
            groups.setdefault(val, []).append(rec)

        if target_per_class is None:
            vals = [len(v) for v in groups.values()]
            target_per_class = max(vals) if vals else 1

        balanced = []
        dropped = 0
        duplicated = 0
        for val, group in groups.items():
            if len(group) > target_per_class:
                sampled = self.rng.sample(group, target_per_class)
                dropped += len(group) - target_per_class
            elif len(group) < target_per_class:
                sampled = list(group)
                while len(sampled) < target_per_class:
                    sampled.append(self.rng.choice(group))
                    duplicated += 1
            else:
                sampled = list(group)
            balanced.extend(sampled)

        self.rng.shuffle(balanced)
        return BalanceResult(
            records=balanced,
            original_counts={val: len(group) for val, group in groups.items()},
            balanced_counts=self._count_by(balanced, [field]),
            dropped=dropped,
            duplicated=duplicated,
        )

    def _get_field(self, rec: SFTRecord, field: str) -> str:
        m = {
            "difficulty": rec.difficulty,
            "domain": rec.domain,
            "task_family": rec.metadata.task_family,
            "backend": rec.metadata.backend,
            "curriculum_level": rec.metadata.curriculum_level,
        }
        return m.get(field, "unknown") or "unknown"

    def _count_by(self, records: List[SFTRecord], dimensions: List[str]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for rec in records:
            parts = [self._get_field(rec, d) for d in dimensions]
            key = "|".join(parts)
            counts[key] = counts.get(key, 0) + 1
        return counts
