import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Set

from ..ir.models import SFTRecord


class Sampler:
    def __init__(self, strategy: str = "uniform", seed: int = 42, **kwargs):
        self.strategy = strategy
        self.seed = seed
        self.kwargs = kwargs
        self._rng = random.Random(seed)

    def sample(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        if self.strategy == "uniform":
            yield from self._uniform(records)
        elif self.strategy == "temperature":
            yield from self._temperature(records)
        elif self.strategy == "top_k":
            yield from self._top_k(records)
        elif self.strategy == "weighted":
            weights = self.kwargs.get("weights", {})
            yield from self._weighted(records, weights)
        else:
            yield from records

    def _uniform(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        for record in records:
            yield record

    def _temperature(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        temp = self.kwargs.get("temperature", 1.0)
        for record in records:
            if self._rng.random() < (1.0 / max(temp, 0.1)):
                yield record

    def _top_k(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        k = self.kwargs.get("k", 1000)
        buffer = []
        for record in records:
            buffer.append(record)
            if len(buffer) >= k:
                self._rng.shuffle(buffer)
                yield from buffer
                buffer = []
        if buffer:
            self._rng.shuffle(buffer)
            yield from buffer

    def _weighted(self, records: Iterator[SFTRecord], weights: Dict[str, float]) -> Iterator[SFTRecord]:
        default_weight = weights.get("__default__", 1.0)
        for record in records:
            domain_weight = weights.get(record.domain, default_weight)
            if self._rng.random() < domain_weight:
                yield record


class StratifiedSampler:
    def __init__(self, domain_rates: Dict[str, float], seed: int = 42):
        self.domain_rates = domain_rates
        self._rng = random.Random(seed)
        self._domain_counts: Dict[str, int] = {}
        self._domain_total: Dict[str, int] = {}

    def sample(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        for record in records:
            domain = record.domain or "unknown"
            self._domain_total[domain] = self._domain_total.get(domain, 0) + 1
            rate = self.domain_rates.get(domain, 1.0)
            if rate >= 1.0 or self._rng.random() < rate:
                self._domain_counts[domain] = self._domain_counts.get(domain, 0) + 1
                yield record

    def get_stats(self) -> Dict[str, Dict[str, int]]:
        result = {}
        for domain in set(list(self._domain_counts.keys()) + list(self._domain_total.keys())):
            result[domain] = {
                "total": self._domain_total.get(domain, 0),
                "sampled": self._domain_counts.get(domain, 0),
            }
        return result


class ReservoirSampler:
    def __init__(self, k: int = 1000, seed: int = 42):
        self.k = k
        self._rng = random.Random(seed)

    def sample(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        reservoir: List[SFTRecord] = []
        i = 0
        for record in records:
            if i < self.k:
                reservoir.append(record)
            else:
                j = self._rng.randint(0, i)
                if j < self.k:
                    reservoir[j] = record
            i += 1
            if i > self.k and i % self.k == 0:
                yield from reservoir
                reservoir = []
                i = 0
        if reservoir:
            yield from reservoir


def create_sampler(strategy: str = "uniform", **kwargs) -> Sampler:
    return Sampler(strategy=strategy, **kwargs)
