from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from ..ir.models import SFTRecord


@dataclass
class MixtureComponent:
    name: str
    weight: float = 1.0
    generator: Optional[Iterator[SFTRecord]] = None


class DatasetMixture:
    def __init__(self):
        self.components: List[MixtureComponent] = []
        self._weights: Dict[str, float] = {}

    def add_component(self, name: str, generator: Iterator[SFTRecord], weight: float = 1.0):
        self.components.append(MixtureComponent(name=name, weight=weight, generator=generator))
        self._weights[name] = weight

    def mixture(self) -> Iterator[Tuple[str, SFTRecord]]:
        if not self.components:
            return

        active = {c.name: iter(c.generator) if c.generator else iter([]) for c in self.components if c.generator is not None}
        if not active:
            return

        total_weight = sum(self._weights.values()) or 1.0
        normalized = {name: w / total_weight for name, w in self._weights.items()}

        import random
        rng = random.Random(42)

        while active:
            remaining_names = list(active.keys())
            if not remaining_names:
                break

            weights = [normalized.get(name, 1.0 / len(remaining_names)) for name in remaining_names]
            total = sum(weights)
            weights = [w / total for w in weights]

            chosen = rng.choices(remaining_names, weights=weights, k=1)[0]

            try:
                record = next(active[chosen])
                yield chosen, record
            except StopIteration:
                del active[chosen]

    def proportional_mixture(self) -> Iterator[Tuple[str, SFTRecord]]:
        if not self.components:
            return

        active = {}
        for c in self.components:
            if c.generator is not None:
                active[c.name] = iter(c.generator)

        if not active:
            return

        total_weight = sum(self._weights.values()) or 1.0

        while active:
            for name in list(active.keys()):
                try:
                    record = next(active[name])
                    yield name, record
                except StopIteration:
                    del active[name]

    def clear(self):
        self.components.clear()
        self._weights.clear()

    def get_weights(self) -> Dict[str, float]:
        return dict(self._weights)


class DomainMixture:
    def __init__(self, domain_weights: Dict[str, float]):
        self.domain_weights = domain_weights
        self._domain_buffers: Dict[str, List[SFTRecord]] = {}

    def add_record(self, record: SFTRecord):
        domain = record.domain or "unknown"
        if domain not in self._domain_buffers:
            self._domain_buffers[domain] = []
        self._domain_buffers[domain].append(record)

    def mixture(self) -> Iterator[SFTRecord]:
        import random
        rng = random.Random(42)

        active_domains = {d: 0 for d in self._domain_buffers if d in self.domain_weights}
        if not active_domains:
            for buf in self._domain_buffers.values():
                yield from buf
            return

        total_weight = sum(self.domain_weights.get(d, 1.0) for d in active_domains) or 1.0

        while active_domains:
            domains = list(active_domains.keys())
            weights = [self.domain_weights.get(d, 1.0) / total_weight for d in domains]
            chosen = rng.choices(domains, weights=weights, k=1)[0]

            buf = self._domain_buffers.get(chosen, [])
            idx = active_domains[chosen]

            if idx < len(buf):
                yield buf[idx]
                active_domains[chosen] = idx + 1
            else:
                del active_domains[chosen]
