import hashlib
from typing import Dict, Iterator, List, Optional, Set, Tuple
from ..ir.models import SFTRecord


class Deduplicator:
    def __init__(self, use_content: bool = True, use_instruction: bool = True):
        self.use_content = use_content
        self.use_instruction = use_instruction
        self._seen: Set[str] = set()
        self.dedup_count: int = 0
        self.total_seen: int = 0

    def _signature(self, record: SFTRecord) -> str:
        parts = []
        if self.use_instruction:
            parts.append(record.instruction or "")
        if self.use_content:
            parts.append(record.output or "")
        parts.append(record.input or "")
        parts.append(record.task or "")
        parts.append(record.domain or "")
        parts.append(record.metadata.workflow_id or "")
        raw = "|".join(parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def is_duplicate(self, record: SFTRecord) -> bool:
        sig = self._signature(record)
        self.total_seen += 1
        if sig in self._seen:
            self.dedup_count += 1
            return True
        self._seen.add(sig)
        return False

    def filter(self, records: Iterator[SFTRecord]) -> Iterator[SFTRecord]:
        for record in records:
            if not self.is_duplicate(record):
                yield record

    def reset(self):
        self._seen.clear()
        self.dedup_count = 0
        self.total_seen = 0

    @property
    def unique_count(self) -> int:
        return self.total_seen - self.dedup_count
