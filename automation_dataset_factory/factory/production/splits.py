import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple
from ..ir.models import SFTRecord


@dataclass
class SplitResult:
    train_count: int = 0
    val_count: int = 0
    test_count: int = 0
    train_tokens: int = 0
    val_tokens: int = 0
    test_tokens: int = 0
    split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)


class Splitter:
    def __init__(self, train_ratio: float = 0.8, val_ratio: float = 0.1,
                 test_ratio: float = 0.1, seed: int = 42):
        total = train_ratio + val_ratio + test_ratio
        self.train_ratio = train_ratio / total
        self.val_ratio = val_ratio / total
        self.test_ratio = test_ratio / total
        self.seed = seed

    def assign(self, record_id: str) -> str:
        h = hashlib.sha256(f"{record_id}:{self.seed}".encode("utf-8")).hexdigest()
        val = int(h[:8], 16) / 0xFFFFFFFF
        if val < self.train_ratio:
            return "train"
        elif val < self.train_ratio + self.val_ratio:
            return "validation"
        return "test"

    def split_stream(self, records: Iterator[Tuple[SFTRecord, int]]) -> Iterator[Tuple[str, SFTRecord, int]]:
        for record, token_count in records:
            split = self.assign(record.id)
            yield split, record, token_count

    def compute_stats(self, splits: List[str], token_counts: List[int]) -> SplitResult:
        result = SplitResult()
        for s, t in zip(splits, token_counts):
            if s == "train":
                result.train_count += 1
                result.train_tokens += t
            elif s == "validation":
                result.val_count += 1
                result.val_tokens += t
            else:
                result.test_count += 1
                result.test_tokens += t
        return result
