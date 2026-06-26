import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from ..ir.models import SFTRecord


@dataclass
class TokenCount:
    instruction_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class TokenizerStats:
    total_tokens: int = 0
    total_instruction_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    avg_tokens_per_record: float = 0.0
    max_tokens: int = 0
    min_tokens: int = 0
    token_buckets: Dict[str, int] = field(default_factory=lambda: {
        "0-256": 0, "256-512": 0, "512-1024": 0, "1024-2048": 0,
        "2048-4096": 0, "4096+": 0,
    })
    records_tokenized: int = 0


class Tokenizer:
    def __init__(self, encoding: str = "cl100k_base"):
        self._encoding = encoding
        self._tiktoken = None

    def _get_encoder(self):
        if self._tiktoken is None:
            try:
                import tiktoken
                self._tiktoken = tiktoken.get_encoding(self._encoding)
            except ImportError:
                self._tiktoken = None
        return self._tiktoken

    def count(self, text: str) -> int:
        encoder = self._get_encoder()
        if encoder:
            return len(encoder.encode(text))
        return self._count_words(text)

    def _count_words(self, text: str) -> int:
        return len(re.findall(r'\w+|[^\w\s]', text, re.UNICODE))

    def count_record(self, record: SFTRecord) -> TokenCount:
        instruction_tokens = self.count(record.instruction or "")
        input_tokens = self.count(record.input or "")
        output_tokens = self.count(record.output or "")
        total = instruction_tokens + input_tokens + output_tokens
        return TokenCount(
            instruction_tokens=instruction_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
        )

    def tokenize_record(self, record: SFTRecord) -> SFTRecord:
        tc = self.count_record(record)
        record.metadata.complexity = tc.total_tokens / 100.0
        return record

    def compute_stats(self, counts: List[TokenCount]) -> TokenizerStats:
        stats = TokenizerStats()
        if not counts:
            return stats
        stats.records_tokenized = len(counts)
        stats.total_tokens = sum(c.total_tokens for c in counts)
        stats.total_instruction_tokens = sum(c.instruction_tokens for c in counts)
        stats.total_input_tokens = sum(c.input_tokens for c in counts)
        stats.total_output_tokens = sum(c.output_tokens for c in counts)
        stats.avg_tokens_per_record = stats.total_tokens / len(counts)
        all_tokens = [c.total_tokens for c in counts]
        stats.max_tokens = max(all_tokens)
        stats.min_tokens = min(all_tokens)
        for t in all_tokens:
            if t <= 256:
                stats.token_buckets["0-256"] += 1
            elif t <= 512:
                stats.token_buckets["256-512"] += 1
            elif t <= 1024:
                stats.token_buckets["512-1024"] += 1
            elif t <= 2048:
                stats.token_buckets["1024-2048"] += 1
            elif t <= 4096:
                stats.token_buckets["2048-4096"] += 1
            else:
                stats.token_buckets["4096+"] += 1
        return stats
