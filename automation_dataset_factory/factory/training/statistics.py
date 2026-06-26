import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..ir.models import SFTRecord


TOKEN_BUCKETS = ["0-256", "256-512", "512-1024", "1024-2048", "2048-4096", "4096+"]
RESPONSE_LENGTH_BUCKETS = ["0-50", "50-100", "100-200", "200-500", "500+"]

SUPPORTED_SEQUENCE_LENGTHS = [1024, 2048, 4096, 8192]


@dataclass
class TrainingStatistics:
    total_records: int = 0
    total_tokens: int = 0
    total_instruction_tokens: int = 0
    total_output_tokens: int = 0

    domain_distribution: Dict[str, int] = field(default_factory=dict)
    task_family_distribution: Dict[str, int] = field(default_factory=dict)
    backend_distribution: Dict[str, int] = field(default_factory=dict)
    difficulty_distribution: Dict[str, int] = field(default_factory=dict)
    token_buckets: Dict[str, int] = field(default_factory=lambda: {b: 0 for b in TOKEN_BUCKETS})
    response_length_buckets: Dict[str, int] = field(default_factory=lambda: {b: 0 for b in RESPONSE_LENGTH_BUCKETS})

    avg_response_length: float = 0.0
    avg_response_tokens: float = 0.0
    avg_total_tokens: float = 0.0
    avg_instruction_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    max_tokens: int = 0
    min_tokens: int = 0
    total_response_chars: int = 0
    total_instruction_chars: int = 0
    total_output_chars: int = 0

    sequence_length_distribution: Dict[str, int] = field(default_factory=lambda: {str(sl): 0 for sl in SUPPORTED_SEQUENCE_LENGTHS})

    def update(self, record: SFTRecord, token_count: int = 0, output_tokens: int = 0):
        self.total_records += 1
        self.total_tokens += token_count
        self.total_instruction_tokens += token_count - output_tokens
        self.total_output_tokens += output_tokens

        domain = record.domain or "unknown"
        self.domain_distribution[domain] = self.domain_distribution.get(domain, 0) + 1

        tf = record.metadata.task_family or record.task or "unknown"
        self.task_family_distribution[tf] = self.task_family_distribution.get(tf, 0) + 1

        bk = record.metadata.backend or "unknown"
        self.backend_distribution[bk] = self.backend_distribution.get(bk, 0) + 1

        diff = record.difficulty or "INTERMEDIATE"
        self.difficulty_distribution[diff] = self.difficulty_distribution.get(diff, 0) + 1

        self._bucket_token_count(token_count)

        resp_len = len(record.output or "")
        self._bucket_response_length(resp_len)
        self.total_response_chars += resp_len
        self.total_instruction_chars += len(record.instruction or "")
        self.total_output_chars += resp_len

        if token_count > self.max_tokens:
            self.max_tokens = token_count
        if self.min_tokens == 0 or token_count < self.min_tokens:
            self.min_tokens = token_count

    def update_from_sequence(self, input_ids_len: int, labels_len: int, domain: str = "", difficulty: str = ""):
        self.total_records += 1
        self.total_tokens += input_ids_len

        if domain:
            self.domain_distribution[domain] = self.domain_distribution.get(domain, 0) + 1
        if difficulty:
            self.difficulty_distribution[difficulty] = self.difficulty_distribution.get(difficulty, 0) + 1

        self._bucket_token_count(input_ids_len)
        if input_ids_len > self.max_tokens:
            self.max_tokens = input_ids_len
        if self.min_tokens == 0 or input_ids_len < self.min_tokens:
            self.min_tokens = input_ids_len

        for sl in SUPPORTED_SEQUENCE_LENGTHS:
            if input_ids_len <= sl:
                self.sequence_length_distribution[str(sl)] += 1
                break

    def _bucket_token_count(self, count: int):
        if count <= 256:
            self.token_buckets["0-256"] += 1
        elif count <= 512:
            self.token_buckets["256-512"] += 1
        elif count <= 1024:
            self.token_buckets["512-1024"] += 1
        elif count <= 2048:
            self.token_buckets["1024-2048"] += 1
        elif count <= 4096:
            self.token_buckets["2048-4096"] += 1
        else:
            self.token_buckets["4096+"] += 1

    def _bucket_response_length(self, chars: int):
        if chars <= 50:
            self.response_length_buckets["0-50"] += 1
        elif chars <= 100:
            self.response_length_buckets["50-100"] += 1
        elif chars <= 200:
            self.response_length_buckets["100-200"] += 1
        elif chars <= 500:
            self.response_length_buckets["200-500"] += 1
        else:
            self.response_length_buckets["500+"] += 1

    def finalize(self):
        if self.total_records > 0:
            self.avg_response_length = self.total_response_chars / self.total_records
            self.avg_response_tokens = self.total_output_tokens / self.total_records
            self.avg_total_tokens = self.total_tokens / self.total_records
            self.avg_instruction_tokens = self.total_instruction_tokens / self.total_records
            self.avg_output_tokens = self.total_output_tokens / self.total_records
            self.avg_instruction_chars = self.total_instruction_chars / self.total_records
            self.avg_output_chars = self.total_output_chars / self.total_records
        else:
            self.avg_instruction_chars = 0.0
            self.avg_output_chars = 0.0

    def to_dict(self) -> Dict[str, Any]:
        self.finalize()
        return {
            "total_records": self.total_records,
            "total_tokens": self.total_tokens,
            "total_instruction_tokens": self.total_instruction_tokens,
            "total_output_tokens": self.total_output_tokens,
            "domain_distribution": dict(sorted(self.domain_distribution.items(), key=lambda x: -x[1])),
            "task_family_distribution": dict(sorted(self.task_family_distribution.items(), key=lambda x: -x[1])),
            "backend_distribution": dict(sorted(self.backend_distribution.items(), key=lambda x: -x[1])),
            "difficulty_distribution": dict(sorted(self.difficulty_distribution.items(), key=lambda x: -x[1])),
            "token_buckets": dict(sorted(self.token_buckets.items())),
            "response_length_buckets": dict(sorted(self.response_length_buckets.items())),
            "avg_response_length": round(self.avg_response_length, 1),
            "avg_response_tokens": round(self.avg_response_tokens, 1),
            "avg_total_tokens": round(self.avg_total_tokens, 1),
            "avg_instruction_tokens": round(self.avg_instruction_tokens, 1),
            "avg_output_tokens": round(self.avg_output_tokens, 1),
            "avg_instruction_chars": round(self.avg_instruction_chars, 1),
            "avg_output_chars": round(self.avg_output_chars, 1),
            "max_tokens": self.max_tokens,
            "min_tokens": self.min_tokens,
            "sequence_length_distribution": dict(sorted(self.sequence_length_distribution.items())),
        }

    def to_markdown(self) -> str:
        d = self.to_dict()
        lines = ["# Training Statistics\n"]
        lines.append(f"**Total Records:** {d['total_records']}")
        lines.append(f"**Total Tokens:** {d['total_tokens']:,}")
        lines.append(f"**Avg Total Tokens:** {d['avg_total_tokens']:.1f}")
        lines.append(f"**Avg Response Tokens:** {d['avg_response_tokens']:.1f}")
        lines.append(f"**Avg Response Length:** {d['avg_response_length']:.1f} chars")
        lines.append("")
        lines.append("## Domain Distribution")
        for k, v in d["domain_distribution"].items():
            pct = 100 * v / max(d["total_records"], 1)
            lines.append(f"- {k}: {v} ({pct:.1f}%)")
        lines.append("")
        lines.append("## Task Family Distribution")
        for k, v in d["task_family_distribution"].items():
            pct = 100 * v / max(d["total_records"], 1)
            lines.append(f"- {k}: {v} ({pct:.1f}%)")
        lines.append("")
        lines.append("## Backend Distribution")
        for k, v in d["backend_distribution"].items():
            pct = 100 * v / max(d["total_records"], 1)
            lines.append(f"- {k}: {v} ({pct:.1f}%)")
        lines.append("")
        lines.append("## Difficulty Distribution")
        for k, v in d["difficulty_distribution"].items():
            pct = 100 * v / max(d["total_records"], 1)
            lines.append(f"- {k}: {v} ({pct:.1f}%)")
        lines.append("")
        lines.append("## Token Distribution")
        for k, v in d["token_buckets"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
        lines.append("## Response Length Distribution")
        for k, v in d["response_length_buckets"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
        lines.append("## Sequence Length Distribution")
        for k, v in d["sequence_length_distribution"].items():
            lines.append(f"- {k}: {v}")
        return "\n".join(lines)

    def save_report(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())

    def save_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
