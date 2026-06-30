import math
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from ..ir.models import SFTRecord, Workflow


@dataclass
class QualityScore:
    overall: float = 1.0
    instruction_uniqueness: float = 1.0
    complexity_balance: float = 1.0
    length_adequacy: float = 1.0
    domain_relevance: float = 1.0
    field_completeness: float = 1.0


@dataclass
class QualityConfig:
    min_instruction_length: int = 10
    max_instruction_length: int = 2048
    min_output_length: int = 5
    max_output_length: int = 8192
    min_input_length: int = 0
    min_complexity: float = 0.1
    length_penalty_exponent: float = 0.5
    duplicate_signature_threshold: int = 0


class QualityScorer:
    def __init__(self, config: Optional[QualityConfig] = None):
        self.config = config or QualityConfig()
        self._seen_signatures: Set[str] = set()

    def score_record(self, record: SFTRecord) -> QualityScore:
        scores = {}
        scores["field_completeness"] = self._score_completeness(record)
        scores["length_adequacy"] = self._score_length(record)
        scores["complexity_balance"] = self._score_complexity(record)
        scores["domain_relevance"] = self._score_domain(record)
        sig = self._signature(record)
        scores["instruction_uniqueness"] = 0.0 if sig in self._seen_signatures else 1.0
        self._seen_signatures.add(sig)
        overall = sum(scores.values()) / len(scores)
        return QualityScore(
            overall=round(overall, 4),
            instruction_uniqueness=scores["instruction_uniqueness"],
            complexity_balance=scores["complexity_balance"],
            length_adequacy=scores["length_adequacy"],
            domain_relevance=scores["domain_relevance"],
            field_completeness=scores["field_completeness"],
        )

    def _score_completeness(self, record: SFTRecord) -> float:
        fields = [
            bool(record.id), bool(record.task), bool(record.difficulty),
            bool(record.domain), bool(record.instruction), bool(record.output),
        ]
        return sum(fields) / len(fields)

    def _score_length(self, record: SFTRecord) -> float:
        ilen = len(record.instruction)
        olen = len(record.output)
        if ilen < self.config.min_instruction_length or ilen > self.config.max_instruction_length:
            return 0.3
        if olen < self.config.min_output_length or olen > self.config.max_output_length:
            return 0.3
        ideal_ilen = 128
        ideal_olen = 512
        i_score = math.exp(-self.config.length_penalty_exponent * abs(ilen - ideal_ilen) / ideal_ilen)
        o_score = math.exp(-self.config.length_penalty_exponent * abs(olen - ideal_olen) / ideal_olen)
        return (i_score + o_score) / 2

    def _score_complexity(self, record: SFTRecord) -> float:
        c = record.metadata.complexity
        if c < self.config.min_complexity:
            return 0.5
        return min(1.0, c / 10.0 + 0.5)

    def _score_domain(self, record: SFTRecord) -> float:
        if record.domain and record.domain.strip():
            return 1.0
        return 0.5

    def _signature(self, record: SFTRecord) -> str:
        raw = f"{record.instruction}|{record.input}|{record.output}|{record.task}|{record.metadata.workflow_id}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def is_acceptable(self, score: QualityScore, threshold: float = 0.3) -> bool:
        return score.overall >= threshold and score.instruction_uniqueness > 0.0

    def reset(self):
        self._seen_signatures.clear()
