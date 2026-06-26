import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Set, Tuple

from ..ir.models import SFTRecord


VALID_DIFFICULTIES = {"BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"}
MIN_INSTRUCTION_LENGTH = 5
MIN_OUTPUT_LENGTH = 5


@dataclass
class TrainingValidationError:
    record_id: str = ""
    field: str = ""
    message: str = ""


@dataclass
class TrainingValidationResult:
    total: int = 0
    passed: int = 0
    failed: int = 0
    duplicates_removed: int = 0
    errors: List[TrainingValidationError] = field(default_factory=list)

    def merge(self, other: "TrainingValidationResult"):
        self.total += other.total
        self.passed += other.passed
        self.failed += other.failed
        self.duplicates_removed += other.duplicates_removed
        self.errors.extend(other.errors)

    def to_dict(self) -> Dict[str, any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "duplicates_removed": self.duplicates_removed,
            "error_count": len(self.errors),
        }

    def to_markdown(self) -> str:
        lines = ["## Validation Results\n"]
        lines.append(f"- Total samples: {self.total}")
        lines.append(f"- Passed: {self.passed}")
        lines.append(f"- Failed: {self.failed}")
        lines.append(f"- Duplicates removed: {self.duplicates_removed}")
        if self.errors:
            lines.append(f"\n### Errors ({len(self.errors)})\n")
            for err in self.errors[:20]:
                lines.append(f"- [{err.field}] {err.record_id}: {err.message}")
            if len(self.errors) > 20:
                lines.append(f"- ... and {len(self.errors) - 20} more errors")
        return "\n".join(lines)


class TrainingValidator:
    def __init__(self):
        self._seen_signatures: Set[str] = set()
        self._result = TrainingValidationResult()

    def validate_record(self, record: SFTRecord) -> Tuple[bool, List[TrainingValidationError]]:
        errors: List[TrainingValidationError] = []

        if not record.id:
            errors.append(TrainingValidationError(record_id=record.id, field="id", message="Missing record ID"))

        if not record.instruction or len(record.instruction.strip()) < MIN_INSTRUCTION_LENGTH:
            errors.append(TrainingValidationError(
                record_id=record.id, field="instruction",
                message=f"Instruction too short ({len(record.instruction.strip()) if record.instruction else 0} chars, min {MIN_INSTRUCTION_LENGTH})",
            ))

        if not record.output or len(record.output.strip()) < MIN_OUTPUT_LENGTH:
            errors.append(TrainingValidationError(
                record_id=record.id, field="output",
                message=f"Output too short ({len(record.output.strip()) if record.output else 0} chars, min {MIN_OUTPUT_LENGTH})",
            ))

        if record.difficulty not in VALID_DIFFICULTIES:
            errors.append(TrainingValidationError(
                record_id=record.id, field="difficulty",
                message=f"Invalid difficulty '{record.difficulty}'. Must be one of {VALID_DIFFICULTIES}",
            ))

        if not record.domain:
            errors.append(TrainingValidationError(
                record_id=record.id, field="domain",
                message="Missing domain",
            ))

        return len(errors) == 0, errors

    def _signature(self, record: SFTRecord) -> str:
        raw = (record.instruction or "")[:300] + "|||" + (record.output or "")[:300]
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def is_duplicate(self, record: SFTRecord) -> bool:
        sig = self._signature(record)
        if sig in self._seen_signatures:
            return True
        self._seen_signatures.add(sig)
        return False

    def validate_stream(
        self,
        records: Iterator[SFTRecord],
    ) -> Iterator[Tuple[SFTRecord, bool, List[TrainingValidationError]]]:
        for record in records:
            is_valid, errors = self.validate_record(record)
            if not is_valid:
                self._result.total += 1
                self._result.failed += 1
                self._result.errors.extend(errors)
                yield record, False, errors
                continue
            if self.is_duplicate(record):
                self._result.total += 1
                self._result.duplicates_removed += 1
                yield record, False, [TrainingValidationError(
                    record_id=record.id, field="duplicate",
                    message="Duplicate instruction/output pair",
                )]
                continue
            self._result.total += 1
            self._result.passed += 1
            yield record, True, []

    def get_result(self) -> TrainingValidationResult:
        return self._result

    def reset(self):
        self._seen_signatures.clear()
        self._result = TrainingValidationResult()
