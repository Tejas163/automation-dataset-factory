import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from ..ir.models import SFTRecord, SFTMetadata


@dataclass
class ValidationError:
    shard_path: str = ""
    line_number: int = 0
    field: str = ""
    message: str = ""


@dataclass
class ValidationResult:
    shard_path: str = ""
    valid: bool = True
    record_count: int = 0
    errors: List[ValidationError] = field(default_factory=list)
    file_size_bytes: int = 0
    format: str = ""

    def report(self) -> str:
        lines = [f"Shard: {self.shard_path}"]
        lines.append(f"  Valid: {self.valid}")
        lines.append(f"  Records: {self.record_count}")
        lines.append(f"  Size: {self.file_size_bytes} bytes")
        lines.append(f"  Format: {self.format}")
        if self.errors:
            lines.append(f"  Errors: {len(self.errors)}")
            for err in self.errors[:10]:
                lines.append(f"    Line {err.line_number}: {err.field} - {err.message}")
        return "\n".join(lines)


REQUIRED_FIELDS = {"id", "task", "difficulty", "domain", "instruction", "output"}
METADATA_FIELDS = {"backend", "workflow_id", "quality_score", "task_family"}
VALID_DIFFICULTIES = {"BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"}


class ShardValidator:
    def __init__(self, strict: bool = True):
        self.strict = strict

    def validate_file(self, path: str) -> ValidationResult:
        result = ValidationResult(
            shard_path=path,
            file_size_bytes=os.path.getsize(path),
            format="parquet" if path.endswith(".parquet") else "jsonl",
        )
        if path.endswith(".parquet"):
            return self._validate_parquet(path, result)
        return self._validate_jsonl(path, result)

    def _validate_jsonl(self, path: str, result: ValidationResult) -> ValidationResult:
        line_number = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line_number += 1
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    result.valid = False
                    result.errors.append(ValidationError(
                        shard_path=path, line_number=line_number,
                        field="json", message=str(e),
                    ))
                    continue
                self._validate_record(data, path, line_number, result)
        result.record_count = line_number
        return result

    def _validate_parquet(self, path: str, result: ValidationResult) -> ValidationResult:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            result.valid = False
            result.errors.append(ValidationError(
                shard_path=path, line_number=0,
                field="import", message="pyarrow not installed",
            ))
            return result
        try:
            table = pq.read_table(path)
            result.record_count = table.num_rows
            for i in range(min(table.num_rows, 100)):
                row = {}
                for k in table.column_names:
                    row[k] = table.column(k)[i].as_py()
                self._validate_record(row, path, i + 1, result)
        except Exception as e:
            result.valid = False
            result.errors.append(ValidationError(
                shard_path=path, line_number=0,
                field="parquet", message=str(e),
            ))
        return result

    def _validate_record(self, data: Dict, path: str, line: int, result: ValidationResult):
        for field in REQUIRED_FIELDS:
            if field not in data or data.get(field) is None or data.get(field) == "":
                if field == "input":
                    continue
                result.valid = False
                result.errors.append(ValidationError(
                    shard_path=path, line_number=line,
                    field=field, message=f"Missing required field: {field}",
                ))

        if "metadata" in data and isinstance(data["metadata"], dict):
            md = data["metadata"]
            for field in METADATA_FIELDS:
                if field not in md:
                    continue

        diff = data.get("difficulty", "")
        if diff and diff not in VALID_DIFFICULTIES:
            result.valid = False
            result.errors.append(ValidationError(
                shard_path=path, line_number=line,
                field="difficulty", message=f"Invalid difficulty: {diff}",
            ))

        inst = data.get("instruction", "")
        if not inst or len(inst) < 5:
            result.valid = False
            result.errors.append(ValidationError(
                shard_path=path, line_number=line,
                field="instruction", message="Instruction too short",
            ))

        output = data.get("output", "")
        if not output or len(output) < 5:
            result.valid = False
            result.errors.append(ValidationError(
                shard_path=path, line_number=line,
                field="output", message="Output too short",
            ))

        if self.strict and "metadata" in data and isinstance(data["metadata"], dict):
            qs = data["metadata"].get("quality_score", 1.0)
            if isinstance(qs, (int, float)) and (qs < 0.0 or qs > 1.0):
                result.valid = False
                result.errors.append(ValidationError(
                    shard_path=path, line_number=line,
                    field="quality_score", message=f"Out of range: {qs}",
                ))


def validate_all_shards(dataset_dir: str) -> List[ValidationResult]:
    from .sharding import list_shards
    shards = list_shards(dataset_dir)
    validator = ShardValidator()
    results = []
    for shard in shards:
        result = validator.validate_file(shard.path)
        results.append(result)
    return results
