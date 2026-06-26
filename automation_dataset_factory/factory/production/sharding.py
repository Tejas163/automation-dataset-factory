import os
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional
from ..ir.models import SFTRecord


@dataclass
class ShardInfo:
    split: str = ""
    shard_index: int = 0
    path: str = ""
    format: str = "jsonl"
    record_count: int = 0
    total_tokens: int = 0
    file_size_bytes: int = 0


class ShardWriter:
    def __init__(self, output_dir: str, split: str, format: str = "jsonl",
                 records_per_shard: int = 10000):
        self.output_dir = os.path.join(output_dir, split)
        self.split = split
        self.format = format
        self.records_per_shard = records_per_shard
        self._current_shard: int = 0
        self._current_records: List[SFTRecord] = []
        self._current_tokens: int = 0
        self.shards: List[ShardInfo] = []
        os.makedirs(self.output_dir, exist_ok=True)

    def write(self, record: SFTRecord, token_count: int = 0):
        self._current_records.append(record)
        self._current_tokens += token_count
        if len(self._current_records) >= self.records_per_shard:
            self._flush()

    def _flush(self):
        if not self._current_records:
            return
        path = os.path.join(self.output_dir, f"shard-{self._current_shard:05d}.{self.format}")
        file_size = self._write_shard(path, self._current_records)
        self.shards.append(ShardInfo(
            split=self.split,
            shard_index=self._current_shard,
            path=path,
            format=self.format,
            record_count=len(self._current_records),
            total_tokens=self._current_tokens,
            file_size_bytes=file_size,
        ))
        self._current_shard += 1
        self._current_records = []
        self._current_tokens = 0

    def _write_shard(self, path: str, records: List[SFTRecord]) -> int:
        if self.format == "parquet":
            return self._write_parquet(path, records)
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), default=str) + "\n")
        return os.path.getsize(path)

    def _write_parquet(self, path: str, records: List[SFTRecord]) -> int:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for parquet output")
        rows = [rec.to_dict() for rec in records]
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, path)
        return os.path.getsize(path)

    def flush(self):
        self._flush()

    def close(self):
        self.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_shard(path: str) -> Iterator[SFTRecord]:
    from ..ir.models import SFTRecord, SFTMetadata
    if path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pyarrow required for parquet reading")
        table = pq.read_table(path)
        for i in range(table.num_rows):
            row = {k: table.column(k)[i].as_py() for k in table.column_names}
            md = row.get("metadata", {}) or {}
            yield SFTRecord(
                id=str(row.get("id", "")),
                task=str(row.get("task", "")),
                difficulty=str(row.get("difficulty", "")),
                domain=str(row.get("domain", "")),
                instruction=str(row.get("instruction", "")),
                input=str(row.get("input", "")),
                output=str(row.get("output", "")),
                metadata=SFTMetadata(
                    backend=md.get("backend", "") if isinstance(md, dict) else "",
                    workflow_id=md.get("workflow_id", "") if isinstance(md, dict) else "",
                    complexity=float(md.get("complexity", 0.0)) if isinstance(md, dict) else 0.0,
                    strategy=md.get("strategy", "") if isinstance(md, dict) else "",
                    template=md.get("template", "") if isinstance(md, dict) else "",
                    mutation_history=md.get("mutation_history", []) if isinstance(md, dict) else [],
                    curriculum_level=md.get("curriculum_level", "") if isinstance(md, dict) else "",
                    execution_validated=bool(md.get("execution_validated", False)) if isinstance(md, dict) else False,
                    generation_seed=int(md.get("generation_seed", 0)) if isinstance(md, dict) else 0,
                    quality_score=float(md.get("quality_score", 1.0)) if isinstance(md, dict) else 1.0,
                    task_family=md.get("task_family", "") if isinstance(md, dict) else "",
                    domains=md.get("domains", []) if isinstance(md, dict) else [],
                ),
            )
    else:
        from ..ir.models import SFTRecord, SFTMetadata
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                md = d.get("metadata", {}) or {}
                yield SFTRecord(
                    id=str(d.get("id", "")),
                    task=str(d.get("task", "")),
                    difficulty=str(d.get("difficulty", "")),
                    domain=str(d.get("domain", "")),
                    instruction=str(d.get("instruction", "")),
                    input=str(d.get("input", "")),
                    output=str(d.get("output", "")),
                    metadata=SFTMetadata(
                        backend=md.get("backend", "") if isinstance(md, dict) else "",
                        workflow_id=md.get("workflow_id", "") if isinstance(md, dict) else "",
                        complexity=float(md.get("complexity", 0.0)) if isinstance(md, dict) else 0.0,
                        strategy=md.get("strategy", "") if isinstance(md, dict) else "",
                        template=md.get("template", "") if isinstance(md, dict) else "",
                        mutation_history=md.get("mutation_history", []) if isinstance(md, dict) else [],
                        curriculum_level=md.get("curriculum_level", "") if isinstance(md, dict) else "",
                        execution_validated=bool(md.get("execution_validated", False)) if isinstance(md, dict) else False,
                        generation_seed=int(md.get("generation_seed", 0)) if isinstance(md, dict) else 0,
                        quality_score=float(md.get("quality_score", 1.0)) if isinstance(md, dict) else 1.0,
                        task_family=md.get("task_family", "") if isinstance(md, dict) else "",
                        domains=md.get("domains", []) if isinstance(md, dict) else [],
                    ),
                )


def list_shards(dataset_dir: str) -> List[ShardInfo]:
    shards = []
    for split in ["train", "validation", "test"]:
        split_dir = os.path.join(dataset_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for fname in sorted(os.listdir(split_dir)):
            if fname.endswith(".jsonl") or fname.endswith(".parquet"):
                path = os.path.join(split_dir, fname)
                fmt = "parquet" if fname.endswith(".parquet") else "jsonl"
                idx = int(fname.replace("shard-", "").replace(f".{fmt}", ""))
                shards.append(ShardInfo(
                    split=split, shard_index=idx, path=path,
                    format=fmt, file_size_bytes=os.path.getsize(path),
                ))
    return shards
