import os
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional
from .sharding import ShardWriter, ShardInfo
from ..ir.models import SFTRecord


@dataclass
class PackageResult:
    output_dir: str = ""
    formats: List[str] = field(default_factory=lambda: ["jsonl", "parquet"])
    shards: List[ShardInfo] = field(default_factory=list)
    total_records: int = 0
    total_shards: int = 0


def package_records(
    records: Iterator[SFTRecord],
    output_dir: str,
    formats: List[str] = None,
    records_per_shard: int = 10000,
    token_counts: Dict[str, int] = None,
) -> PackageResult:
    if formats is None:
        formats = ["jsonl", "parquet"]
    result = PackageResult(output_dir=output_dir, formats=formats)
    token_counts = token_counts or {}
    writers = {}

    for fmt in formats:
        writers[fmt] = ShardWriter(
            output_dir=output_dir, split="all", format=fmt,
            records_per_shard=records_per_shard,
        )

    idx = 0
    for record in records:
        tokens = token_counts.get(record.id, 0)
        for fmt in formats:
            writers[fmt].write(record, token_count=tokens)
        idx += 1

    result.total_records = idx
    for fmt in formats:
        writers[fmt].close()
        result.shards.extend(writers[fmt].shards)
    result.total_shards = len(result.shards)

    for fmt in formats:
        _write_shard_index(result, fmt)

    return result


def _write_shard_index(result: PackageResult, fmt: str):
    fmt_shards = [s for s in result.shards if s.format == fmt]
    if not fmt_shards:
        return
    index = {"format": fmt, "shards": []}
    for s in fmt_shards:
        index["shards"].append({
            "split": s.split,
            "shard_index": s.shard_index,
            "path": os.path.relpath(s.path, result.output_dir),
            "record_count": s.record_count,
            "total_tokens": s.total_tokens,
            "file_size_bytes": s.file_size_bytes,
        })
    index_path = os.path.join(result.output_dir, "shards", f"index_{fmt}.json")
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
