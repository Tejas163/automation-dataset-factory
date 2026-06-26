import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime
from .statistics import DatasetStatistics
from .manifest import ProductionManifest


@dataclass
class DatasetReport:
    dataset_version: str = "1.0.0"
    generated_at: str = ""
    statistics: DatasetStatistics = field(default_factory=DatasetStatistics)
    token_stats: Dict[str, Any] = field(default_factory=dict)
    split_details: Dict[str, int] = field(default_factory=dict)
    shard_details: List[Dict[str, Any]] = field(default_factory=list)
    validation_results: List[Dict[str, Any]] = field(default_factory=list)
    config_used: Dict[str, Any] = field(default_factory=dict)
    estimated_training_cost: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "generated_at": self.generated_at or datetime.utcnow().isoformat(),
            "statistics": self.statistics.to_dict() if hasattr(self.statistics, "to_dict") else {},
            "token_stats": self.token_stats,
            "split_details": self.split_details,
            "shard_details": self.shard_details,
            "validation_results": self.validation_results,
            "config_used": self.config_used,
            "estimated_training_cost": self.estimated_training_cost,
        }

    def to_markdown(self) -> str:
        stats = self.statistics
        lines = []
        lines.append("# Dataset Report\n")
        lines.append(f"**Version:** {self.dataset_version}")
        lines.append(f"**Generated:** {self.generated_at}\n")

        lines.append("## Overview\n")
        lines.append(f"- Total records: {stats.total_records}")
        lines.append(f"- Unique records: {stats.unique_records}")
        lines.append(f"- Duplicates removed: {stats.duplicate_count}")
        lines.append(f"- Total repos: {len(stats.repository_provenance)}")
        lines.append(f"- Shards: {stats.shard_count}")
        lines.append("")

        lines.append("## Split Sizes\n")
        for split, count in sorted(stats.split_sizes.items()):
            lines.append(f"- {split}: {count}")
        lines.append("")

        lines.append("## Domain Distribution\n")
        for domain, count in sorted(stats.domain_distribution.items(), key=lambda x: -x[1]):
            pct = 100 * count / max(stats.total_records, 1)
            lines.append(f"- {domain}: {count} ({pct:.1f}%)")
        lines.append("")

        lines.append("## Task Family Distribution\n")
        for tf, count in sorted(stats.task_family_distribution.items(), key=lambda x: -x[1]):
            pct = 100 * count / max(stats.total_records, 1)
            lines.append(f"- {tf}: {count} ({pct:.1f}%)")
        lines.append("")

        lines.append("## Difficulty Distribution\n")
        for diff, count in sorted(stats.difficulty_distribution.items(), key=lambda x: -x[1]):
            pct = 100 * count / max(stats.total_records, 1)
            lines.append(f"- {diff}: {count} ({pct:.1f}%)")
        lines.append("")

        lines.append("## Backend Distribution\n")
        for bk, count in sorted(stats.backend_distribution.items(), key=lambda x: -x[1]):
            pct = 100 * count / max(stats.total_records, 1)
            lines.append(f"- {bk}: {count} ({pct:.1f}%)")
        lines.append("")

        lines.append("## Quality Metrics\n")
        lines.append(f"- Average quality score: {stats.avg_quality_score:.3f}")
        lines.append(f"- Min quality score: {stats.min_quality_score:.3f}")
        lines.append(f"- Max quality score: {stats.max_quality_score:.3f}")
        lines.append(f"- Avg instruction length: {stats.avg_instruction_length:.1f} chars")
        lines.append(f"- Avg output length: {stats.avg_output_length:.1f} chars")
        lines.append("")

        if self.token_stats:
            lines.append("## Token Statistics\n")
            lines.append(f"- Total tokens: {self.token_stats.get('total_tokens', 0):,}")
            lines.append(f"- Avg tokens per record: {self.token_stats.get('avg_tokens_per_record', 0):.1f}")
            lines.append(f"- Max tokens: {self.token_stats.get('max_tokens', 0):,}")
            lines.append(f"- Min tokens: {self.token_stats.get('min_tokens', 0):,}")
            lines.append("")
            if "token_buckets" in self.token_stats:
                lines.append("### Token Buckets\n")
                for bucket, count in sorted(self.token_stats["token_buckets"].items()):
                    lines.append(f"- {bucket}: {count}")
                lines.append("")

        if self.estimated_training_cost:
            lines.append("## Estimated Training Cost\n")
            for k, v in self.estimated_training_cost.items():
                lines.append(f"- {k}: {v}")
            lines.append("")

        if self.validation_results:
            valid_count = sum(1 for r in self.validation_results if r.get("valid", False))
            lines.append(f"## Validation\n")
            lines.append(f"- Shards validated: {len(self.validation_results)}")
            lines.append(f"- Valid: {valid_count}")
            lines.append(f"- Failed: {len(self.validation_results) - valid_count}")
            lines.append("")

        lines.append("## Repository Provenance\n")
        for repo, count in sorted(stats.repository_provenance.items(), key=lambda x: -x[1]):
            lines.append(f"- {repo}: {count} records")
        lines.append("")

        return "\n".join(lines)

    def save_markdown(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())

    def save_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def build_production_manifest(
    stats: DatasetStatistics,
    token_stats: Dict[str, Any],
    split_details: Dict[str, int],
    shard_count: int,
    config_used: Dict[str, Any],
) -> ProductionManifest:
    cost_per_million_tokens = 0.15
    total_tokens = token_stats.get("total_tokens", 0)
    training_cost = {
        "cost_per_million_tokens": cost_per_million_tokens,
        "estimated_tokens": total_tokens,
        "estimated_cost_usd": round(total_tokens / 1_000_000 * cost_per_million_tokens, 2),
        "gpu_hours_estimate": round(total_tokens / 1_000_000 * 0.5, 1),
    }

    manifest = ProductionManifest(
        dataset_version="1.0.0",
        created_at=datetime.utcnow().isoformat(),
        total_records=stats.unique_records or stats.total_records,
        total_repos=len(stats.repository_provenance),
        domains=stats.domain_distribution,
        task_families=stats.task_family_distribution,
        difficulty_distribution=stats.difficulty_distribution,
        backend_distribution=stats.backend_distribution,
        repository_provenance=[
            {"url": k, "records": v} for k, v in stats.repository_provenance.items()
        ],
        licenses=stats.license_distribution,
        quality_metrics={
            "avg_quality_score": round(stats.avg_quality_score, 4),
            "min_quality_score": round(stats.min_quality_score, 4),
            "max_quality_score": round(stats.max_quality_score, 4),
            "avg_instruction_length": round(stats.avg_instruction_length, 1),
            "avg_output_length": round(stats.avg_output_length, 1),
        },
        token_counts={
            "total_tokens": token_stats.get("total_tokens", 0),
            "avg_tokens_per_record": round(token_stats.get("avg_tokens_per_record", 0), 1),
            "max_tokens": token_stats.get("max_tokens", 0),
        },
        estimated_training_cost=training_cost,
        split_sizes=split_details,
        shard_count=shard_count,
    )
    return manifest
