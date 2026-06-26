import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from ..ir.models import SFTRecord


@dataclass
class DatasetStatistics:
    total_records: int = 0
    total_deduped: int = 0
    domain_distribution: Dict[str, int] = field(default_factory=dict)
    task_family_distribution: Dict[str, int] = field(default_factory=dict)
    difficulty_distribution: Dict[str, int] = field(default_factory=dict)
    backend_distribution: Dict[str, int] = field(default_factory=dict)
    quality_distribution: Dict[str, int] = field(default_factory=dict)
    curriculum_distribution: Dict[str, int] = field(default_factory=dict)
    avg_quality_score: float = 0.0
    min_quality_score: float = 1.0
    max_quality_score: float = 0.0
    avg_instruction_length: float = 0.0
    avg_output_length: float = 0.0
    total_instruction_chars: int = 0
    total_output_chars: int = 0
    unique_records: int = 0
    duplicate_count: int = 0
    repository_provenance: Dict[str, int] = field(default_factory=dict)
    license_distribution: Dict[str, int] = field(default_factory=dict)
    shard_count: int = 0
    split_sizes: Dict[str, int] = field(default_factory=dict)

    def update(self, record: SFTRecord, repo_url: str = "", license_info: str = ""):
        self.total_records += 1
        domain = record.domain or "unknown"
        self.domain_distribution[domain] = self.domain_distribution.get(domain, 0) + 1
        tf = record.metadata.task_family or record.task or "unknown"
        self.task_family_distribution[tf] = self.task_family_distribution.get(tf, 0) + 1
        diff = record.difficulty or "INTERMEDIATE"
        self.difficulty_distribution[diff] = self.difficulty_distribution.get(diff, 0) + 1
        bk = record.metadata.backend or "unknown"
        self.backend_distribution[bk] = self.backend_distribution.get(bk, 0) + 1
        qs = record.metadata.quality_score
        bucket = self._quality_bucket(qs)
        self.quality_distribution[bucket] = self.quality_distribution.get(bucket, 0) + 1
        self.avg_quality_score += qs
        if qs < self.min_quality_score:
            self.min_quality_score = qs
        if qs > self.max_quality_score:
            self.max_quality_score = qs
        cl = record.metadata.curriculum_level or "unknown"
        self.curriculum_distribution[cl] = self.curriculum_distribution.get(cl, 0) + 1
        self.total_instruction_chars += len(record.instruction or "")
        self.total_output_chars += len(record.output or "")
        if repo_url:
            self.repository_provenance[repo_url] = self.repository_provenance.get(repo_url, 0) + 1
        if license_info:
            self.license_distribution[license_info] = self.license_distribution.get(license_info, 0) + 1

    def finalize(self):
        if self.total_records > 0:
            self.avg_quality_score /= self.total_records
            self.avg_instruction_length = self.total_instruction_chars / self.total_records
            self.avg_output_length = self.total_output_chars / self.total_records

    def _quality_bucket(self, score: float) -> str:
        if score >= 0.9:
            return "0.9-1.0"
        elif score >= 0.7:
            return "0.7-0.9"
        elif score >= 0.5:
            return "0.5-0.7"
        elif score >= 0.3:
            return "0.3-0.5"
        else:
            return "0.0-0.3"

    def to_dict(self) -> Dict:
        return {
            "total_records": self.total_records,
            "total_deduped": self.total_deduped,
            "domain_distribution": dict(sorted(self.domain_distribution.items(), key=lambda x: -x[1])),
            "task_family_distribution": dict(sorted(self.task_family_distribution.items(), key=lambda x: -x[1])),
            "difficulty_distribution": dict(sorted(self.difficulty_distribution.items(), key=lambda x: -x[1])),
            "backend_distribution": dict(sorted(self.backend_distribution.items(), key=lambda x: -x[1])),
            "quality_distribution": dict(sorted(self.quality_distribution.items(), key=lambda x: -x[1])),
            "curriculum_distribution": dict(sorted(self.curriculum_distribution.items(), key=lambda x: -x[1])),
            "avg_quality_score": round(self.avg_quality_score, 4),
            "min_quality_score": round(self.min_quality_score, 4),
            "max_quality_score": round(self.max_quality_score, 4),
            "avg_instruction_length": round(self.avg_instruction_length, 1),
            "avg_output_length": round(self.avg_output_length, 1),
            "unique_records": self.unique_records,
            "duplicate_count": self.duplicate_count,
            "repository_provenance": dict(sorted(self.repository_provenance.items(), key=lambda x: -x[1])),
            "license_distribution": dict(sorted(self.license_distribution.items(), key=lambda x: -x[1])),
            "shard_count": self.shard_count,
            "split_sizes": self.split_sizes,
        }
