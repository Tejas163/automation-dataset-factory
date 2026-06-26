import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
from datetime import datetime


@dataclass
class RepoSource:
    url: str = ""
    branch: str = "main"
    license: str = ""
    source: str = "git"


@dataclass
class ProductionManifest:
    dataset_version: str = "1.0.0"
    created_at: str = ""
    total_records: int = 0
    total_repos: int = 0
    domains: Dict[str, int] = field(default_factory=dict)
    task_families: Dict[str, int] = field(default_factory=dict)
    difficulty_distribution: Dict[str, int] = field(default_factory=dict)
    backend_distribution: Dict[str, int] = field(default_factory=dict)
    repository_provenance: List[Dict[str, Any]] = field(default_factory=list)
    licenses: Dict[str, int] = field(default_factory=dict)
    quality_metrics: Dict[str, float] = field(default_factory=dict)
    token_counts: Dict[str, int] = field(default_factory=dict)
    estimated_training_cost: Dict[str, float] = field(default_factory=dict)
    split_sizes: Dict[str, int] = field(default_factory=dict)
    shard_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "created_at": self.created_at or datetime.utcnow().isoformat(),
            "total_records": self.total_records,
            "total_repos": self.total_repos,
            "domains": self.domains,
            "task_families": self.task_families,
            "difficulty_distribution": self.difficulty_distribution,
            "backend_distribution": self.backend_distribution,
            "repository_provenance": self.repository_provenance,
            "licenses": self.licenses,
            "quality_metrics": self.quality_metrics,
            "token_counts": self.token_counts,
            "estimated_training_cost": self.estimated_training_cost,
            "split_sizes": self.split_sizes,
            "shard_count": self.shard_count,
        }

    def to_yaml(self) -> str:
        try:
            import yaml
            return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)
        except ImportError:
            return json.dumps(self.to_dict(), indent=2, default=str)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProductionManifest":
        return cls(
            dataset_version=data.get("dataset_version", "1.0.0"),
            created_at=data.get("created_at", ""),
            total_records=data.get("total_records", 0),
            total_repos=data.get("total_repos", 0),
            domains=data.get("domains", {}),
            task_families=data.get("task_families", {}),
            difficulty_distribution=data.get("difficulty_distribution", {}),
            backend_distribution=data.get("backend_distribution", {}),
            repository_provenance=data.get("repository_provenance", []),
            licenses=data.get("licenses", {}),
            quality_metrics=data.get("quality_metrics", {}),
            token_counts=data.get("token_counts", {}),
            estimated_training_cost=data.get("estimated_training_cost", {}),
            split_sizes=data.get("split_sizes", {}),
            shard_count=data.get("shard_count", 0),
        )

    @classmethod
    def load(cls, path: str) -> Optional["ProductionManifest"]:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith(".yaml") or path.endswith(".yml"):
                try:
                    import yaml
                    data = yaml.safe_load(f)
                except ImportError:
                    return None
            else:
                data = json.load(f)
        return cls.from_dict(data) if data else None

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            if path.endswith(".yaml") or path.endswith(".yml"):
                f.write(self.to_yaml())
            else:
                f.write(self.to_json())


def load_repo_manifest(path: str) -> List[RepoSource]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Manifest not found: {path}")
    repos = []
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".yaml") or path.endswith(".yml"):
            try:
                import yaml
                data = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML required for YAML manifest")
            repo_list = data.get("repositories", []) if isinstance(data, dict) else data
        elif path.endswith(".txt"):
            repo_list = [{"url": line.strip()} for line in f if line.strip() and not line.startswith("#")]
        else:
            data = json.load(f)
            repo_list = data if isinstance(data, list) else data.get("repositories", [])
    for entry in repo_list:
        if isinstance(entry, str):
            repos.append(RepoSource(url=entry))
        elif isinstance(entry, dict):
            repos.append(RepoSource(
                url=entry.get("url", ""),
                branch=entry.get("branch", "main"),
                license=entry.get("license", ""),
                source=entry.get("source", "git"),
            ))
    return repos
