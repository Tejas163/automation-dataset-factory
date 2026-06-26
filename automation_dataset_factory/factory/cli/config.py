import json
import yaml
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FactoryConfig:
    num_workflows: int = 10000
    batch_size: int = 100
    seed: int = 42
    strategy: str = "balanced"
    domains: List[str] = field(default_factory=lambda: ["cloud_compute", "cloud_networking", "cloud_storage", "devops_pipeline", "security_operations", "monitoring_incident", "database", "kubernetes", "itsm_servicenow", "finops"])
    validate: bool = True
    repair: bool = True
    deduplicate: bool = True
    output_format: str = "jsonl"
    output_path: str = "dataset.jsonl"
    streaming: bool = True
    checkpoints: bool = True
    checkpoint_frequency: int = 5000
    llm_paraphrasing: bool = False
    llm_endpoint: str = "http://localhost:8080/v1/completions"
    curriculum: bool = False
    backend: str = "ir"
    verbose: bool = False
    log_level: str = "INFO"

    @classmethod
    def load(cls, path: str) -> 'FactoryConfig':
        if path.endswith(('.yaml', '.yml')):
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
        else:
            with open(path, 'r') as f:
                data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in self.__dataclass_fields__.values()}
