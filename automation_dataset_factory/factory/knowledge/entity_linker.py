import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from ..ir.models import Workflow, Node, NodeType
from ..parsers import ParserRegistry


CANONICAL_SERVICE_IDS: Dict[str, str] = {
    "aws": "cloud:aws",
    "azure": "cloud:azure",
    "gcp": "cloud:gcp",
    "kubernetes": "container:k8s",
    "docker": "container:docker",
    "terraform": "iac:terraform",
    "github_actions": "ci:github_actions",
    "gitlab_ci": "ci:gitlab_ci",
    "jenkins": "ci:jenkins",
    "ansible": "config:ansible",
    "cloudslang": "workflow:cloudslang",
    "temporal": "workflow:temporal",
    "camunda": "workflow:camunda",
    "airflow": "workflow:airflow",
    "prefect": "workflow:prefect",
    "dagster": "workflow:dagster",
    "langgraph": "agent:langgraph",
    "crewai": "agent:crewai",
    "openai_agents": "agent:openai",
    "uipath": "rpa:uipath",
    "robocorp": "rpa:robocorp",
    "stackstorm": "workflow:stackstorm",
    "slack": "notification:slack",
    "pagerduty": "notification:pagerduty",
    "jira": "itsm:jira",
    "servicenow": "itsm:servicenow",
    "datadog": "monitoring:datadog",
    "prometheus": "monitoring:prometheus",
    "s3": "storage:s3",
    "rds": "database:rds",
    "lambda": "compute:lambda",
    "ecs": "container:ecs",
    "eks": "container:eks",
    "sqs": "messaging:sqs",
    "sns": "messaging:sns",
    "kafka": "messaging:kafka",
    "redis": "cache:redis",
    "postgres": "database:postgres",
    "mysql": "database:mysql",
    "mongodb": "database:mongodb",
}

RESOURCE_TYPE_PATTERNS: Dict[str, str] = {
    r"aws_.*": "cloud:aws",
    r"azurerm_.*": "cloud:azure",
    r"google_.*": "cloud:gcp",
    r"kubernetes_.*": "container:k8s",
    r"docker_.*": "container:docker",
    r"github_.*": "ci:github_actions",
    r"gitlab_.*": "ci:gitlab_ci",
    r"jenkins_.*": "ci:jenkins",
}

ROLE_PATTERNS: Dict[str, str] = {
    r".*admin.*": "role:administrator",
    r".*developer.*": "role:developer",
    r".*operator.*": "role:operator",
    r".*viewer.*": "role:viewer",
    r".*editor.*": "role:editor",
    r".*owner.*": "role:owner",
    r".*reader.*": "role:reader",
    r".*writer.*": "role:writer",
}


@dataclass
class LinkedEntity:
    entity_id: str = ""
    canonical_id: str = ""
    entity_type: str = ""
    entity_name: str = ""
    technology: str = ""
    confidence: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityLinkResult:
    entities: Dict[str, LinkedEntity] = field(default_factory=dict)
    resource_map: Dict[str, str] = field(default_factory=dict)
    service_map: Dict[str, str] = field(default_factory=dict)
    role_map: Dict[str, str] = field(default_factory=dict)

    def get_canonical(self, local_id: str) -> Optional[str]:
        return self.resource_map.get(local_id) or self.service_map.get(local_id)

    def resolve_entity(self, name: str) -> Optional[LinkedEntity]:
        for eid, entity in self.entities.items():
            if entity.entity_name == name or entity.canonical_id == name:
                return entity
        return None


class EntityLinker:
    def __init__(self):
        self._canonical_ids = dict(CANONICAL_SERVICE_IDS)
        self._resource_patterns = list(RESOURCE_TYPE_PATTERNS.items())
        self._role_patterns = list(ROLE_PATTERNS.items())

    def link_repository(self, repo_path: str, technologies: Dict[str, float], scan_files: List[str]) -> EntityLinkResult:
        result = EntityLinkResult()
        for tech, confidence in technologies.items():
            canonical = self._canonical_ids.get(tech, f"unknown:{tech}")
            entity = LinkedEntity(
                entity_id=str(uuid4()),
                canonical_id=canonical,
                entity_type="technology",
                entity_name=tech,
                technology=tech,
                confidence=confidence,
            )
            result.entities[tech] = entity
            result.service_map[tech] = canonical

        for fp in scan_files[:200]:
            name = fp.split("/")[-1].split("\\")[-1]
            for prefix, canonical in self._resource_patterns:
                if re.match(prefix, name):
                    entity = LinkedEntity(
                        entity_id=str(uuid4()),
                        canonical_id=canonical,
                        entity_type="resource",
                        entity_name=name,
                        confidence=0.7,
                    )
                    result.entities[name] = entity
                    result.resource_map[fp] = canonical
                    break

        return result

    def link_workflow(self, workflow: Workflow) -> EntityLinkResult:
        result = EntityLinkResult()
        for nid, node in workflow.nodes.items():
            if node.node_type in (NodeType.API, NodeType.TASK, NodeType.SCRIPT):
                name_lower = node.name.lower()
                for key, canonical in self._canonical_ids.items():
                    if key in name_lower:
                        entity = LinkedEntity(
                            entity_id=str(uuid4()),
                            canonical_id=canonical,
                            entity_type="service",
                            entity_name=node.name,
                            technology=key,
                            confidence=0.8,
                        )
                        result.entities[nid] = entity
                        result.service_map[nid] = canonical
                        break

                for pattern, role_id in self._role_patterns:
                    if re.match(pattern, name_lower):
                        entity = LinkedEntity(
                            entity_id=str(uuid4()),
                            canonical_id=role_id,
                            entity_type="role",
                            entity_name=node.name,
                            confidence=0.6,
                        )
                        result.entities[f"role:{nid}"] = entity
                        result.role_map[nid] = role_id
                        break

        return result

    def register_canonical(self, key: str, canonical_id: str):
        self._canonical_ids[key] = canonical_id

    def get_all_canonicals(self) -> Dict[str, str]:
        return dict(self._canonical_ids)
