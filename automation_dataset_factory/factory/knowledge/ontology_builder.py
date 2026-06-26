import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import Workflow, Node, NodeType
from ..parsers import ParserRegistry
from .entity_linker import EntityLinker, LinkedEntity


@dataclass
class OntologyService:
    id: str = ""
    name: str = ""
    type: str = ""
    actions: List[str] = field(default_factory=list)
    resources: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    inputs: Dict[str, str] = field(default_factory=dict)
    outputs: Dict[str, str] = field(default_factory=dict)
    roles: List[str] = field(default_factory=list)
    technology: str = ""


@dataclass
class OntologyResource:
    id: str = ""
    name: str = ""
    resource_type: str = ""
    provider: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)


@dataclass
class OntologyAction:
    id: str = ""
    name: str = ""
    service: str = ""
    input_params: List[str] = field(default_factory=list)
    output_params: List[str] = field(default_factory=list)
    requires_approval: bool = False
    error_handling: List[str] = field(default_factory=list)


@dataclass
class EnterpriseOntology:
    services: Dict[str, OntologyService] = field(default_factory=dict)
    resources: Dict[str, OntologyResource] = field(default_factory=dict)
    actions: Dict[str, OntologyAction] = field(default_factory=dict)
    roles: Dict[str, str] = field(default_factory=dict)
    domain: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "services": {k: asdict(v) for k, v in self.services.items()},
            "resources": {k: asdict(v) for k, v in self.resources.items()},
            "actions": {k: asdict(v) for k, v in self.actions.items()},
            "roles": self.roles,
        }

    def to_yaml(self) -> str:
        try:
            import yaml
            return yaml.dump(self.to_dict(), default_flow_style=False)
        except ImportError:
            return json.dumps(self.to_dict(), indent=2, default=str)

    def merge(self, other: "EnterpriseOntology"):
        self.services.update(other.services)
        self.resources.update(other.resources)
        self.actions.update(other.actions)
        self.roles.update(other.roles)


class OntologyBuilder:
    def __init__(self):
        self.linker = EntityLinker()

    def build_from_repository(self, repo_path: str, technologies: Dict[str, float], scan_files: List[str], workflows: List[Workflow]) -> EnterpriseOntology:
        ontology = EnterpriseOntology()
        techs = list(technologies.keys())
        ontology.domain = techs[0] if techs else "general"

        link_result = self.linker.link_repository(repo_path, technologies, scan_files)

        for tech, confidence in technologies.items():
            svc_id = f"svc:{tech}"
            service = OntologyService(
                id=svc_id,
                name=tech,
                type="automation",
                technology=tech,
            )
            entity = link_result.resolve_entity(tech)
            if entity:
                service.id = entity.canonical_id
            ontology.services[svc_id] = service

        for wf in workflows:
            wf_link = self.linker.link_workflow(wf)

            for nid, node in wf.nodes.items():
                if node.node_type in (NodeType.API, NodeType.TASK):
                    action_id = f"act:{nid}"
                    action = OntologyAction(
                        id=action_id,
                        name=node.name or nid[:8],
                        service=wf.metadata.backend or "unknown",
                        input_params=list(node.input_mapping.keys()),
                        output_params=list(node.output_mapping.keys()),
                        requires_approval=node.approval is not None,
                        error_handling=[f"retry_{node.retry.strategy.name}" if node.retry else "none"],
                    )
                    ontology.actions[action_id] = action

                    if nid in wf_link.service_map:
                        canonical = wf_link.service_map[nid]
                        for svc in ontology.services.values():
                            if svc.id == canonical:
                                svc.actions.append(action_id)

                if node.node_type == NodeType.DATABASE:
                    resource_id = f"res:{nid}"
                    resource = OntologyResource(
                        id=resource_id,
                        name=node.name or nid[:8],
                        resource_type="database",
                        properties={"query": node.database_query[:100] if node.database_query else ""},
                    )
                    ontology.resources[resource_id] = resource

        for tech, confidence in technologies.items():
            if tech in ontology.services:
                svc = ontology.services[tech]
                for aid, action in ontology.actions.items():
                    if action.service == tech:
                        svc.actions.append(aid)

        self._infer_dependencies(ontology)
        self._infer_roles(ontology, workflows)

        return ontology

    def build_from_workflow(self, workflow: Workflow) -> EnterpriseOntology:
        ontology = EnterpriseOntology()
        ontology.domain = workflow.metadata.domain or "general"
        wf_link = self.linker.link_workflow(workflow)

        svc_id = f"svc:{workflow.metadata.backend or 'ir'}"
        service = OntologyService(
            id=svc_id,
            name=workflow.metadata.backend or "ir",
            type="workflow",
        )
        ontology.services[svc_id] = service

        for nid, node in workflow.nodes.items():
            if node.node_type in (NodeType.API, NodeType.TASK, NodeType.SCRIPT, NodeType.DATABASE):
                action_id = f"act:{nid}"
                action = OntologyAction(
                    id=action_id,
                    name=node.name or nid[:8],
                    service=svc_id,
                    input_params=list(node.input_mapping.keys()),
                    output_params=list(node.output_mapping.keys()),
                    requires_approval=node.approval is not None,
                )
                ontology.actions[action_id] = action
                service.actions.append(action_id)

            if nid in wf_link.service_map:
                canonical = wf_link.service_map[nid]
                svc_name = canonical.split(":")[-1] if ":" in canonical else canonical
                if svc_name not in ontology.services:
                    osvc = OntologyService(id=canonical, name=svc_name, type="external")
                    ontology.services[canonical] = osvc

        self._infer_dependencies(ontology)
        self._infer_roles(ontology, [workflow])

        return ontology

    def _infer_dependencies(self, ontology: EnterpriseOntology):
        for aid, action in ontology.actions.items():
            for svc_id, service in ontology.services.items():
                if action.name and service.name and service.name.lower() in action.name.lower():
                    action.service = svc_id

        for svc_id, service in ontology.services.items():
            for other_id, other in ontology.services.items():
                if svc_id != other_id:
                    if other.name in json.dumps(service.actions):
                        service.dependencies.append(other_id)

    def _infer_roles(self, ontology: EnterpriseOntology, workflows: List[Workflow]):
        for wf in workflows:
            for nid, node in wf.nodes.items():
                name_lower = (node.name or "").lower()
                if any(role_word in name_lower for role_word in ["admin", "administrator"]):
                    role_id = "role:administrator"
                    ontology.roles[role_id] = "Administrator - full access to system resources"
                elif any(role_word in name_lower for role_word in ["operator", "operate"]):
                    role_id = "role:operator"
                    ontology.roles[role_id] = "Operator - execute and monitor workflows"
                elif any(role_word in name_lower for role_word in ["approve", "approval", "reviewer"]):
                    role_id = "role:approver"
                    ontology.roles[role_id] = "Approver - authorize workflow executions"
                elif any(role_word in name_lower for role_word in ["developer", "dev"]):
                    role_id = "role:developer"
                    ontology.roles[role_id] = "Developer - create and modify workflows"

        if not ontology.roles:
            ontology.roles["role:executor"] = "Executor - run automated workflows"
            ontology.roles["role:viewer"] = "Viewer - read-only access to workflow status"

    def export_ontology(self, ontology: EnterpriseOntology, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if path.endswith(".yaml") or path.endswith(".yml"):
            content = ontology.to_yaml()
        else:
            content = json.dumps(ontology.to_dict(), indent=2, default=str)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def load_ontology(self, path: str) -> Optional[EnterpriseOntology]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            if path.endswith((".yaml", ".yml")):
                import yaml
                data = yaml.safe_load(content)
            else:
                data = json.loads(content)
            ontology = EnterpriseOntology(domain=data.get("domain", ""))
            for k, v in data.get("services", {}).items():
                ontology.services[k] = OntologyService(**v)
            for k, v in data.get("resources", {}).items():
                ontology.resources[k] = OntologyResource(**v)
            for k, v in data.get("actions", {}).items():
                ontology.actions[k] = OntologyAction(**v)
            ontology.roles = data.get("roles", {})
            return ontology
        except Exception:
            return None
