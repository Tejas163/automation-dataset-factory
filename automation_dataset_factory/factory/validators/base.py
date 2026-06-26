from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType


class ValidationLevel(Enum):
    ERROR = auto(); WARNING = auto(); INFO = auto()


@dataclass
class ValidationResult:
    level: ValidationLevel
    message: str
    node_id: Optional[str] = None
    edge_id: Optional[str] = None
    code: str = ""
    repair_suggestion: str = ""


class SchemaValidator:
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        results = []
        if not workflow.nodes:
            results.append(ValidationResult(ValidationLevel.ERROR, "No nodes", code="NO_NODES"))
        for nid, node in workflow.nodes.items():
            if not isinstance(nid, str) or not nid:
                results.append(ValidationResult(ValidationLevel.ERROR, f"Invalid node id", node_id=nid, code="INVALID_NODE_ID"))
            if not node.name:
                results.append(ValidationResult(ValidationLevel.WARNING, f"Node {nid} has no name", node_id=nid, code="NO_NAME"))
            if node.node_type is None:
                results.append(ValidationResult(ValidationLevel.ERROR, f"Node {nid} has no type", node_id=nid, code="NO_TYPE"))
        seen_edges = set()
        for edge in workflow.edges:
            if edge.id in seen_edges:
                results.append(ValidationResult(ValidationLevel.WARNING, f"Duplicate edge id {edge.id}", edge_id=edge.id, code="DUP_EDGE"))
            seen_edges.add(edge.id)
            if edge.source_id not in workflow.nodes:
                results.append(ValidationResult(ValidationLevel.ERROR, f"Edge {edge.id} bad source", edge_id=edge.id, code="BAD_SOURCE"))
            if edge.target_id not in workflow.nodes:
                results.append(ValidationResult(ValidationLevel.ERROR, f"Edge {edge.id} bad target", edge_id=edge.id, code="BAD_TARGET"))
        return results


class GraphValidator:
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        results = []
        if not workflow.nodes:
            return results
        start = workflow.start_node_id or next(iter(workflow.nodes))
        visited: Set[str] = set()
        q = [start]
        while q:
            nid = q.pop(0)
            if nid in visited:
                continue
            visited.add(nid)
            for e in workflow.edges:
                if e.source_id == nid and e.target_id not in visited:
                    q.append(e.target_id)
        unreachable = set(workflow.nodes.keys()) - visited
        for nid in unreachable:
            results.append(ValidationResult(ValidationLevel.WARNING, f"Node {nid} unreachable", node_id=nid, code="UNREACHABLE"))
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {nid: WHITE for nid in workflow.nodes}
        adj: Dict[str, List[str]] = {nid: [] for nid in workflow.nodes}
        for e in workflow.edges:
            if e.source_id in adj and e.target_id in adj:
                adj[e.source_id].append(e.target_id)

        def dfs(nid: str) -> bool:
            color[nid] = GRAY
            for nb in adj.get(nid, []):
                if color.get(nb) == GRAY:
                    return True
                if color.get(nb) == WHITE and dfs(nb):
                    return True
            color[nid] = BLACK
            return False
        has_cycle = any(color.get(nid) == WHITE and dfs(nid) for nid in workflow.nodes)
        if has_cycle:
            results.append(ValidationResult(ValidationLevel.WARNING, "Cycle detected", code="CYCLE"))
        return results


class IRValidator:
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        results = []
        valid_types = {"string", "integer", "float", "boolean", "array", "object", "secret", "credential"}
        for node in workflow.nodes.values():
            for pname, param in node.parameters.items():
                if param.type and param.type not in valid_types:
                    results.append(ValidationResult(ValidationLevel.WARNING, f"{node.name}: invalid param type {param.type}", node_id=node.id, code="BAD_PARAM_TYPE"))
            if node.retry and node.retry.max_attempts < 1:
                results.append(ValidationResult(ValidationLevel.ERROR, f"{node.name}: retry attempts < 1", node_id=node.id, code="BAD_RETRY"))
            if node.timeout and node.timeout.duration_ms < 0:
                results.append(ValidationResult(ValidationLevel.ERROR, f"{node.name}: negative timeout", node_id=node.id, code="BAD_TIMEOUT"))
            if node.loop and node.loop.max_iterations < 1:
                results.append(ValidationResult(ValidationLevel.ERROR, f"{node.name}: loop iterations < 1", node_id=node.id, code="BAD_LOOP"))
            if node.approval and node.approval.required_approvers < 1:
                results.append(ValidationResult(ValidationLevel.ERROR, f"{node.name}: approvers < 1", node_id=node.id, code="BAD_APPROVAL"))
        return results


class BackendValidator:
    def __init__(self):
        self.backend_validators: Dict[str, Callable[[Workflow], List[ValidationResult]]] = {}

    def register(self, backend: str, validator_fn: Callable[[Workflow], List[ValidationResult]]):
        self.backend_validators[backend] = validator_fn

    def validate(self, workflow: Workflow, backend: str = "") -> List[ValidationResult]:
        backend = backend or workflow.metadata.backend
        fn = self.backend_validators.get(backend)
        if fn:
            return fn(workflow)
        return []


class WorkflowValidator:
    def __init__(self):
        self.validators: List[Callable[[Workflow], List[ValidationResult]]] = []
        self._register_defaults()

    def _register_defaults(self):
        sv = SchemaValidator(); gv = GraphValidator(); iv = IRValidator()
        self.validators = [sv.validate, gv.validate, iv.validate]

    def register(self, fn: Callable[[Workflow], List[ValidationResult]]):
        self.validators.append(fn)

    def validate(self, workflow: Workflow) -> Tuple[bool, List[ValidationResult]]:
        all_results = []
        for validator in self.validators:
            try:
                all_results.extend(validator(workflow))
            except Exception as e:
                all_results.append(ValidationResult(ValidationLevel.ERROR, f"Validator error: {e}", code="VALIDATOR_ERROR"))
        errors = [r for r in all_results if r.level == ValidationLevel.ERROR]
        return len(errors) == 0, all_results
