import hashlib
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set
from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType


class SemanticRole(Enum):
    PROVISION = auto(); DEPROVISION = auto(); CONFIGURE = auto(); VALIDATE = auto()
    MONITOR = auto(); NOTIFY = auto(); DECIDE = auto(); TRANSFORM = auto(); STORE = auto()
    RETRIEVE = auto(); EXECUTE = auto(); APPROVE = auto(); COMPENSATE = auto(); RETRY = auto()
    SCRIPT = auto(); API_CALL = auto(); DATABASE_OP = auto(); FILE_OP = auto()
    PARALLEL_SPLIT = auto(); PARALLEL_JOIN = auto(); LOOP = auto(); CONDITION = auto()
    HUMAN_TASK = auto(); WEBHOOK = auto(); SIGNAL = auto(); TIMEOUT_HANDLER = auto()
    ERROR_HANDLER = auto(); CUSTOM = auto()


@dataclass
class SemanticNode:
    id: str
    role: SemanticRole
    domain_tags: List[str] = field(default_factory=list)
    complexity: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    original_node_id: str = ""


@dataclass
class SemanticEdge:
    source_id: str
    target_id: str
    relation: str = "depends_on"
    weight: float = 1.0


@dataclass
class GraphPattern:
    name: str
    node_sequence: List[SemanticRole]
    description: str = ""


class SemanticGraph:
    def __init__(self):
        self.nodes: Dict[str, SemanticNode] = {}
        self.edges: List[SemanticEdge] = []

    def add_node(self, node: SemanticNode):
        self.nodes[node.id] = node

    def add_edge(self, edge: SemanticEdge):
        self.edges.append(edge)

    def from_workflow(self, workflow: Workflow) -> 'SemanticGraph':
        graph = SemanticGraph()
        role_map = {
            NodeType.TASK: SemanticRole.EXECUTE, NodeType.CONDITION: SemanticRole.DECIDE,
            NodeType.PARALLEL: SemanticRole.PARALLEL_SPLIT, NodeType.LOOP: SemanticRole.LOOP,
            NodeType.SUBFLOW: SemanticRole.EXECUTE, NodeType.HUMAN_APPROVAL: SemanticRole.APPROVE,
            NodeType.COMPENSATION: SemanticRole.COMPENSATE, NodeType.TIMEOUT: SemanticRole.TIMEOUT_HANDLER,
            NodeType.EVENT_WAIT: SemanticRole.SIGNAL, NodeType.WEBHOOK: SemanticRole.WEBHOOK,
            NodeType.API: SemanticRole.API_CALL, NodeType.SCRIPT: SemanticRole.SCRIPT,
            NodeType.LLM_CALL: SemanticRole.EXECUTE, NodeType.RPA: SemanticRole.EXECUTE,
            NodeType.DATABASE: SemanticRole.DATABASE_OP, NodeType.FILESYSTEM: SemanticRole.FILE_OP,
            NodeType.NOTIFICATION: SemanticRole.NOTIFY, NodeType.SIGNAL: SemanticRole.SIGNAL,
            NodeType.MERGE: SemanticRole.PARALLEL_JOIN, NodeType.START: SemanticRole.CUSTOM,
            NodeType.END: SemanticRole.CUSTOM, NodeType.RETRY: SemanticRole.RETRY,
            NodeType.TRANSFORM: SemanticRole.TRANSFORM, NodeType.VALIDATE: SemanticRole.VALIDATE,
        }
        for node in workflow.nodes.values():
            role = role_map.get(node.node_type, SemanticRole.CUSTOM)
            graph.add_node(SemanticNode(id=node.id, role=role, domain_tags=node.tags, complexity=len(node.parameters), original_node_id=node.id, metadata={"name": node.name, "node_type": node.node_type.name}))
        for edge in workflow.edges:
            if edge.source_id in graph.nodes and edge.target_id in graph.nodes:
                rel_map = {EdgeType.SEQUENCE: "depends_on", EdgeType.CONDITIONAL_TRUE: "depends_on", EdgeType.CONDITIONAL_FALSE: "depends_on", EdgeType.PARALLEL_FANOUT: "parallel_to", EdgeType.PARALLEL_JOIN: "depends_on", EdgeType.ERROR: "handles_error", EdgeType.COMPENSATION: "compensates"}
                graph.add_edge(SemanticEdge(source_id=edge.source_id, target_id=edge.target_id, relation=rel_map.get(edge.edge_type, "depends_on")))
        return graph

    def to_workflow(self, base_workflow: Optional[Workflow] = None) -> Workflow:
        workflow = base_workflow or Workflow()
        for sem_node in self.nodes.values():
            if sem_node.original_node_id and sem_node.original_node_id in workflow.nodes:
                continue
            node = Node(id=sem_node.id, name=sem_node.metadata.get("name", sem_node.role.name), tags=sem_node.domain_tags)
            workflow.add_node(node)
        for sem_edge in self.edges:
            if sem_edge.source_id in workflow.nodes and sem_edge.target_id in workflow.nodes:
                etype = EdgeType.COMPENSATION if sem_edge.relation == "compensates" else EdgeType.ERROR if sem_edge.relation == "handles_error" else EdgeType.PARALLEL_FANOUT if sem_edge.relation == "parallel_to" else EdgeType.SEQUENCE
                workflow.add_edge(Edge(source_id=sem_edge.source_id, target_id=sem_edge.target_id, edge_type=etype))
        return workflow

    def detect_patterns(self) -> List[GraphPattern]:
        patterns = []
        roles = [n.role for n in self.nodes.values()]
        known_patterns = [
            (["PROVISION", "CONFIGURE", "VALIDATE", "NOTIFY"], "Provisioning pipeline"),
            (["DECIDE", "EXECUTE", "DECIDE"], "Conditional execution"),
            (["PARALLEL_SPLIT", "EXECUTE", "PARALLEL_JOIN"], "Parallel fan-out"),
            (["EXECUTE", "RETRY", "EXECUTE"], "Retry pattern"),
            (["APPROVE", "EXECUTE", "COMPENSATE"], "Approval with compensation"),
            (["EXECUTE", "VALIDATE", "EXECUTE"], "Validate-then-act"),
            (["MONITOR", "DECIDE", "EXECUTE", "NOTIFY"], "Monitor-decide-act"),
            (["EXECUTE", "ERROR_HANDLER", "RETRY"], "Error handling with retry"),
            (["API_CALL", "TRANSFORM", "STORE"], "API ingest pipeline"),
            (["LOOP", "EXECUTE", "VALIDATE"], "Loop with validation"),
        ]
        for pattern_roles, desc in known_patterns:
            for i in range(len(roles) - len(pattern_roles) + 1):
                if all(roles[i + j].name == pr for j, pr in enumerate(pattern_roles)):
                    patterns.append(GraphPattern(name=f"pat_{len(patterns)+1}", node_sequence=[SemanticRole[pr] for pr in pattern_roles], description=desc))
                    break
        return patterns

    def compute_complexity(self) -> float:
        if not self.nodes:
            return 0.0
        nc = sum(n.complexity for n in self.nodes.values())
        ec = len(self.edges)
        bf = sum(1 for e in self.edges if e.relation == "parallel_to") + 1
        depth = self._compute_depth()
        return round((nc * 0.3) + (ec * 0.2) + (bf * 0.25) + (depth * 0.25), 2)

    def _compute_depth(self) -> float:
        if not self.nodes:
            return 0.0
        in_deg = {nid: 0 for nid in self.nodes}
        for e in self.edges:
            if e.target_id in in_deg:
                in_deg[e.target_id] += 1
        roots = [nid for nid, d in in_deg.items() if d == 0] or [list(self.nodes.keys())[0]]
        max_depth = 0
        for root in roots:
            q, d = [(root, 0)], set()
            while q:
                nid, depth = q.pop(0)
                if nid in d:
                    continue
                d.add(nid)
                max_depth = max(max_depth, depth)
                for e in self.edges:
                    if e.source_id == nid and e.target_id not in d:
                        q.append((e.target_id, depth + 1))
        return float(max_depth)

    def signature(self) -> str:
        parts = []
        for nid in sorted(self.nodes.keys()):
            parts.append(self.nodes[nid].role.name)
        return hashlib.sha256("->".join(parts).encode()).hexdigest()[:16]

    def merge(self, other: 'SemanticGraph') -> 'SemanticGraph':
        m = SemanticGraph()
        m.nodes.update(self.nodes); m.nodes.update(other.nodes)
        m.edges = self.edges + other.edges
        return m

    def find_subgraph(self, node_ids: Set[str]) -> 'SemanticGraph':
        sub = SemanticGraph()
        for nid in node_ids:
            if nid in self.nodes:
                sub.nodes[nid] = self.nodes[nid]
        sub.edges = [e for e in self.edges if e.source_id in node_ids and e.target_id in node_ids]
        return sub

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": {nid: {"role": n.role.name, "complexity": n.complexity} for nid, n in self.nodes.items()},
            "edges": [{"source": e.source_id, "target": e.target_id, "relation": e.relation} for e in self.edges],
            "complexity": self.compute_complexity(), "signature": self.signature(),
            "patterns": [{"name": p.name, "description": p.description} for p in self.detect_patterns()],
        }
