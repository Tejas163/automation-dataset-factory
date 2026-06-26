import copy
import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional
from ..ir.models import (
    Workflow, Node, Edge, Parameter, NodeType, EdgeType,
    RetryConfig, TimeoutConfig, LoopConfig, CompensationConfig,
    ApprovalConfig, ParallelConfig, Condition, LoopType, RetryStrategy, CompensationStrategy,
)


class MutationType(Enum):
    PARAMETER_MUTATION = auto(); CONTROL_FLOW_MUTATION = auto(); DOMAIN_MUTATION = auto()
    ENTITY_MUTATION = auto(); CONSTRAINT_MUTATION = auto(); GRAPH_MUTATION = auto()
    TEMPLATE_EXPANSION = auto(); SEMANTIC_MUTATION = auto(); PRIMITIVE_SUBSTITUTION = auto()
    WORKFLOW_RECOMBINATION = auto()


@dataclass
class MutationResult:
    original: Workflow
    mutated: Workflow
    mutation_type: MutationType
    description: str = ""
    changes: List[str] = field(default_factory=list)

    def accept(self) -> Workflow:
        return self.mutated

    def reject(self) -> Workflow:
        return self.original


class WorkflowMutator:
    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def mutate_parameter_values(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        for node in wf.nodes.values():
            for pname, param in node.parameters.items():
                if param.type == "string" and param.value is not None:
                    old = param.value
                    param.value = self.rng.choice(["test-" + str(old), str(old) + "-v2", str(old).upper()])
                    if param.value != old:
                        changes.append(f"Changed {node.name}.{pname}")
                elif param.type == "integer" and param.value is not None:
                    old = param.value
                    param.value = old + self.rng.randint(-5, 5)
                    if param.value != old:
                        changes.append(f"Changed {node.name}.{pname}: {old}->{param.value}")
                elif param.type == "boolean" and param.value is not None and self.rng.random() < 0.3:
                    param.value = not param.value
                    changes.append(f"Toggled {node.name}.{pname}")
        return MutationResult(workflow, wf, MutationType.PARAMETER_MUTATION, "Parameter mutation", changes)

    def add_retry_config(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        for node in wf.nodes.values():
            if node.retry is None and node.node_type in (NodeType.TASK, NodeType.API, NodeType.SCRIPT, NodeType.DATABASE):
                node.retry = RetryConfig(strategy=self.rng.choice(list(RetryStrategy)), max_attempts=self.rng.randint(2, 5), initial_delay_ms=self.rng.choice([500, 1000, 2000]))
                changes.append(f"Added retry to {node.name}")
        return MutationResult(workflow, wf, MutationType.CONSTRAINT_MUTATION, "Added retry config", changes)

    def add_timeout_config(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        for node in wf.nodes.values():
            if node.timeout is None and node.node_type in (NodeType.TASK, NodeType.API, NodeType.DATABASE, NodeType.SCRIPT):
                node.timeout = TimeoutConfig(duration_ms=self.rng.choice([5000, 10000, 30000, 60000]), action_on_timeout=self.rng.choice(["fail", "retry", "skip"]))
                changes.append(f"Added timeout to {node.name}")
        return MutationResult(workflow, wf, MutationType.CONSTRAINT_MUTATION, "Added timeout config", changes)

    def add_condition(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        ctemplates = ["{{ result.status }} == 'success'", "{{ result.exit_code }} == 0", "{{ result.valid }} == true"]
        targets = [n for n in wf.nodes.values() if n.node_type == NodeType.CONDITION and n.condition is None]
        if not targets:
            targets = [n for n in wf.nodes.values() if n.node_type in (NodeType.TASK, NodeType.API)]
        if targets:
            target = self.rng.choice(targets)
            target.node_type = NodeType.CONDITION
            target.condition = Condition(expression=self.rng.choice(ctemplates), type="expression")
            changes.append(f"Added condition to {target.name}")
        return MutationResult(workflow, wf, MutationType.CONTROL_FLOW_MUTATION, "Added condition", changes)

    def wrap_in_loop(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        targets = [n for n in wf.nodes.values() if n.node_type in (NodeType.TASK, NodeType.API, NodeType.SCRIPT)]
        if targets:
            target = self.rng.choice(targets)
            target.node_type = NodeType.LOOP
            target.loop = LoopConfig(loop_type=self.rng.choice(list(LoopType)), collection="items", variable="item", max_iterations=self.rng.randint(10, 100))
            changes.append(f"Wrapped {target.name} in loop")
        return MutationResult(workflow, wf, MutationType.CONTROL_FLOW_MUTATION, "Wrapped in loop", changes)

    def add_compensation(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        targets = [n for n in wf.nodes.values() if n.node_type in (NodeType.TASK, NodeType.API)]
        if targets:
            target = self.rng.choice(targets)
            target.compensation = CompensationConfig(strategy=self.rng.choice(list(CompensationStrategy)), description=f"Compensate {target.name}")
            comp = Node(name=f"compensate_{target.name}", description=f"Compensation for {target.name}", node_type=NodeType.COMPENSATION)
            cid = wf.add_node(comp)
            wf.add_edge(Edge(source_id=cid, target_id=target.id, edge_type=EdgeType.COMPENSATION))
            changes.append(f"Added compensation for {target.name}")
        return MutationResult(workflow, wf, MutationType.CONTROL_FLOW_MUTATION, "Added compensation", changes)

    def add_parallel_branches(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        targets = [n for n in wf.nodes.values() if n.node_type == NodeType.TASK]
        if len(targets) >= 2:
            pn = Node(name="parallel_execution", description="Execute in parallel", node_type=NodeType.PARALLEL)
            pid = wf.add_node(pn)
            for t in self.rng.sample(targets, min(self.rng.randint(2, 4), len(targets))):
                wf.add_edge(Edge(source_id=pid, target_id=t.id, edge_type=EdgeType.PARALLEL_FANOUT))
                changes.append(f"Parallel branch: {t.name}")
        return MutationResult(workflow, wf, MutationType.GRAPH_MUTATION, "Added parallel branches", changes)

    def add_human_approval(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        targets = [n for n in wf.nodes.values() if n.node_type in (NodeType.TASK, NodeType.API)]
        if targets:
            target = self.rng.choice(targets)
            an = Node(name=f"approve_{target.name}", description=f"Approval for {target.name}", node_type=NodeType.HUMAN_APPROVAL, approval=ApprovalConfig(required_approvers=1, justification_required=True))
            aid = wf.add_node(an)
            nodes_list = list(wf.nodes.values())
            ti = nodes_list.index(target)
            if ti > 0:
                wf.add_edge(Edge(source_id=nodes_list[ti-1].id, target_id=aid, edge_type=EdgeType.SEQUENCE))
            wf.add_edge(Edge(source_id=aid, target_id=target.id, edge_type=EdgeType.SEQUENCE))
            changes.append(f"Added human approval before {target.name}")
        return MutationResult(workflow, wf, MutationType.GRAPH_MUTATION, "Added human approval", changes)

    def split_node(self, workflow: Workflow) -> MutationResult:
        wf = copy.deepcopy(workflow)
        changes = []
        targets = [n for n in wf.nodes.values() if n.node_type == NodeType.TASK and len(n.parameters) > 0]
        if targets:
            target = self.rng.choice(targets)
            params = list(target.parameters.items())
            mid = max(1, len(params) // 2)
            n1 = Node(name=f"{target.name}_p1", description=f"Part 1 of {target.name}", node_type=target.node_type, parameters={k: Parameter(name=k, type=v.type) for k, v in params[:mid]})
            n2 = Node(name=f"{target.name}_p2", description=f"Part 2 of {target.name}", node_type=target.node_type, parameters={k: Parameter(name=k, type=v.type) for k, v in params[mid:]})
            n1id = wf.add_node(n1); n2id = wf.add_node(n2)
            wf.add_edge(Edge(source_id=n1id, target_id=n2id, edge_type=EdgeType.SEQUENCE))
            for edge in list(wf.edges):
                if edge.target_id == target.id:
                    edge.target_id = n1id
                if edge.source_id == target.id:
                    edge.source_id = n2id
            del wf.nodes[target.id]
            changes.append(f"Split {target.name}")
        return MutationResult(workflow, wf, MutationType.GRAPH_MUTATION, "Split node", changes)


class MutationEngine:
    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.rng = random.Random(seed)
        self.mutators: Dict[MutationType, Any] = {
            MutationType.PARAMETER_MUTATION: WorkflowMutator(seed).mutate_parameter_values,
            MutationType.CONTROL_FLOW_MUTATION: [
                WorkflowMutator(seed).add_retry_config,
                WorkflowMutator(seed).add_timeout_config,
                WorkflowMutator(seed).add_condition,
                WorkflowMutator(seed).wrap_in_loop,
                WorkflowMutator(seed).add_compensation,
            ],
            MutationType.GRAPH_MUTATION: [
                WorkflowMutator(seed).add_parallel_branches,
                WorkflowMutator(seed).add_human_approval,
                WorkflowMutator(seed).split_node,
            ],
        }

    def apply_mutation(self, workflow: Workflow, mutation_type: Optional[MutationType] = None) -> MutationResult:
        if mutation_type is None:
            mutation_type = self.rng.choice(list(self.mutators.keys()))
        ml = self.mutators.get(mutation_type, WorkflowMutator(self.seed).mutate_parameter_values)
        if isinstance(ml, list) and ml:
            ml = self.rng.choice(ml)
        return ml(workflow) if callable(ml) else WorkflowMutator(self.seed).mutate_parameter_values(workflow)

    def apply_multiple(self, workflow: Workflow, count: int = 3) -> Workflow:
        wf = copy.deepcopy(workflow)
        applied = []
        for _ in range(count):
            mt = self.rng.choice(list(MutationType))
            r = self.apply_mutation(wf, mt)
            wf = r.mutated
            applied.append(mt.name)
        if wf.metadata:
            wf.metadata.mutation_history = applied
        return wf

    def generate_variant(self, workflow: Workflow, mutation_type: MutationType) -> Workflow:
        r = self.apply_mutation(workflow, mutation_type)
        wf = r.mutated
        if wf.metadata:
            wf.metadata.mutation_history = [mutation_type.name]
        return wf
