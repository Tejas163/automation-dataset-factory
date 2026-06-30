import random
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional
from ..ir.models import (
    NodeType, EdgeType, Workflow, Node, Edge, Parameter,
    Condition, RetryConfig, TimeoutConfig, LoopConfig,
    CompensationConfig, ApprovalConfig, ParallelConfig,
    WorkflowMetadata, DatasetType, Difficulty,
    RetryStrategy, LoopType, CompensationStrategy,
)
from ..ontology.loader import OntologyLoader, OntologyEntry


class PlanStrategy(Enum):
    """Enumeration of workflow planning strategies.

    Defines the high-level structure of a generated plan: sequential,
    parallel, conditional, loop-based, or complex (mixed).
    """
    SEQUENTIAL = auto()
    PARALLEL = auto()
    CONDITIONAL = auto()
    LOOP = auto()
    COMPLEX = auto()


@dataclass
class PlanStep:
    """A single step in a workflow plan before conversion to IR.

    Contains the action, description, node type, and flags for
    error handling, retry, timeout, parallel fan-out, approval,
    compensation, conditions, and looping.
    """
    action: str
    description: str
    node_type: NodeType = NodeType.TASK
    parameters: Dict[str, Any] = field(default_factory=dict)
    error_scenario: bool = False
    retry_needed: bool = False
    timeout_needed: bool = False
    parallel_fanout: bool = False
    approval_needed: bool = False
    compensation_needed: bool = False
    condition_expression: Optional[str] = None
    loop_config: Optional[Dict[str, Any]] = None


class WorkflowPlanner:
    """Generates workflow plans from domain ontology actions.

    Supports multiple planning strategies including sequential,
    parallel, conditional, loop, and complex plans. Plans are
    convertible to the IR workflow representation.
    """
    def __init__(self, ontology_loader: OntologyLoader):
        """Initialize the planner with an ontology loader for action lookups."""
        self.ontology = ontology_loader
        self._condition_templates = [
            "{{ result.status }} == 'success'",
            "{{ result.exit_code }} == 0",
            "{{ result.error }} is none",
            "{{ parameters.dry_run }} == false",
            "{{ result.valid }} == true",
            "{{ context.retry_count }} < {{ config.max_attempts }}",
            "{{ result.healthy }} == true",
            "{{ result.changes_applied }} > 0",
            "{{ parameters.force }} == true",
            "{{ result.available }} == true",
        ]

    def plan_sequential(self, actions: List[str], domain: str) -> List[PlanStep]:
        """Create a linear sequence of plan steps from the given actions."""
        steps = []
        for action in actions:
            entry = self.ontology.get_domain(domain).get_entry(action) if self.ontology.get_domain(domain) else None
            steps.append(PlanStep(
                action=action,
                description=entry.description if entry else f"Execute {action}",
                node_type=NodeType.TASK,
            ))
        return steps

    def plan_with_error_handling(self, actions: List[str], domain: str) -> List[PlanStep]:
        """Create a plan with retry, timeout, and compensation for each action."""
        steps = []
        for i, action in enumerate(actions):
            entry = self.ontology.get_domain(domain).get_entry(action) if self.ontology.get_domain(domain) else None
            step = PlanStep(
                action=action,
                description=entry.description if entry else f"Execute {action}",
                node_type=NodeType.TASK,
                retry_needed=True,
                error_scenario=random.random() < 0.3,
                compensation_needed=(i < len(actions) - 1 and random.random() < 0.2),
                timeout_needed=random.random() < 0.15,
            )
            steps.append(step)
        return steps

    def plan_conditional(self, action_true: str, action_false: str, domain: str, condition_expr: Optional[str] = None) -> List[PlanStep]:
        """Create a conditional branch plan with a condition check and two branches."""
        condition = condition_expr or random.choice(self._condition_templates)
        true_entry = self.ontology.get_domain(domain).get_entry(action_true) if self.ontology.get_domain(domain) else None
        false_entry = self.ontology.get_domain(domain).get_entry(action_false) if self.ontology.get_domain(domain) else None
        return [
            PlanStep(action="condition_check", description="Evaluate condition", node_type=NodeType.CONDITION, condition_expression=condition),
            PlanStep(action=action_true, description=true_entry.description if true_entry else f"Execute {action_true}", node_type=NodeType.TASK),
            PlanStep(action=action_false, description=false_entry.description if false_entry else f"Execute {action_false}", node_type=NodeType.TASK),
        ]

    def plan_parallel(self, actions: List[str], domain: str) -> List[PlanStep]:
        """Create a parallel execution plan with a fan-out node followed by action nodes."""
        return [PlanStep(action="parallel_execution", description="Execute actions in parallel", node_type=NodeType.PARALLEL, parallel_fanout=True)] + [
            PlanStep(action=a, description=(self.ontology.get_domain(domain).get_entry(a).description if self.ontology.get_domain(domain) and self.ontology.get_domain(domain).get_entry(a) else f"Execute {a}"), node_type=NodeType.TASK)
            for a in actions
        ]

    def plan_with_approval(self, action: str, domain: str) -> List[PlanStep]:
        """Create a plan with a human approval gate before an action and compensation on rejection."""
        entry = self.ontology.get_domain(domain).get_entry(action) if self.ontology.get_domain(domain) else None
        return [
            PlanStep(action="human_approval", description="Request human approval", node_type=NodeType.HUMAN_APPROVAL, approval_needed=True),
            PlanStep(action=action, description=entry.description if entry else f"Execute {action}", node_type=NodeType.TASK),
            PlanStep(action="compensation", description="Rollback if rejected", node_type=NodeType.COMPENSATION, compensation_needed=True),
        ]

    def plan_loop(self, action: str, domain: str) -> List[PlanStep]:
        """Create a looping plan that iterates over a collection."""
        entry = self.ontology.get_domain(domain).get_entry(action) if self.ontology.get_domain(domain) else None
        entry = self.ontology.get_domain(domain).get_entry(action) if self.ontology.get_domain(domain) else None
        return [PlanStep(
            action=action,
            description=entry.description if entry else f"Execute {action} in loop",
            node_type=NodeType.LOOP,
            loop_config={"collection": "items", "variable": "item", "max_iterations": 100},
        )]

    def generate_plan(self, strategy: PlanStrategy, domain: str, count: int = 5) -> List[PlanStep]:
        """Generate a plan using the specified strategy for the given domain.

        Args:
            strategy: The planning strategy to use.
            domain: Target domain for action selection.
            count: Number of actions to include in the plan.

        Returns:
            List of PlanStep objects forming the generated plan.
        """
        domain_obj = self.ontology.get_domain(domain)
        actions = domain_obj.get_actions() if domain_obj else [f"action_{i}" for i in range(count)]
        if count < len(actions):
            actions = random.sample(actions, count)
        strategy_map = {
            PlanStrategy.SEQUENTIAL: self.plan_sequential,
            PlanStrategy.PARALLEL: lambda acts, dom: self.plan_parallel(acts, dom) if acts else [],
            PlanStrategy.CONDITIONAL: lambda acts, dom: self.plan_conditional(acts[0] if acts else "", acts[1] if len(acts) > 1 else "", dom) if len(acts) >= 2 else [],
            PlanStrategy.LOOP: lambda acts, dom: self.plan_loop(acts[0] if acts else "", dom) if acts else [],
            PlanStrategy.COMPLEX: lambda acts, dom: self._plan_complex(acts, dom),
        }
        planner = strategy_map.get(strategy, strategy_map[PlanStrategy.SEQUENTIAL])
        return planner(actions, domain)

    def _plan_complex(self, actions: List[str], domain: str) -> List[PlanStep]:
        if not actions:
            return []
        steps = [PlanStep(action="parallel_start", description="Start parallel execution", node_type=NodeType.PARALLEL, parallel_fanout=True)]
        steps.extend(self.plan_sequential(actions[:len(actions)//2], domain))
        steps.append(PlanStep(action="condition_check", description="Check parallel results", node_type=NodeType.CONDITION, condition_expression=random.choice(self._condition_templates)))
        steps.extend(self.plan_sequential(actions[len(actions)//2:], domain))
        steps.append(PlanStep(action="parallel_join", description="Join parallel execution", node_type=NodeType.MERGE))
        return steps

    def to_ir(self, steps: List[PlanStep], metadata: WorkflowMetadata, domain: str) -> Workflow:
        workflow = Workflow(metadata=metadata)
        prev_id = None
        for step in steps:
            node = Node(
                name=step.action,
                description=step.description,
                node_type=step.node_type,
            )
            if step.retry_needed:
                node.retry = RetryConfig(
                    strategy=random.choice(list(RetryStrategy)),
                    max_attempts=random.randint(2, 5),
                    initial_delay_ms=random.choice([500, 1000, 2000, 5000]),
                )
            if step.timeout_needed:
                node.timeout = TimeoutConfig(duration_ms=random.choice([10000, 30000, 60000, 120000]))
            if step.approval_needed:
                node.approval = ApprovalConfig(required_approvers=random.randint(1, 3))
            if step.compensation_needed:
                node.compensation = CompensationConfig(strategy=random.choice(list(CompensationStrategy)), description=f"Compensate {step.action}")
            if step.condition_expression:
                node.condition = Condition(expression=step.condition_expression, type="expression")
            if step.loop_config:
                node.loop = LoopConfig(
                    loop_type=LoopType.FOR_EACH,
                    collection=step.loop_config.get("collection", "items"),
                    variable=step.loop_config.get("variable", "item"),
                    max_iterations=step.loop_config.get("max_iterations", 100),
                )
                node.node_type = NodeType.LOOP
            nid = workflow.add_node(node)
            if prev_id:
                etype = EdgeType.PARALLEL_FANOUT if step.parallel_fanout else EdgeType.SEQUENCE
                workflow.add_edge(Edge(source_id=prev_id, target_id=nid, edge_type=etype))
            prev_id = nid
        if workflow.nodes:
            workflow.start_node_id = list(workflow.nodes.keys())[0]
            workflow.end_node_ids = [list(workflow.nodes.keys())[-1]]
        return workflow
