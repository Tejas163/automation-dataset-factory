from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4


class NodeType(Enum):
    """Enumeration of node types in a workflow graph.

    Defines all possible node roles including task execution, control flow
    (condition, parallel, loop), human interaction, error handling, and
    integration actions.
    """
    TASK = auto(); CONDITION = auto(); PARALLEL = auto(); LOOP = auto()
    SUBFLOW = auto(); HUMAN_APPROVAL = auto(); COMPENSATION = auto(); TIMEOUT = auto()
    EVENT_WAIT = auto(); WEBHOOK = auto(); API = auto(); SCRIPT = auto(); LLM_CALL = auto()
    RPA = auto(); DATABASE = auto(); FILESYSTEM = auto(); NOTIFICATION = auto(); SIGNAL = auto()
    SWITCH = auto(); MERGE = auto(); START = auto(); END = auto(); CRON_TRIGGER = auto()
    MESSAGE_QUEUE = auto(); STATE_MACHINE = auto(); TRY = auto(); CATCH = auto(); THROW = auto()
    RETRY = auto(); TRANSFORM = auto(); VALIDATE = auto(); CUSTOM = auto()


class EdgeType(Enum):
    """Enumeration of edge types connecting workflow nodes.

    Defines the semantic relationship between nodes such as sequence,
    conditional branching, parallel execution, error handling, and
    control flow constructs.
    """
    SEQUENCE = auto(); CONDITIONAL_TRUE = auto(); CONDITIONAL_FALSE = auto()
    PARALLEL_FANOUT = auto(); PARALLEL_JOIN = auto(); DEFAULT = auto(); ERROR = auto()
    COMPENSATION = auto(); TIMEOUT = auto(); SIGNAL = auto(); EVENT = auto(); RETURN = auto()
    BREAK = auto(); CONTINUE = auto()


class LoopType(Enum):
    """Enumeration of loop iteration strategies.

    Defines how a workflow loop iterates over data or conditions,
    including for-each, while, until, repeat, range, and pagination.
    """
    FOR_EACH = auto(); WHILE = auto(); UNTIL = auto(); REPEAT = auto()
    FOR_RANGE = auto(); FOR_PAGINATION = auto()


class RetryStrategy(Enum):
    """Enumeration of retry backoff strategies.

    Determines how delay increases between retry attempts: linear,
    exponential backoff, fixed interval, or jitter-based.
    """
    LINEAR = auto(); EXPONENTIAL_BACKOFF = auto(); FIXED_INTERVAL = auto(); JITTER = auto()


class CompensationStrategy(Enum):
    """Enumeration of compensation strategies for failed operations.

    Defines actions to take when compensating a workflow step:
    rollback changes, ignore failure, notify an operator, or retry.
    """
    ROLLBACK = auto(); IGNORE = auto(); NOTIFY = auto(); RETRY = auto()


class ParallelType(Enum):
    """Enumeration of parallel execution strategies.

    Defines how parallel branches are managed: wait for all, wait for
    any, race (first completes), or dynamic fan-out.
    """
    FAN_OUT_WAIT_ALL = auto(); FAN_OUT_WAIT_ANY = auto(); RACE = auto(); DYNAMIC_FAN_OUT = auto()


class DatasetType(Enum):
    """Enumeration of dataset types for SFT record classification.

    Categorizes the kind of task the SFT record is meant to train for,
    such as planning, execution, repair, graph prediction, etc.
    """
    PLANNING = auto(); EXECUTION = auto(); REPAIR = auto(); DEBUGGING = auto()
    TRANSFORMATION = auto(); OPTIMIZATION = auto(); VALIDATION = auto(); CODE_GENERATION = auto()
    WORKFLOW_GENERATION = auto(); GRAPH_PREDICTION = auto(); IR_PREDICTION = auto()
    INTENT_CLASSIFICATION = auto(); TOOL_SELECTION = auto(); ERROR_RECOVERY = auto()
    TRACE_PREDICTION = auto(); FAILURE_ANALYSIS = auto(); ROOT_CAUSE_ANALYSIS = auto()
    STATE_PREDICTION = auto(); ACTION_PREDICTION = auto(); CONSTRAINT_SOLVING = auto()
    MULTI_AGENT_PLANNING = auto()


class Difficulty(Enum):
    """Enumeration of difficulty levels for workflows and tasks.

    Ranges from beginner to expert, used for curriculum generation
    and dataset stratification.
    """
    BEGINNER = auto(); INTERMEDIATE = auto(); ADVANCED = auto(); EXPERT = auto()


class Domain(Enum):
    """Enumeration of operational domains.

    Covers cloud providers, IT operations, finance, healthcare,
    manufacturing, and other enterprise domains used for ontology
    and workflow generation.
    """
    CLOUD = auto(); AWS = auto(); AZURE = auto(); GCP = auto(); DEVOPS = auto()
    KUBERNETES = auto(); DOCKER = auto(); FINOPS = auto(); INCIDENT_MANAGEMENT = auto()
    MONITORING = auto(); OBSERVABILITY = auto(); SECURITY = auto(); COMPLIANCE = auto()
    ITSM = auto(); SERVICENOW = auto(); SAP = auto(); DATABASE = auto(); BACKUP = auto()
    DISASTER_RECOVERY = auto(); CI_CD = auto(); NETWORKING = auto(); VMWARE = auto()
    STORAGE = auto(); IDENTITY = auto(); HEALTHCARE = auto(); FINANCE = auto()
    INSURANCE = auto(); MANUFACTURING = auto(); RETAIL = auto(); HR = auto(); LEGAL = auto()
    GOVERNMENT = auto(); RPA = auto(); INFRASTRUCTURE = auto()


@dataclass
class Position:
    """2D position coordinate for visual layout of a node."""

    x: float = 0.0
    y: float = 0.0


@dataclass
class Parameter:
    """A named parameter for a workflow node.

    Defines a typed parameter with metadata about its value,
    requirement, sensitivity, and default.
    """

    name: str = ""
    type: str = "string"
    value: Any = None
    required: bool = False
    description: str = ""
    default: Any = None
    nullable: bool = False
    sensitive: bool = False


@dataclass
class Condition:
    """A conditional expression evaluated at runtime to determine branching."""

    expression: str = ""
    type: str = "expression"
    label: str = ""
    description: str = ""


@dataclass
class RetryConfig:
    """Configuration for retry behavior when a node execution fails."""

    strategy: RetryStrategy = RetryStrategy.EXPONENTIAL_BACKOFF
    max_attempts: int = 3
    initial_delay_ms: int = 1000
    max_delay_ms: int = 60000
    backoff_multiplier: float = 2.0
    jitter: bool = True
    retryable_errors: List[str] = field(default_factory=list)
    on_retry: Optional[str] = None


@dataclass
class TimeoutConfig:
    """Configuration for node execution timeout behavior."""

    duration_ms: int = 30000
    action_on_timeout: str = "fail"
    timeout_message: str = ""


@dataclass
class LoopConfig:
    """Configuration for iterative looping over a collection or condition."""

    loop_type: LoopType = LoopType.FOR_EACH
    collection: str = ""
    variable: str = "item"
    condition: str = ""
    max_iterations: int = 100
    parallel: bool = False
    max_concurrency: int = 1
    break_condition: str = ""
    continue_condition: str = ""


@dataclass
class CompensationConfig:
    """Configuration for compensating a failed workflow step."""

    strategy: CompensationStrategy = CompensationStrategy.ROLLBACK
    compensation_action: str = ""
    timeout_ms: int = 30000
    description: str = ""


@dataclass
class ApprovalConfig:
    """Configuration for human approval gates in a workflow."""

    required_approvers: int = 1
    approver_expression: str = ""
    timeout_ms: int = 86400000
    escalation_minutes: int = 60
    escalation_target: str = ""
    notification_template: str = ""
    justification_required: bool = False
    auto_approve_condition: str = ""


@dataclass
class ParallelConfig:
    """Configuration for parallel execution of workflow branches."""

    parallel_type: ParallelType = ParallelType.FAN_OUT_WAIT_ALL
    branches: List[str] = field(default_factory=list)
    max_concurrency: int = 10
    wait_timeout_ms: int = 3600000
    fail_fast: bool = False
    aggregate_results: bool = True


@dataclass
class Node:
    """A single node in a workflow graph.

    Represents a step or action within the workflow, with optional
    configurations for retry, timeout, looping, compensation,
    parallel execution, conditions, and human approval.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    node_type: NodeType = NodeType.TASK
    description: str = ""
    parameters: Dict[str, Parameter] = field(default_factory=dict)
    condition: Optional[Condition] = None
    retry: Optional[RetryConfig] = None
    timeout: Optional[TimeoutConfig] = None
    loop: Optional[LoopConfig] = None
    compensation: Optional[CompensationConfig] = None
    approval: Optional[ApprovalConfig] = None
    parallel: Optional[ParallelConfig] = None
    position: Position = field(default_factory=Position)
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    input_mapping: Dict[str, str] = field(default_factory=dict)
    output_mapping: Dict[str, str] = field(default_factory=dict)
    catch_errors: List[str] = field(default_factory=list)
    subflow_id: Optional[str] = None
    script_content: str = ""
    llm_prompt: str = ""
    llm_model: str = ""
    api_url: str = ""
    api_method: str = "GET"
    database_query: str = ""
    filesystem_path: str = ""
    notification_channel: str = ""


@dataclass
class Edge:
    """A directed connection between two workflow nodes.

    Defines the relationship (sequence, conditional, parallel, etc.)
    between a source and target node.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    source_id: str = ""
    target_id: str = ""
    edge_type: EdgeType = EdgeType.SEQUENCE
    condition: Optional[Condition] = None
    label: str = ""
    weight: float = 1.0
    timeout_ms: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowMetadata:
    """Metadata describing a workflow's identity, origin, and characteristics."""
    name: str = ""
    description: str = ""
    version: str = "1.0.0"
    author: str = "automation-factory"
    domain: str = ""
    difficulty: Difficulty = Difficulty.INTERMEDIATE
    tags: List[str] = field(default_factory=list)
    dataset_type: DatasetType = DatasetType.WORKFLOW_GENERATION
    backend: str = ""
    created_at: str = ""
    seed: int = 0
    template_id: str = ""
    mutation_history: List[str] = field(default_factory=list)
    ontology_paths: List[str] = field(default_factory=list)
    complexity_score: float = 0.0
    token_count: int = 0


@dataclass
class Workflow:
    """A complete workflow graph consisting of nodes, edges, and metadata.

    Represents the intermediate representation (IR) of an automation
    workflow with support for nested subflows, topological ordering,
    serialization, and graph analysis.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    metadata: WorkflowMetadata = field(default_factory=WorkflowMetadata)
    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)
    start_node_id: str = ""
    end_node_ids: List[str] = field(default_factory=list)
    inputs: Dict[str, Parameter] = field(default_factory=dict)
    outputs: Dict[str, Parameter] = field(default_factory=dict)
    constants: Dict[str, Any] = field(default_factory=dict)
    subflows: Dict[str, 'Workflow'] = field(default_factory=dict)
    version: str = "1.0.0"

    def add_node(self, node: Node) -> str:
        """Add a node to the workflow and return its ID."""
        self.nodes[node.id] = node
        return node.id

    def add_edge(self, edge: Edge) -> str:
        """Add an edge to the workflow and return its ID."""
        self.edges.append(edge)
        return edge.id

    def get_node(self, node_id: str) -> Optional[Node]:
        """Retrieve a node by its ID, or None if not found."""
        return self.nodes.get(node_id)

    def get_edges_from(self, node_id: str) -> List[Edge]:
        """Get all edges originating from the given node."""
        return [e for e in self.edges if e.source_id == node_id]

    def get_edges_to(self, node_id: str) -> List[Edge]:
        """Get all edges terminating at the given node."""
        return [e for e in self.edges if e.target_id == node_id]

    def get_successors(self, node_id: str) -> List[str]:
        """Get node IDs of all direct successors of the given node."""
        return [e.target_id for e in self.edges if e.source_id == node_id]

    def get_predecessors(self, node_id: str) -> List[str]:
        """Get node IDs of all direct predecessors of the given node."""
        return [e.source_id for e in self.edges if e.target_id == node_id]

    def topological_sort(self) -> List[str]:
        """Return node IDs in topological order using Kahn's algorithm."""

        in_degree: Dict[str, int] = {nid: 0 for nid in self.nodes}
        for edge in self.edges:
            if edge.target_id in in_degree:
                in_degree[edge.target_id] += 1
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result = []
        while queue:
            nid = queue.pop(0)
            result.append(nid)
            for succ in self.get_successors(nid):
                if succ in in_degree:
                    in_degree[succ] -= 1
                    if in_degree[succ] == 0:
                        queue.append(succ)
        remaining = set(self.nodes.keys()) - set(result)
        result.extend(remaining)
        return result

    def _serialize(self, obj):
        if hasattr(obj, '__dataclass_fields__'):
            return {f: self._serialize(getattr(obj, f)) for f in obj.__dataclass_fields__}
        if isinstance(obj, Enum):
            return obj.name
        if isinstance(obj, dict):
            return {k: self._serialize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._serialize(v) for v in obj]
        return obj

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the workflow and all its contents to a dictionary."""
        return self._serialize(self)

    def count_nodes(self) -> Dict[str, int]:
        """Count nodes grouped by their NodeType name."""
        counts: Dict[str, int] = {}
        for node in self.nodes.values():
            k = node.node_type.name if node.node_type else "UNKNOWN"
            counts[k] = counts.get(k, 0) + 1
        return counts

    def get_nested_workflows(self) -> List['Workflow']:
        """Recursively collect this workflow and all subflows."""
        result = [self]
        for subflow in self.subflows.values():
            result.extend(subflow.get_nested_workflows())
        return result


# -- V13: Production SFT Dataset Schema --

@dataclass
class SFTMetadata:
    """Metadata for an SFT (Supervised Fine-Tuning) training record."""
    backend: str = ""
    workflow_id: str = ""
    complexity: float = 0.0
    strategy: str = ""
    template: str = ""
    mutation_history: List[str] = field(default_factory=list)
    curriculum_level: str = ""
    execution_validated: bool = False
    generation_seed: int = 0
    quality_score: float = 1.0
    task_family: str = ""
    domains: List[str] = field(default_factory=list)


@dataclass
class SFTRecord:
    """A single supervised fine-tuning record for LLM training.

    Contains the task description, difficulty, domain, instruction,
    input/output pair, and associated metadata.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    task: str = ""
    difficulty: str = "INTERMEDIATE"
    domain: str = ""
    instruction: str = ""
    input: str = ""
    output: str = ""
    metadata: SFTMetadata = field(default_factory=SFTMetadata)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the SFT record to a dictionary for export."""
        return {
            "id": self.id,
            "task": self.task,
            "difficulty": self.difficulty,
            "domain": self.domain,
            "instruction": self.instruction,
            "input": self.input,
            "output": self.output,
            "metadata": {
                "backend": self.metadata.backend,
                "workflow_id": self.metadata.workflow_id,
                "complexity": self.metadata.complexity,
                "strategy": self.metadata.strategy,
                "template": self.metadata.template,
                "mutation_history": self.metadata.mutation_history,
                "curriculum_level": self.metadata.curriculum_level,
                "execution_validated": self.metadata.execution_validated,
                "generation_seed": self.metadata.generation_seed,
                "quality_score": self.metadata.quality_score,
                "task_family": self.metadata.task_family,
                "domains": self.metadata.domains,
            },
        }
