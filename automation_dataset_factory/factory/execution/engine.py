from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional
from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType


class ExecutionStatus(Enum):
    PENDING = auto(); RUNNING = auto(); COMPLETED = auto(); FAILED = auto()
    TIMEOUT = auto(); RETRYING = auto(); COMPENSATING = auto(); SKIPPED = auto()


@dataclass
class ExecutionResult:
    node_id: str
    node_name: str
    status: ExecutionStatus
    duration_ms: float = 0.0
    output: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    retry_attempts: int = 0


@dataclass
class ExecutionTrace:
    workflow_id: str
    results: List[ExecutionResult] = field(default_factory=list)
    total_duration_ms: float = 0.0
    status: ExecutionStatus = ExecutionStatus.PENDING
    error: Optional[str] = None


class ExecutionEngine:
    def __init__(self, simulate: bool = True):
        self.simulate = simulate
        self.traces: Dict[str, ExecutionTrace] = {}

    def execute(self, workflow: Workflow) -> ExecutionTrace:
        import time
        import random
        trace = ExecutionTrace(workflow_id=workflow.id, status=ExecutionStatus.RUNNING)
        start_time = time.time()
        order = workflow.topological_sort()
        for nid in order:
            node = workflow.nodes.get(nid)
            if not node:
                continue
            duration = random.uniform(0.1, 2.0) if self.simulate else 0.0
            if node.timeout:
                duration = min(duration, node.timeout.duration_ms / 1000)
            err = None
            status = ExecutionStatus.COMPLETED
            retries = 0
            if node.retry and self.simulate and random.random() < 0.1:
                for attempt in range(node.retry.max_attempts):
                    retries += 1
                    if random.random() < 0.7:
                        break
                    status = ExecutionStatus.RETRYING
                if status == ExecutionStatus.RETRYING:
                    status = ExecutionStatus.FAILED
                    err = f"Failed after {retries} retries"
                else:
                    status = ExecutionStatus.COMPLETED
            if node.node_type == NodeType.COMPENSATION:
                status = ExecutionStatus.COMPENSATING
                if self.simulate and random.random() < 0.8:
                    status = ExecutionStatus.COMPLETED
            result = ExecutionResult(
                node_id=nid, node_name=node.name, status=status,
                duration_ms=duration * 1000, error=err, retry_attempts=retries,
            )
            trace.results.append(result)
            if status == ExecutionStatus.FAILED:
                trace.status = ExecutionStatus.FAILED
                trace.error = err
                break
        trace.total_duration_ms = (time.time() - start_time) * 1000
        if trace.status == ExecutionStatus.RUNNING:
            trace.status = ExecutionStatus.COMPLETED
        self.traces[workflow.id] = trace
        return trace

    def get_trace(self, workflow_id: str) -> Optional[ExecutionTrace]:
        return self.traces.get(workflow_id)

    def generate_trace_dataset(self, workflow: Workflow) -> Dict[str, Any]:
        trace = self.execute(workflow)
        return {
            "workflow_id": workflow.id,
            "workflow_name": workflow.metadata.name,
            "trace": [{"node_id": r.node_id, "node_name": r.node_name, "status": r.status.name, "duration_ms": r.duration_ms, "error": r.error, "retries": r.retry_attempts} for r in trace.results],
            "total_duration_ms": trace.total_duration_ms,
            "status": trace.status.name,
            "error": trace.error,
        }
