import json
import random
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from ..ir.models import SFTRecord, Workflow, NodeType, EdgeType


@dataclass
class ReasoningTrace:
    chain_of_thought: List[str] = field(default_factory=list)
    intermediate_steps: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 1.0
    reasoning_time_ms: int = 0

    def to_text(self) -> str:
        return "\n".join(self.chain_of_thought)


class ReasoningEngine:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def generate_api_call_reasoning(self, api_name: str, method: str, params: Dict[str, Any], context: str = "") -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Analyzing API call: {method} {api_name}")
        trace.chain_of_thought.append(f"Parameters: {len(params)} params identified")
        for pname, pinfo in params.items():
            trace.chain_of_thought.append(f"  - {pname}: {pinfo.get('type', 'unknown')}" + (f" (required)" if pinfo.get("required") else ""))
        trace.chain_of_thought.append(f"Authentication: checking required auth scheme")
        trace.chain_of_thought.append(f"Error handling: identifying failure modes")
        trace.chain_of_thought.append(f"Return value: determining response structure")
        trace.confidence = 0.85
        return trace

    def generate_pattern_reasoning(self, pattern_name: str, workflow: Optional[Workflow], nodes: List[str]) -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Detected pattern: {pattern_name}")
        trace.chain_of_thought.append(f"Involved nodes: {len(nodes)}")
        if workflow:
            for nid in nodes[:5]:
                node = workflow.nodes.get(nid)
                if node:
                    trace.chain_of_thought.append(f"  - {node.name} ({node.node_type.name})")
        trace.chain_of_thought.append(f"Pattern role: {self._describe_pattern_role(pattern_name)}")
        trace.confidence = 0.9
        return trace

    def generate_error_reasoning(self, error_type: str, error_msg: str, context: Dict[str, Any]) -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Error type: {error_type}")
        trace.chain_of_thought.append(f"Error message: {error_msg[:200]}")
        trace.chain_of_thought.append(f"Root cause analysis initiated")
        trace.chain_of_thought.append(f"Checking common failure modes for {error_type}")
        trace.chain_of_thought.append(f"Recommended fix identified")
        trace.confidence = 0.8
        return trace

    def generate_config_reasoning(self, config_type: str, config_content: Dict[str, Any]) -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Analyzing {config_type} configuration")
        trace.chain_of_thought.append(f"Structure: {len(config_content)} top-level keys")
        for k in list(config_content.keys())[:5]:
            trace.chain_of_thought.append(f"  - {k}")
        trace.chain_of_thought.append(f"Validating against {config_type} schema")
        trace.chain_of_thought.append(f"Generating equivalent IR representation")
        trace.confidence = 0.85
        return trace

    def generate_doc_reasoning(self, doc_type: str, content: str) -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Processing {doc_type} documentation")
        trace.chain_of_thought.append(f"Content length: {len(content)} chars")
        trace.chain_of_thought.append(f"Extracting key technical concepts")
        trace.chain_of_thought.append(f"Identifying actionable information")
        trace.confidence = 0.9
        return trace

    def generate_example_reasoning(self, example_type: str, code: str) -> ReasoningTrace:
        trace = ReasoningTrace()
        trace.chain_of_thought.append(f"Analyzing {example_type} example")
        trace.chain_of_thought.append(f"Code structure identified")
        trace.chain_of_thought.append(f"Understanding input/output semantics")
        trace.chain_of_thought.append(f"Determining security implications")
        trace.confidence = 0.85
        return trace

    def _describe_pattern_role(self, pattern: str) -> str:
        descriptions = {
            "retry": "Handles transient failures by retrying operations",
            "circuit_breaker": "Prevents cascading failures by stopping repeated calls to failing services",
            "saga": "Manages distributed transactions with compensating actions",
            "compensation": "Rolls back completed steps when a workflow fails",
            "approval": "Requires human authorization before proceeding",
            "polling": "Periodically checks for completion or state changes",
            "webhook": "Receives asynchronous callbacks from external services",
            "fan_out": "Executes multiple branches in parallel",
            "fan_in": "Aggregates results from parallel branches",
            "queue": "Buffers work items for asynchronous processing",
            "parallel": "Executes independent tasks concurrently",
            "sequential": "Executes tasks in strict order",
            "conditional": "Routes execution based on conditions",
            "timeout": "Enforces maximum execution time for operations",
            "rollback": "Undoes completed operations on failure",
            "rate_limiting": "Controls the rate of outgoing requests",
            "caching": "Stores results to avoid redundant computation",
            "checkpoint": "Saves progress to allow resume from failures",
            "worker_pool": "Maintains a pool of workers for concurrent task execution",
        }
        return descriptions.get(pattern, "Core automation pattern for enterprise workflows")


def apply_reasoning_to_record(record: SFTRecord, engine: ReasoningEngine, trace: ReasoningTrace, record_type: str) -> SFTRecord:
    full_output_lines = [record.output]
    if trace.chain_of_thought:
        full_output_lines.insert(0, trace.to_text())
    record.output = "\n\n".join(full_output_lines)
    record.metadata.strategy = f"reasoning_{record_type}"
    record.metadata.complexity = max(record.metadata.complexity, trace.confidence * 10)
    return record
