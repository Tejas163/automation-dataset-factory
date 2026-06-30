import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata, Workflow, Node, NodeType, EdgeType, RetryConfig, LoopConfig, CompensationConfig, ApprovalConfig, ParallelConfig, Condition
from ..semantic.graph import SemanticGraph
from .reasoning import ReasoningEngine, apply_reasoning_to_record


PATTERN_DEFINITIONS = {
    "retry": {
        "description": "Retry failed operations with optional backoff",
        "detection": ["retry", "max_attempts", "backoff", "retry_delay", "retry_count"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_retry", "implement_retry", "optimize_retry"],
    },
    "circuit_breaker": {
        "description": "Stop calling failing services to prevent cascading failures",
        "detection": ["circuit_breaker", "circuit-breaker", "circuitbreaker", "half_open", "open_state", "failure_threshold"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_circuit_breaker", "implement_circuit_breaker"],
    },
    "saga": {
        "description": "Distributed transaction with compensating actions",
        "detection": ["saga", "compensation", "compensating", "rollback", "undo"],
        "difficulty": "EXPERT",
        "task_families": ["explain_saga", "implement_saga", "design_saga"],
    },
    "compensation": {
        "description": "Roll back completed steps on workflow failure",
        "detection": ["compensation", "compensate", "rollback", "undo", "revert"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_compensation", "implement_compensation"],
    },
    "approval": {
        "description": "Human approval gate before critical operations",
        "detection": ["approval", "approve", "human_review", "manual_approval", "authorization", "sign_off"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_approval", "implement_approval_gate"],
    },
    "polling": {
        "description": "Periodic check for completion or state change",
        "detection": ["poll", "polling", "poll_interval", "wait_for", "check_until", "retry_until"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_polling", "implement_polling"],
    },
    "webhook": {
        "description": "Asynchronous callback from external service",
        "detection": ["webhook", "callback", "hook", "event_handler", "notification_endpoint"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_webhook", "implement_webhook"],
    },
    "fan_out": {
        "description": "Execute multiple branches in parallel",
        "detection": ["fan_out", "fan-out", "broadcast", "parallel_branch", "scatter"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_fan_out", "implement_fan_out"],
    },
    "fan_in": {
        "description": "Aggregate results from parallel branches",
        "detection": ["fan_in", "fan-in", "join", "aggregate", "merge_results", "gather"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_fan_in", "implement_fan_in"],
    },
    "queue": {
        "description": "Buffer work items for asynchronous processing",
        "detection": ["queue", "message_queue", "work_queue", "task_queue", "buffer", "sqs", "rabbitmq", "kafka", "pubsub"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_queue", "implement_queue"],
    },
    "parallel": {
        "description": "Execute independent tasks concurrently",
        "detection": ["parallel", "concurrent", "async", "multithread", "multiprocess", "in_parallel"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_parallel", "implement_parallel"],
    },
    "sequential": {
        "description": "Execute tasks in strict order",
        "detection": ["sequential", "sequence", "ordered", "step_by_step", "chained"],
        "difficulty": "BEGINNER",
        "task_families": ["explain_sequential"],
    },
    "conditional": {
        "description": "Route execution based on conditions",
        "detection": ["if", "else", "switch", "condition", "branch", "gateway", "decision", "when"],
        "difficulty": "BEGINNER",
        "task_families": ["explain_conditional", "implement_conditional"],
    },
    "timeout": {
        "description": "Enforce maximum execution time for operations",
        "detection": ["timeout", "deadline", "ttl", "max_duration", "time_limit"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_timeout", "implement_timeout"],
    },
    "rollback": {
        "description": "Undo completed operations on failure",
        "detection": ["rollback", "revert", "undo", "restore", "cleanup_on_failure"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_rollback", "implement_rollback"],
    },
    "rate_limiting": {
        "description": "Control the rate of outgoing requests",
        "detection": ["rate_limit", "rate-limit", "throttle", "quota", "max_requests", "burst"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_rate_limiting", "implement_rate_limiting"],
    },
    "caching": {
        "description": "Store results to avoid redundant computation",
        "detection": ["cache", "caching", "memoize", "lru_cache", "ttl_cache", "redis_cache"],
        "difficulty": "INTERMEDIATE",
        "task_families": ["explain_caching", "implement_caching"],
    },
    "checkpoint": {
        "description": "Save progress to allow resume from failures",
        "detection": ["checkpoint", "save_state", "snapshot", "persist_progress", "state_save"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_checkpoint", "implement_checkpoint"],
    },
    "worker_pool": {
        "description": "Maintain a pool of workers for concurrent execution",
        "detection": ["worker_pool", "worker-pool", "thread_pool", "process_pool", "pool", "executor"],
        "difficulty": "ADVANCED",
        "task_families": ["explain_worker_pool", "implement_worker_pool"],
    },
}


@dataclass
class AutomationPattern:
    """Represents a detected automation pattern within a workflow.

    Attributes:
        name: Unique name for this pattern instance
        pattern_type: Type of the pattern (e.g. retry, approval, fan_out)
        confidence: Detection confidence score between 0 and 1
        nodes: List of node IDs involved in this pattern
        edges: List of edge IDs involved in this pattern
        description: Human-readable description of the pattern
        source_file: Source file where the pattern was detected
        code: Code snippet related to the pattern
    """
    name: str = ""
    pattern_type: str = ""
    confidence: float = 0.0
    nodes: List[str] = field(default_factory=list)
    edges: List[str] = field(default_factory=list)
    description: str = ""
    source_file: str = ""
    code: str = ""


@dataclass
class PatternGraph:
    """Holds the set of automation patterns detected in a workflow along with their types.

    Attributes:
        patterns: List of detected automation patterns
        workflow: The workflow the patterns were extracted from
        pattern_types: Set of unique pattern type names
    """
    patterns: List[AutomationPattern] = field(default_factory=list)
    workflow: Optional[Workflow] = None
    pattern_types: Set[str] = field(default_factory=set)


class PatternExtractor:
    """Extracts automation patterns from workflow definitions and source code.

    Detects patterns such as retry, circuit breaker, saga, approval, polling,
    webhook, fan-out/fan-in, queue, parallel, sequential, conditional, timeout,
    rollback, rate limiting, caching, checkpoint, and worker pool.
    Generates SFT records for pattern explanation and security review tasks.
    """

    def __init__(self):
        """Initialize the pattern extractor with a reasoning engine."""
        self.reasoning = ReasoningEngine()

    def extract_from_workflow(self, workflow: Workflow) -> Iterator[AutomationPattern]:
        """Extract automation patterns from a workflow's node configurations.

        Inspects each node for retry, approval, compensation, parallel, loop,
        timeout, and condition configurations.

        Args:
            workflow: The workflow to analyze

        Yields:
            AutomationPattern instances for each detected pattern
        """
        for nid, node in workflow.nodes.items():
            if node.retry:
                yield AutomationPattern(
                    name=f"retry_{node.name}",
                    pattern_type="retry",
                    confidence=0.95,
                    nodes=[nid],
                    description=f"Retry up to {node.retry.max_attempts} times with {node.retry.strategy.name} backoff",
                )
            if node.approval:
                yield AutomationPattern(
                    name=f"approval_{node.name}",
                    pattern_type="approval",
                    confidence=0.95,
                    nodes=[nid],
                    description=f"Requires {node.approval.required_approvers} approver(s), escalates after {node.approval.escalation_minutes}m",
                )
            if node.compensation:
                yield AutomationPattern(
                    name=f"compensation_{node.name}",
                    pattern_type="compensation",
                    confidence=0.95,
                    nodes=[nid],
                    description=f"Compensation strategy: {node.compensation.strategy.name}",
                )
            if node.parallel:
                yield AutomationPattern(
                    name=f"fan_out_{node.name}",
                    pattern_type="fan_out",
                    confidence=0.95,
                    nodes=[nid] + node.parallel.branches,
                    description=f"Parallel execution ({node.parallel.parallel_type.name}) with {node.parallel.max_concurrency} max concurrency",
                )
            if node.loop:
                yield AutomationPattern(
                    name=f"loop_{node.name}",
                    pattern_type="polling" if node.loop.break_condition else "sequential",
                    confidence=0.8,
                    nodes=[nid],
                    description=f"Loop over {node.loop.collection or 'items'} ({node.loop.loop_type.name})",
                )
            if node.timeout:
                yield AutomationPattern(
                    name=f"timeout_{node.name}",
                    pattern_type="timeout",
                    confidence=0.95,
                    nodes=[nid],
                    description=f"Timeout after {node.timeout.duration_ms}ms (action: {node.timeout.action_on_timeout})",
                )
            if node.condition:
                yield AutomationPattern(
                    name=f"conditional_{node.name}",
                    pattern_type="conditional",
                    confidence=0.9,
                    nodes=[nid],
                    description=f"Condition: {node.condition.expression}",
                )

    def extract_from_code(self, content: str, source_file: str = "") -> Iterator[AutomationPattern]:
        """Extract patterns from source code by matching pattern detection keywords.

        Args:
            content: Source code content to scan
            source_file: Source file path for reference

        Yields:
            AutomationPattern instances for each keyword match found
        """
        for pattern_name, pattern_def in PATTERN_DEFINITIONS.items():
            for keyword in pattern_def["detection"]:
                if re.search(keyword, content, re.IGNORECASE):
                    yield AutomationPattern(
                        name=f"{pattern_name}_detected",
                        pattern_type=pattern_name,
                        confidence=0.6,
                        description=pattern_def["description"],
                        source_file=source_file,
                        code=content[:500],
                    )
                    break

    def extract_from_repository(self, files: List[str], repo_path: str, workflow: Optional[Workflow] = None) -> Iterator[AutomationPattern]:
        """Extract patterns from repository files and an optional workflow.

        Deduplicates patterns by their type and name.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository
            workflow: Optional workflow to extract patterns from

        Yields:
            Unique AutomationPattern instances from all sources
        """
        seen: Set[str] = set()

        if workflow:
            for pattern in self.extract_from_workflow(workflow):
                key = f"{pattern.pattern_type}:{pattern.name}"
                if key not in seen:
                    seen.add(key)
                    yield pattern

        code_files = [f for f in files if f.endswith((".py", ".js", ".ts", ".go", ".java", ".sh", ".yaml", ".yml", ".tf"))]
        for fp in code_files[:100]:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            rel = os.path.relpath(fp, repo_path)
            for pattern in self.extract_from_code(content, rel):
                key = f"{pattern.pattern_type}:{pattern.name}"
                if key not in seen:
                    seen.add(key)
                    yield pattern

    def detect_pattern_graph(self, workflow: Workflow) -> PatternGraph:
        """Detect all patterns in a workflow and return them as a PatternGraph.

        Args:
            workflow: The workflow to analyze

        Returns:
            A PatternGraph containing all detected patterns and their types
        """
        result = PatternGraph(workflow=workflow)
        patterns = list(self.extract_from_workflow(workflow))
        result.patterns = patterns
        result.pattern_types = {p.pattern_type for p in patterns}
        return result

    def generate_sft_records(self, patterns: List[AutomationPattern], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from detected automation patterns.

        Produces records for pattern explanation and security review tasks.
        Deduplicates records by output content.

        Args:
            patterns: List of automation patterns to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each pattern and task type
        """
        seen_outputs: Set[str] = set()

        for pattern in patterns:
            trace = self.reasoning.generate_pattern_reasoning(pattern.pattern_type, None, pattern.nodes)

            yield self._make_record(
                task=f"explain_{pattern.pattern_type}",
                instruction=f"Explain the '{pattern.pattern_type}' automation pattern in this workflow.",
                input_text=json.dumps({"pattern_type": pattern.pattern_type, "name": pattern.name, "nodes": pattern.nodes, "confidence": pattern.confidence, "description": pattern.description}, indent=2),
                output_text=self._build_pattern_explanation(pattern),
                technology=technology,
                trace=trace,
                seen=seen_outputs,
            )

            yield self._make_record(
                task="pattern_security_review",
                instruction=f"Review the '{pattern.pattern_type}' pattern for security implications.",
                input_text=json.dumps({"pattern": pattern.pattern_type, "details": pattern.description}, indent=2),
                output_text=self._build_security_review(pattern),
                technology=technology,
                trace=trace,
                seen=seen_outputs,
            )

    def generate_workflow_pattern_records(self, workflow: Workflow, technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records for all patterns in a workflow.

        Also produces a pattern composition analysis record if multiple
        pattern types are detected.

        Args:
            workflow: The workflow to analyze
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for patterns and optional composition analysis
        """
        patterns = list(self.extract_from_workflow(workflow))
        yield from self.generate_sft_records(patterns, technology)

        pg = self.detect_pattern_graph(workflow)
        if len(pg.pattern_types) >= 2:
            trace = self.reasoning.generate_pattern_reasoning("pattern_composition", workflow, [p.name for p in pg.patterns])
            yield self._make_record(
                task="pattern_composition_analysis",
                instruction="Analyze how the multiple automation patterns in this workflow compose together.",
                input_text=json.dumps({"patterns": list(pg.pattern_types), "count": len(pg.patterns)}, indent=2),
                output_text=self._build_composition_analysis(pg),
                technology=technology,
                trace=trace,
            )

    def _make_record(self, task: str, instruction: str, input_text: str, output_text: str, technology: str, trace, seen: Optional[Set[str]] = None) -> Optional[SFTRecord]:
        output_key = output_text[:100]
        if seen is not None:
            if output_key in seen:
                return None
            seen.add(output_key)

        record = SFTRecord(
            id=str(uuid4()),
            task=task,
            difficulty="INTERMEDIATE",
            domain=technology or "general",
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata=SFTMetadata(
                backend=technology or "pattern",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_pattern",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "pattern")

    def _build_pattern_explanation(self, pattern: AutomationPattern) -> str:
        lines = [f"# {pattern.pattern_type.upper()} Pattern"]
        lines.append(f"Type: {pattern.pattern_type}")
        lines.append(f"Description: {pattern.description}")
        lines.append(f"Confidence: {pattern.confidence:.0%}")
        if pattern.nodes:
            lines.append(f"Nodes involved: {len(pattern.nodes)}")
        lines.append(f"\n## How it works")
        lines.append(self._describe_pattern(pattern.pattern_type))
        lines.append(f"\n## Best practices")
        for bp in self._best_practices(pattern.pattern_type):
            lines.append(f"- {bp}")
        return "\n".join(lines)

    def _build_security_review(self, pattern: AutomationPattern) -> str:
        lines = [f"# Security Review: {pattern.pattern_type.upper()} Pattern"]
        reviews = {
            "retry": "Ensure retry logic does not amplify DoS attacks. Use exponential backoff with jitter.",
            "approval": "Verify approver identity is authenticated. Audit all approval decisions.",
            "compensation": "Ensure compensating actions have proper authorization. Log all compensations.",
            "webhook": "Validate webhook payloads with signatures. Use HTTPS endpoints only.",
            "fan_out": "Ensure parallel branches do not share sensitive state insecurely.",
            "queue": "Encrypt queue messages at rest and in transit. Validate message integrity.",
            "circuit_breaker": "Ensure circuit state transitions are logged. Monitor for targeted attacks.",
            "polling": "Implement rate limiting for poll operations. Use caching to reduce load.",
            "conditional": "Validate all conditions to prevent injection attacks in expressions.",
            "timeout": "Ensure timeouts do not leave resources in inconsistent states.",
            "rollback": "Verify rollback operations are idempotent. Audit all rollback actions.",
            "rate_limiting": "Ensure rate limiting cannot be bypassed. Monitor for abuse patterns.",
            "caching": "Do not cache sensitive data. Implement cache invalidation properly.",
            "checkpoint": "Encrypt checkpoint data if it contains secrets. Secure checkpoint storage.",
            "worker_pool": "Isolate worker processes. Implement resource limits per worker.",
        }
        review = reviews.get(pattern.pattern_type, "Standard security practices apply.")
        lines.append(f"\n{review}")
        return "\n".join(lines)

    def _build_composition_analysis(self, pg: PatternGraph) -> str:
        lines = [f"# Pattern Composition Analysis"]
        lines.append(f"Total patterns: {len(pg.patterns)}")
        lines.append(f"Pattern types: {', '.join(sorted(pg.pattern_types))}")
        lines.append(f"\n## Interaction Analysis")
        for pt in sorted(pg.pattern_types):
            lines.append(f"- {pt}: {self._describe_pattern(pt)}")
        lines.append(f"\n## Recommendations")
        lines.append("1. Ensure pattern ordering respects dependencies")
        lines.append("2. Verify each pattern's error handling composes correctly")
        lines.append("3. Test pattern interactions under failure conditions")
        return "\n".join(lines)

    def _describe_pattern(self, pattern_type: str) -> str:
        if pattern_type in PATTERN_DEFINITIONS:
            return PATTERN_DEFINITIONS[pattern_type]["description"]
        return f"Standard {pattern_type} automation pattern"

    def _best_practices(self, pattern_type: str) -> List[str]:
        practices = {
            "retry": ["Use exponential backoff", "Add jitter to prevent thundering herd", "Set max retry limits", "Log retry attempts"],
            "circuit_breaker": ["Set appropriate failure thresholds", "Configure half-open recovery", "Log state transitions", "Monitor circuit health"],
            "saga": ["Design compensating actions carefully", "Ensure idempotency", "Handle partial failures", "Log saga state"],
            "compensation": ["Make compensation actions idempotent", "Track compensation status", "Set timeouts for compensations"],
            "approval": ["Define clear approval criteria", "Set escalation paths", "Audit all approvals", "Timeout stale approvals"],
            "polling": ["Set reasonable intervals", "Add jitter to prevent thundering herd", "Implement exponential backoff", "Timeout long polls"],
            "webhook": ["Validate payload signatures", "Implement retry delivery", "Idempotent processing", "Monitor delivery success"],
            "fan_out": ["Handle partial failures", "Set timeouts for branches", "Aggregate results safely", "Monitor resource usage"],
            "fan_in": ["Handle missing results", "Set join timeout", "Validate aggregated data"],
            "queue": ["Set queue depth limits", "Monitor processing lag", "Handle poison messages", "Dead letter queues"],
            "parallel": ["Limit concurrency", "Handle thread safety", "Monitor resource contention"],
            "sequential": ["Ensure proper ordering", "Handle step failures", "Log progress"],
            "conditional": ["Cover all conditions", "Add default paths", "Validate condition expressions"],
            "timeout": ["Set realistic timeouts", "Handle timeout gracefully", "Log timeout events"],
            "rollback": ["Ensure idempotent rollbacks", "Log rollback state", "Handle failed rollbacks"],
            "rate_limiting": ["Set appropriate limits", "Handle rate limit errors", "Implement backoff", "Monitor usage patterns"],
            "caching": ["Set TTL values", "Invalidate on writes", "Handle cache misses", "Monitor hit rates"],
            "checkpoint": ["Save state atomically", "Handle corrupt checkpoints", "Test resume flows"],
            "worker_pool": ["Size pools appropriately", "Handle worker failures", "Monitor pool health", "Graceful shutdown"],
        }
        return practices.get(pattern_type, ["Follow standard implementation guidelines"])
