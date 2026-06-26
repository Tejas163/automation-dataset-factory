import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from ..ir.models import Workflow, Node, NodeType, EdgeType


@dataclass
class WorkflowMetrics:
    workflow_id: str = ""
    node_count: int = 0
    edge_count: int = 0
    node_type_count: int = 0
    cyclomatic_complexity: int = 1
    workflow_depth: int = 0
    parallel_depth: int = 0
    branch_entropy: float = 0.0
    max_fan_out: int = 0
    has_retry: bool = False
    has_timeout: bool = False
    has_loop: bool = False
    has_parallel: bool = False
    has_approval: bool = False
    has_compensation: bool = False
    has_condition: bool = False
    has_human_task: bool = False
    token_estimate: int = 0
    complexity_score: float = 0.0
    node_type_distribution: Dict[str, int] = field(default_factory=dict)
    template_used: str = ""
    mutation_count: int = 0
    domain: str = ""
    difficulty: str = ""


class MetricsCollector:
    def collect(self, workflow: Workflow) -> WorkflowMetrics:
        m = WorkflowMetrics(workflow_id=workflow.id)
        m.node_count = len(workflow.nodes)
        m.edge_count = len(workflow.edges)
        m.domain = workflow.metadata.domain
        m.difficulty = workflow.metadata.difficulty.name if workflow.metadata.difficulty else ""
        m.template_used = workflow.metadata.template_id
        m.mutation_count = len(workflow.metadata.mutation_history)
        types = set()
        fan_out: Dict[str, int] = {}
        for node in workflow.nodes.values():
            types.add(node.node_type)
            k = node.node_type.name if node.node_type else "UNKNOWN"
            m.node_type_distribution[k] = m.node_type_distribution.get(k, 0) + 1
            if node.retry: m.has_retry = True
            if node.timeout: m.has_timeout = True
            if node.loop: m.has_loop = True
            if node.parallel: m.has_parallel = True
            if node.approval: m.has_approval = True
            if node.compensation: m.has_compensation = True
            if node.condition: m.has_condition = True
            if node.node_type == NodeType.HUMAN_APPROVAL: m.has_human_task = True
        m.node_type_count = len(types)
        fan_in: Dict[str, int] = {}
        for edge in workflow.edges:
            fan_out[edge.source_id] = fan_out.get(edge.source_id, 0) + 1
            fan_in[edge.target_id] = fan_in.get(edge.target_id, 0) + 1
            if edge.edge_type in (EdgeType.CONDITIONAL_TRUE, EdgeType.CONDITIONAL_FALSE):
                m.cyclomatic_complexity += 1
        m.max_fan_out = max(fan_out.values()) if fan_out else 0
        m.cyclomatic_complexity = max(1, m.cyclomatic_complexity + sum(1 for n in workflow.nodes.values() if n.loop))
        # Depth via BFS
        start = workflow.start_node_id or (list(workflow.nodes.keys())[0] if workflow.nodes else "")
        if start and start in workflow.nodes:
            depth_map: Dict[str, int] = {start: 0}
            q = [start]
            while q:
                nid = q.pop(0)
                for e in workflow.edges:
                    if e.source_id == nid and e.target_id not in depth_map:
                        depth_map[e.target_id] = depth_map[nid] + 1
                        q.append(e.target_id)
            m.workflow_depth = max(depth_map.values()) if depth_map else 0
        m.complexity_score = workflow.metadata.complexity_score
        m.token_estimate = workflow.metadata.token_count
        m.branch_entropy = self._compute_entropy(fan_out)
        return m

    def _compute_entropy(self, fan_out: Dict[str, int]) -> float:
        if not fan_out:
            return 0.0
        total = sum(fan_out.values())
        entropy = 0.0
        for count in fan_out.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        return round(entropy, 4)

    def aggregate(self, metrics_list: List[WorkflowMetrics]) -> Dict[str, Any]:
        if not metrics_list:
            return {}
        return {
            "total_workflows": len(metrics_list),
            "avg_node_count": sum(m.node_count for m in metrics_list) / len(metrics_list),
            "avg_edge_count": sum(m.edge_count for m in metrics_list) / len(metrics_list),
            "avg_complexity": sum(m.complexity_score for m in metrics_list) / len(metrics_list),
            "avg_depth": sum(m.workflow_depth for m in metrics_list) / len(metrics_list),
            "avg_cyclomatic": sum(m.cyclomatic_complexity for m in metrics_list) / len(metrics_list),
            "avg_branch_entropy": sum(m.branch_entropy for m in metrics_list) / len(metrics_list),
            "avg_tokens": sum(m.token_estimate for m in metrics_list) / len(metrics_list),
            "max_depth": max(m.workflow_depth for m in metrics_list),
            "max_complexity": max(m.complexity_score for m in metrics_list),
            "pct_with_retry": sum(1 for m in metrics_list if m.has_retry) / len(metrics_list) * 100,
            "pct_with_timeout": sum(1 for m in metrics_list if m.has_timeout) / len(metrics_list) * 100,
            "pct_with_loop": sum(1 for m in metrics_list if m.has_loop) / len(metrics_list) * 100,
            "pct_with_parallel": sum(1 for m in metrics_list if m.has_parallel) / len(metrics_list) * 100,
            "pct_with_approval": sum(1 for m in metrics_list if m.has_approval) / len(metrics_list) * 100,
            "pct_with_compensation": sum(1 for m in metrics_list if m.has_compensation) / len(metrics_list) * 100,
            "pct_with_condition": sum(1 for m in metrics_list if m.has_condition) / len(metrics_list) * 100,
            "pct_with_human_task": sum(1 for m in metrics_list if m.has_human_task) / len(metrics_list) * 100,
            "domain_coverage": len(set(m.domain for m in metrics_list)),
        }
