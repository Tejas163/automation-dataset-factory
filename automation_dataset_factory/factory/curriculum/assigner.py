import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional
from ..ir.models import Workflow, SFTRecord, Difficulty


class CurriculumLevel(Enum):
    BEGINNER = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED = "ADVANCED"
    EXPERT = "EXPERT"


@dataclass
class CurriculumConfig:
    depth_weights: Dict[str, float] = field(default_factory=lambda: {
        "graph_depth": 0.20, "cyclomatic": 0.20, "parallelism": 0.15,
        "retry": 0.10, "approval": 0.10, "subflows": 0.10,
        "backend_complexity": 0.10, "node_count": 0.05,
    })
    beginner_threshold: float = 2.5
    intermediate_threshold: float = 5.0
    advanced_threshold: float = 7.5


class CurriculumAssigner:
    def __init__(self, config: Optional[CurriculumConfig] = None):
        self.config = config or CurriculumConfig()
        self._backend_complexity = {
            "cloudslang": 1.0, "uipath": 1.5, "langgraph": 2.5,
            "camunda": 2.0, "temporal": 3.0, "crewai": 3.5,
            "openai_agents": 2.0, "ir": 1.0,
        }

    def assign(self, workflow: Workflow, metrics: Optional[Dict[str, Any]] = None) -> CurriculumLevel:
        score = self.compute_score(workflow, metrics)
        return self._level_from_score(score)

    def assign_record(self, record: SFTRecord, metrics: Optional[Dict[str, Any]] = None) -> CurriculumLevel:
        task_map = {
            "nl_to_planning": 1.0, "planning_to_ir": 1.5,
            "planning_to_cloudslang": 2.0, "planning_to_uipath": 2.0,
            "planning_to_langgraph": 3.0, "planning_to_camunda": 2.5,
            "planning_to_temporal": 3.5, "planning_to_crewai": 4.0,
            "planning_to_agents": 2.5,
            "cloudslang_explain": 1.5, "cloudslang_repair": 3.0,
            "cloudslang_optimize": 3.5, "cloudslang_detect_bug": 3.0,
            "langgraph_explain": 2.5, "langgraph_repair": 4.0,
            "camunda_explain": 2.0,
            "workflow_security_review": 3.0, "workflow_finops_optimization": 3.5,
            "workflow_root_cause_analysis": 4.0,
            "trace_failure_analysis": 3.0, "trace_next_action": 2.5,
            "ir_graph_explanation": 1.5, "graph_backend_translation": 3.5,
            "backend_translate_cloudslang_langgraph": 4.0,
            "backend_translate_cloudslang_camunda": 3.5,
            "backend_translate_langgraph_temporal": 4.5,
            "backend_translate_uipath_cloudslang": 3.5,
            "backend_translate_camunda_crewai": 4.5,
            "workflow_planning": 2.0, "workflow_generation": 2.5,
            "workflow_repair": 3.5, "workflow_translation": 4.0,
            "workflow_optimization": 4.0, "execution_prediction": 3.0,
            "tool_selection": 2.5, "graph_reasoning": 4.5,
        }
        base = task_map.get(record.metadata.task_family, 2.0)
        complexity = record.metadata.complexity * 0.5
        score = base + complexity
        return self._level_from_score(score)

    def compute_score(self, workflow: Workflow, metrics: Optional[Dict[str, Any]] = None) -> float:
        w = self.config.depth_weights
        score = 0.0
        graph_depth = 0
        start = workflow.start_node_id or (list(workflow.nodes.keys())[0] if workflow.nodes else "")
        if start and start in workflow.nodes:
            depth_map = {start: 0}
            q = [start]
            while q:
                nid = q.pop(0)
                for e in workflow.edges:
                    if e.source_id == nid and e.target_id not in depth_map:
                        depth_map[e.target_id] = depth_map[nid] + 1
                        q.append(e.target_id)
            graph_depth = max(depth_map.values()) if depth_map else 0
        score += w["graph_depth"] * min(graph_depth / 10.0, 1.0)
        cyclomatic = 1 + sum(1 for e in workflow.edges if e.edge_type.name in ("CONDITIONAL_TRUE", "CONDITIONAL_FALSE"))
        cyclomatic += sum(1 for n in workflow.nodes.values() if n.loop)
        score += w["cyclomatic"] * min(cyclomatic / 10.0, 1.0)
        parallel_count = sum(1 for n in workflow.nodes.values() if n.parallel)
        score += w["parallelism"] * min(parallel_count / 5.0, 1.0)
        retry_count = sum(1 for n in workflow.nodes.values() if n.retry)
        score += w["retry"] * min(retry_count / 5.0, 1.0)
        approval_count = sum(1 for n in workflow.nodes.values() if n.approval)
        score += w["approval"] * min(approval_count / 3.0, 1.0)
        subflow_count = len(workflow.subflows)
        score += w["subflows"] * min(subflow_count / 3.0, 1.0)
        backend = workflow.metadata.backend or "ir"
        bc = self._backend_complexity.get(backend, 1.0)
        score += w["backend_complexity"] * min(bc / 5.0, 1.0)
        node_count = len(workflow.nodes)
        score += w["node_count"] * min(node_count / 20.0, 1.0)
        return round(score, 3)

    def _level_from_score(self, score: float) -> CurriculumLevel:
        if score <= self.config.beginner_threshold:
            return CurriculumLevel.BEGINNER
        elif score <= self.config.intermediate_threshold:
            return CurriculumLevel.INTERMEDIATE
        elif score <= self.config.advanced_threshold:
            return CurriculumLevel.ADVANCED
        else:
            return CurriculumLevel.EXPERT

    def get_expert_curriculum(self, workflow: Workflow, record: SFTRecord) -> str:
        return self.assign_record(record).value
