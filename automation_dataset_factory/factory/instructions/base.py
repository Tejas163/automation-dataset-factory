from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, Iterator, List, Optional
from ..ir.models import Workflow, SFTRecord, SFTMetadata


class TaskFamily(Enum):
    NL_TO_PLANNING = "nl_to_planning"
    PLANNING_TO_IR = "planning_to_ir"
    PLANNING_TO_CLOUDSLANG = "planning_to_cloudslang"
    PLANNING_TO_UIPATH = "planning_to_uipath"
    PLANNING_TO_LANGGRAPH = "planning_to_langgraph"
    PLANNING_TO_CAMUNDA = "planning_to_camunda"
    PLANNING_TO_TEMPORAL = "planning_to_temporal"
    PLANNING_TO_CREWAI = "planning_to_crewai"
    PLANNING_TO_AGENTS = "planning_to_agents"
    CLOUDSLANG_EXPLAIN = "cloudslang_explain"
    CLOUDSLANG_REPAIR = "cloudslang_repair"
    CLOUDSLANG_OPTIMIZE = "cloudslang_optimize"
    CLOUDSLANG_BUG = "cloudslang_detect_bug"
    LANGGRAPH_EXPLAIN = "langgraph_explain"
    LANGGRAPH_REPAIR = "langgraph_repair"
    CAMUNDA_EXPLAIN = "camunda_explain"
    WORKFLOW_SECURITY = "workflow_security_review"
    WORKFLOW_FINOPS = "workflow_finops_optimization"
    WORKFLOW_RCA = "workflow_root_cause_analysis"
    TRACE_FAILURE = "trace_failure_analysis"
    TRACE_NEXT = "trace_next_action"
    IR_GRAPH_EXPLAIN = "ir_graph_explanation"
    GRAPH_BACKEND_TRANSLATE = "graph_backend_translation"
    BACKEND_TRANSLATE_CLOUDSLANG_LANGGRAPH = "backend_translate_cloudslang_langgraph"
    BACKEND_TRANSLATE_CLOUDSLANG_CAMUNDA = "backend_translate_cloudslang_camunda"
    BACKEND_TRANSLATE_LANGGRAPH_TEMPORAL = "backend_translate_langgraph_temporal"
    BACKEND_TRANSLATE_UIPATH_CLOUDSLANG = "backend_translate_uipath_cloudslang"
    BACKEND_TRANSLATE_CAMUNDA_CREWAI = "backend_translate_camunda_crewai"
    WORKFLOW_PLANNING = "workflow_planning"
    WORKFLOW_GENERATION = "workflow_generation"
    WORKFLOW_REPAIR = "workflow_repair"
    WORKFLOW_TRANSLATION = "workflow_translation"
    WORKFLOW_OPTIMIZATION = "workflow_optimization"
    EXECUTION_PREDICTION = "execution_prediction"
    TOOL_SELECTION = "tool_selection"
    GRAPH_REASONING = "graph_reasoning"


@dataclass
class InstructionResult:
    record: SFTRecord
    quality_score: float = 1.0
    curriculum_level: str = ""


class InstructionGenerator:
    def __init__(self, task_family: TaskFamily):
        self.task_family = task_family

    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: str = "", trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        raise NotImplementedError

    def _base_meta(self, workflow: Workflow, task_family: str) -> SFTMetadata:
        return SFTMetadata(
            backend=workflow.metadata.backend or "ir",
            workflow_id=workflow.id,
            complexity=workflow.metadata.complexity_score,
            strategy=workflow.metadata.dataset_type.name if workflow.metadata.dataset_type else "",
            template=workflow.metadata.template_id,
            mutation_history=workflow.metadata.mutation_history,
            task_family=task_family,
            domains=[workflow.metadata.domain] if workflow.metadata.domain else [],
        )
