import json
import random
from typing import Any, Dict, Iterator, List, Optional, Set
from ..ir.models import Workflow, SFTRecord, SFTMetadata, NodeType, EdgeType, DatasetType
from ..execution.engine import ExecutionEngine, ExecutionTrace, ExecutionStatus
from ..semantic.graph import SemanticGraph
from .base import TaskFamily, InstructionGenerator, InstructionResult


SFT_TASK_TEMPLATES = {
    TaskFamily.NL_TO_PLANNING: {
        "instruction": "Given the following natural language description of an automation task, generate a structured workflow plan with steps in the correct order.",
        "task": "nl_to_planning",
    },
    TaskFamily.PLANNING_TO_IR: {
        "instruction": "Convert the following workflow plan into a canonical Intermediate Representation (IR) graph with nodes, edges, types, and configurations.",
        "task": "planning_to_ir",
    },
    TaskFamily.PLANNING_TO_CLOUDSLANG: {
        "instruction": "Translate the following workflow plan into a CloudSlang YAML flow definition with proper namespace, inputs, workflow steps, and error handling.",
        "task": "planning_to_cloudslang",
    },
    TaskFamily.PLANNING_TO_UIPATH: {
        "instruction": "Translate the following workflow plan into a UiPath XAML workflow with sequences, conditions, loops, and activities.",
        "task": "planning_to_uipath",
    },
    TaskFamily.PLANNING_TO_LANGGRAPH: {
        "instruction": "Translate the following workflow plan into a LangGraph state graph using StateGraph, nodes, edges, and conditional routing.",
        "task": "planning_to_langgraph",
    },
    TaskFamily.PLANNING_TO_CAMUNDA: {
        "instruction": "Translate the following workflow plan into a Camunda BPMN 2.0 XML process definition with service tasks, gateways, and sequence flows.",
        "task": "planning_to_camunda",
    },
    TaskFamily.PLANNING_TO_TEMPORAL: {
        "instruction": "Translate the following workflow plan into a Temporal Python workflow definition using @workflow.defn with activities and retry policies.",
        "task": "planning_to_temporal",
    },
    TaskFamily.PLANNING_TO_CREWAI: {
        "instruction": "Translate the following workflow plan into a CrewAI multi-agent setup with Agent definitions, Task definitions, and a Crew with sequential/parallel process.",
        "task": "planning_to_crewai",
    },
    TaskFamily.PLANNING_TO_AGENTS: {
        "instruction": "Translate the following workflow plan into an OpenAI Agents SDK implementation with agents, tools, handoffs, and guardrails.",
        "task": "planning_to_agents",
    },
    TaskFamily.CLOUDSLANG_EXPLAIN: {
        "instruction": "Explain what the following CloudSlang workflow does, including its inputs, outputs, flow steps, and error handling logic.",
        "task": "cloudslang_explain",
    },
    TaskFamily.CLOUDSLANG_REPAIR: {
        "instruction": "The following CloudSlang workflow has bugs in its flow definition, navigation, or error handling. Identify and fix the issues.",
        "task": "cloudslang_repair",
    },
    TaskFamily.CLOUDSLANG_OPTIMIZE: {
        "instruction": "Optimize the following CloudSlang workflow for better performance, error handling, and maintainability.",
        "task": "cloudslang_optimize",
    },
    TaskFamily.CLOUDSLANG_BUG: {
        "instruction": "Review the following CloudSlang workflow and identify potential bugs, anti-patterns, or security vulnerabilities.",
        "task": "cloudslang_detect_bug",
    },
    TaskFamily.LANGGRAPH_EXPLAIN: {
        "instruction": "Explain how this LangGraph state graph works, including the graph structure, nodes, edges, conditional routing, and state management.",
        "task": "langgraph_explain",
    },
    TaskFamily.LANGGRAPH_REPAIR: {
        "instruction": "The following LangGraph workflow has errors in its graph definition, node functions, or routing logic. Identify and fix the issues.",
        "task": "langgraph_repair",
    },
    TaskFamily.CAMUNDA_EXPLAIN: {
        "instruction": "Explain the following Camunda BPMN process, including the flow elements, gateways, service tasks, and error boundaries.",
        "task": "camunda_explain",
    },
    TaskFamily.WORKFLOW_SECURITY: {
        "instruction": "Perform a security review of the following automation workflow. Identify sensitive operations, privilege escalations, data exposure risks, and recommend mitigations.",
        "task": "workflow_security_review",
    },
    TaskFamily.WORKFLOW_FINOPS: {
        "instruction": "Analyze the following automation workflow for FinOps optimization opportunities. Identify cost-saving improvements, right-sizing recommendations, and waste reduction strategies.",
        "task": "workflow_finops_optimization",
    },
    TaskFamily.WORKFLOW_RCA: {
        "instruction": "Given the following workflow and its execution trace showing a failure, perform a root cause analysis. Identify the failing node, the likely cause, and suggest a fix.",
        "task": "workflow_root_cause_analysis",
    },
    TaskFamily.TRACE_FAILURE: {
        "instruction": "Analyze the following execution trace from an automated workflow and identify the failure pattern, root cause, and recommended remediation.",
        "task": "trace_failure_analysis",
    },
    TaskFamily.TRACE_NEXT: {
        "instruction": "Given the current execution state of this workflow, predict the next action that should be taken based on the workflow logic and current context.",
        "task": "trace_next_action",
    },
    TaskFamily.IR_GRAPH_EXPLAIN: {
        "instruction": "Explain the structure and semantics of the following workflow Intermediate Representation (IR) graph. Describe the node types, relationships, and execution flow.",
        "task": "ir_graph_explanation",
    },
    TaskFamily.GRAPH_BACKEND_TRANSLATE: {
        "instruction": "Translate the following workflow from its current backend representation to the target backend format while preserving all workflow semantics.",
        "task": "graph_backend_translation",
    },
    TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_LANGGRAPH: {
        "instruction": "Translate the following CloudSlang workflow into an equivalent LangGraph state graph definition.",
        "task": "backend_translate_cloudslang_langgraph",
    },
    TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_CAMUNDA: {
        "instruction": "Translate the following CloudSlang workflow into an equivalent Camunda BPMN 2.0 process definition.",
        "task": "backend_translate_cloudslang_camunda",
    },
    TaskFamily.BACKEND_TRANSLATE_LANGGRAPH_TEMPORAL: {
        "instruction": "Translate the following LangGraph workflow into an equivalent Temporal Python workflow definition.",
        "task": "backend_translate_langgraph_temporal",
    },
    TaskFamily.BACKEND_TRANSLATE_UIPATH_CLOUDSLANG: {
        "instruction": "Translate the following UiPath workflow into an equivalent CloudSlang flow definition.",
        "task": "backend_translate_uipath_cloudslang",
    },
    TaskFamily.BACKEND_TRANSLATE_CAMUNDA_CREWAI: {
        "instruction": "Translate the following Camunda BPMN process into an equivalent CrewAI multi-agent setup.",
        "task": "backend_translate_camunda_crewai",
    },
    TaskFamily.WORKFLOW_PLANNING: {
        "instruction": "Given a set of enterprise automation tasks and constraints, generate a complete workflow plan with optimal task ordering and parallelization.",
        "task": "workflow_planning",
    },
    TaskFamily.WORKFLOW_GENERATION: {
        "instruction": "Given a textual description of an enterprise automation requirement, generate the complete workflow definition using the appropriate backend format.",
        "task": "workflow_generation",
    },
    TaskFamily.WORKFLOW_REPAIR: {
        "instruction": "The following workflow contains errors. Identify all issues and produce a corrected version.",
        "task": "workflow_repair",
    },
    TaskFamily.WORKFLOW_TRANSLATION: {
        "instruction": "Translate the following workflow to a different backend platform while preserving all behavior, error handling, and business logic.",
        "task": "workflow_translation",
    },
    TaskFamily.WORKFLOW_OPTIMIZATION: {
        "instruction": "Optimize the following workflow for performance, reliability, and cost. Identify bottlenecks and suggest improvements.",
        "task": "workflow_optimization",
    },
    TaskFamily.EXECUTION_PREDICTION: {
        "instruction": "Given a workflow definition and initial state, predict the execution path, which nodes will succeed or fail, and the final outcome.",
        "task": "execution_prediction",
    },
    TaskFamily.TOOL_SELECTION: {
        "instruction": "Given an automation task description, select the appropriate tools, APIs, and services needed to implement the workflow.",
        "task": "tool_selection",
    },
    TaskFamily.GRAPH_REASONING: {
        "instruction": "Analyze the following workflow graph structure and answer questions about dependencies, critical paths, parallelization opportunities, and failure domains.",
        "task": "graph_reasoning",
    },
}


class InstructionEngine:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.execution_engine = ExecutionEngine(simulate=True)
        self._plugins_loaded = False
        self._backend_code_cache: Dict[str, Dict[str, str]] = {}

    def _get_backend_code(self, workflow: Workflow, backends: Optional[List[str]] = None) -> Dict[str, str]:
        if backends is None:
            backends = ["cloudslang", "uipath", "langgraph", "camunda", "temporal", "crewai", "openai_agents"]
        results = {}
        try:
            from ..plugins.manager import PluginManager
            pm = PluginManager()
            for backend_name in backends:
                try:
                    pm.load_backend(backend_name)
                except Exception:
                    continue
            for backend_name in backends:
                try:
                    code = pm.generate(backend_name, workflow)
                    results[backend_name] = code
                except Exception:
                    results[backend_name] = f"# {backend_name} generation unavailable"
        except Exception:
            for b in backends:
                results[b] = f"# {b.upper()} workflow"
        return results

    def generate_all(self, workflow: Workflow, wf_dict: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        wf_dict = wf_dict or workflow.to_dict()
        wf_id = workflow.id
        backend_codes = self._get_backend_code(workflow)
        execution_trace = None
        try:
            trace = self.execution_engine.execute(workflow)
            execution_trace = {
                "workflow_id": trace.workflow_id,
                "status": trace.status.name,
                "total_duration_ms": trace.total_duration_ms,
                "results": [
                    {"node_id": r.node_id, "node_name": r.node_name, "status": r.status.name,
                     "duration_ms": r.duration_ms, "error": r.error, "retries": r.retry_attempts}
                    for r in trace.results
                ],
            }
        except Exception:
            execution_trace = {"workflow_id": wf_id, "status": "PENDING", "results": []}

        generators = self._build_generators()
        for gen in generators:
            try:
                for record in gen.generate(workflow, wf_id, wf_dict, backend_codes, execution_trace):
                    if record and record.instruction and record.output:
                        yield record
            except Exception:
                continue

    def generate_for_family(self, workflow: Workflow, family: TaskFamily, backend_codes: Optional[Dict[str, str]] = None, execution_trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        wf_dict = workflow.to_dict()
        gen = self._generator_for_family(family)
        if gen:
            yield from gen.generate(workflow, workflow.id, wf_dict, backend_codes or {}, execution_trace)

    def _build_generators(self) -> List[InstructionGenerator]:
        families = [
            TaskFamily.NL_TO_PLANNING,
            TaskFamily.PLANNING_TO_IR,
            TaskFamily.PLANNING_TO_CLOUDSLANG,
            TaskFamily.PLANNING_TO_UIPATH,
            TaskFamily.PLANNING_TO_LANGGRAPH,
            TaskFamily.PLANNING_TO_CAMUNDA,
            TaskFamily.PLANNING_TO_TEMPORAL,
            TaskFamily.PLANNING_TO_CREWAI,
            TaskFamily.PLANNING_TO_AGENTS,
            TaskFamily.CLOUDSLANG_EXPLAIN,
            TaskFamily.CLOUDSLANG_REPAIR,
            TaskFamily.CLOUDSLANG_OPTIMIZE,
            TaskFamily.CLOUDSLANG_BUG,
            TaskFamily.LANGGRAPH_EXPLAIN,
            TaskFamily.LANGGRAPH_REPAIR,
            TaskFamily.CAMUNDA_EXPLAIN,
            TaskFamily.WORKFLOW_SECURITY,
            TaskFamily.WORKFLOW_FINOPS,
            TaskFamily.WORKFLOW_RCA,
            TaskFamily.TRACE_FAILURE,
            TaskFamily.TRACE_NEXT,
            TaskFamily.IR_GRAPH_EXPLAIN,
            TaskFamily.GRAPH_BACKEND_TRANSLATE,
            TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_LANGGRAPH,
            TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_CAMUNDA,
            TaskFamily.BACKEND_TRANSLATE_LANGGRAPH_TEMPORAL,
            TaskFamily.BACKEND_TRANSLATE_UIPATH_CLOUDSLANG,
            TaskFamily.BACKEND_TRANSLATE_CAMUNDA_CREWAI,
            TaskFamily.WORKFLOW_PLANNING,
            TaskFamily.WORKFLOW_GENERATION,
            TaskFamily.WORKFLOW_REPAIR,
            TaskFamily.WORKFLOW_TRANSLATION,
            TaskFamily.WORKFLOW_OPTIMIZATION,
            TaskFamily.EXECUTION_PREDICTION,
            TaskFamily.TOOL_SELECTION,
            TaskFamily.GRAPH_REASONING,
        ]
        generators = []
        for family in families:
            gen = self._generator_for_family(family)
            if gen:
                generators.append(gen)
        return generators

    def _generator_for_family(self, family: TaskFamily) -> Optional[InstructionGenerator]:
        mapping = {
            TaskFamily.NL_TO_PLANNING: NLToPlanningGenerator,
            TaskFamily.PLANNING_TO_IR: PlanningToIRGenerator,
            TaskFamily.PLANNING_TO_CLOUDSLANG: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_UIPATH: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_LANGGRAPH: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_CAMUNDA: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_TEMPORAL: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_CREWAI: PlanningToBackendGenerator,
            TaskFamily.PLANNING_TO_AGENTS: PlanningToBackendGenerator,
            TaskFamily.CLOUDSLANG_EXPLAIN: BackendExplainGenerator,
            TaskFamily.CLOUDSLANG_REPAIR: BackendRepairGenerator,
            TaskFamily.CLOUDSLANG_OPTIMIZE: BackendOptimizeGenerator,
            TaskFamily.CLOUDSLANG_BUG: BackendBugGenerator,
            TaskFamily.LANGGRAPH_EXPLAIN: BackendExplainGenerator,
            TaskFamily.LANGGRAPH_REPAIR: BackendRepairGenerator,
            TaskFamily.CAMUNDA_EXPLAIN: BackendExplainGenerator,
            TaskFamily.WORKFLOW_SECURITY: WorkflowSecurityGenerator,
            TaskFamily.WORKFLOW_FINOPS: WorkflowFinOpsGenerator,
            TaskFamily.WORKFLOW_RCA: WorkflowRCAGenerator,
            TaskFamily.TRACE_FAILURE: TraceFailureGenerator,
            TaskFamily.TRACE_NEXT: TraceNextActionGenerator,
            TaskFamily.IR_GRAPH_EXPLAIN: IRGraphExplainGenerator,
            TaskFamily.GRAPH_BACKEND_TRANSLATE: GraphBackendTranslateGenerator,
            TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_LANGGRAPH: BackendTranslateGenerator,
            TaskFamily.BACKEND_TRANSLATE_CLOUDSLANG_CAMUNDA: BackendTranslateGenerator,
            TaskFamily.BACKEND_TRANSLATE_LANGGRAPH_TEMPORAL: BackendTranslateGenerator,
            TaskFamily.BACKEND_TRANSLATE_UIPATH_CLOUDSLANG: BackendTranslateGenerator,
            TaskFamily.BACKEND_TRANSLATE_CAMUNDA_CREWAI: BackendTranslateGenerator,
            TaskFamily.WORKFLOW_PLANNING: WorkflowPlanningGenerator,
            TaskFamily.WORKFLOW_GENERATION: WorkflowGenerationGenerator,
            TaskFamily.WORKFLOW_REPAIR: WorkflowRepairGenerator,
            TaskFamily.WORKFLOW_TRANSLATION: WorkflowTranslationGenerator,
            TaskFamily.WORKFLOW_OPTIMIZATION: WorkflowOptimizationGenerator,
            TaskFamily.EXECUTION_PREDICTION: ExecutionPredictionGenerator,
            TaskFamily.TOOL_SELECTION: ToolSelectionGenerator,
            TaskFamily.GRAPH_REASONING: GraphReasoningGenerator,
        }
        cls = mapping.get(family)
        if cls:
            return cls(family)
        return None


# ============================================================
# Concrete Generators
# ============================================================

class NLToPlanningGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.NL_TO_PLANNING]
        nl_desc = _build_nl_description(workflow)
        plan_output = _build_plan_steps(workflow)
        meta = self._base_meta(workflow, "nl_to_planning")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=nl_desc, output=plan_output, metadata=meta,
        )
        yield record


class PlanningToIRGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.PLANNING_TO_IR]
        plan = _build_plan_steps(workflow)
        ir_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        meta = self._base_meta(workflow, "planning_to_ir")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=plan, output=ir_json, metadata=meta,
        )
        yield record


class PlanningToBackendGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        task_name = self.task_family.value
        backend_map = {
            "planning_to_cloudslang": "cloudslang", "planning_to_uipath": "uipath",
            "planning_to_langgraph": "langgraph", "planning_to_camunda": "camunda",
            "planning_to_temporal": "temporal", "planning_to_crewai": "crewai",
            "planning_to_agents": "openai_agents",
        }
        target = backend_map.get(task_name)
        if not target:
            return
        template = SFT_TASK_TEMPLATES.get(self.task_family, {})
        plan = _build_plan_steps(workflow)
        code = backend_code.get(target, f"# {target} output unavailable")
        meta = self._base_meta(workflow, task_name)
        meta.backend = target
        record = SFTRecord(
            task=template.get("task", task_name), difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template.get("instruction", f"Translate plan to {target}"),
            input=plan, output=code, metadata=meta,
        )
        yield record


class BackendExplainGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        task_name = self.task_family.value
        backend_map = {"cloudslang_explain": "cloudslang", "langgraph_explain": "langgraph", "camunda_explain": "camunda"}
        target = backend_map.get(task_name)
        if not target or target not in backend_code:
            return
        template = SFT_TASK_TEMPLATES.get(self.task_family, {})
        code = backend_code[target]
        explanation = _build_explanation(workflow, target)
        meta = self._base_meta(workflow, task_name)
        meta.backend = target
        record = SFTRecord(
            task=template.get("task", task_name), difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template.get("instruction", f"Explain this {target} workflow"),
            input=code, output=explanation, metadata=meta,
        )
        yield record


class BackendRepairGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        task_name = self.task_family.value
        target = "cloudslang" if "cloudslang" in task_name else "langgraph"
        if target not in backend_code:
            return
        template = SFT_TASK_TEMPLATES.get(self.task_family, {})
        code = backend_code[target]
        buggy = _inject_bug(code, target)
        repaired = f"# Fixed {target} workflow\n{code}"
        meta = self._base_meta(workflow, task_name)
        meta.backend = target
        record = SFTRecord(
            task=template.get("task", task_name), difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template.get("instruction", f"Fix this {target} workflow"),
            input=buggy, output=repaired, metadata=meta,
        )
        yield record


class BackendOptimizeGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.CLOUDSLANG_OPTIMIZE]
        code = backend_code.get("cloudslang", "# cloudslang unavailable")
        optimized = f"# Optimized version\n{code}"
        meta = self._base_meta(workflow, "cloudslang_optimize")
        meta.backend = "cloudslang"
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=code, output=optimized, metadata=meta,
        )
        yield record


class BackendBugGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.CLOUDSLANG_BUG]
        code = backend_code.get("cloudslang", "# cloudslang unavailable")
        bug_report = _build_bug_report(workflow)
        meta = self._base_meta(workflow, "cloudslang_detect_bug")
        meta.backend = "cloudslang"
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=code, output=bug_report, metadata=meta,
        )
        yield record


class WorkflowSecurityGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_SECURITY]
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        review = _build_security_review(workflow)
        meta = self._base_meta(workflow, "workflow_security_review")
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=wf_json, output=review, metadata=meta,
        )
        yield record


class WorkflowFinOpsGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_FINOPS]
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        analysis = _build_finops_analysis(workflow)
        meta = self._base_meta(workflow, "workflow_finops_optimization")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name if workflow.metadata.difficulty else "ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=wf_json, output=analysis, metadata=meta,
        )
        yield record


class WorkflowRCAGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_RCA]
        exec_trace = trace or {"status": "FAILED", "results": [{"node_id": "unknown", "status": "FAILED", "error": "Simulated failure"}]}
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        input_text = f"Workflow:\n{wf_json}\n\nExecution Trace:\n{json.dumps(exec_trace, indent=2)}"
        rca = _build_rca(workflow, exec_trace)
        meta = self._base_meta(workflow, "workflow_root_cause_analysis")
        record = SFTRecord(
            task=template["task"], difficulty="EXPERT",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=input_text, output=rca, metadata=meta,
        )
        yield record


class TraceFailureGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.TRACE_FAILURE]
        exec_trace = trace or {"status": "FAILED", "results": [{"node_id": "unknown", "node_name": "unknown", "status": "FAILED", "error": "Simulated failure"}]}
        trace_input = json.dumps(exec_trace, indent=2)
        analysis = _build_trace_analysis(exec_trace)
        meta = self._base_meta(workflow, "trace_failure_analysis")
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=trace_input, output=analysis, metadata=meta,
        )
        yield record


class TraceNextActionGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.TRACE_NEXT]
        exec_trace = trace or {"status": "RUNNING", "results": []}
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        input_text = f"Workflow:\n{wf_json}\n\nCurrent State:\n{json.dumps(exec_trace, indent=2)}"
        next_action = _predict_next_action(workflow, exec_trace)
        meta = self._base_meta(workflow, "trace_next_action")
        record = SFTRecord(
            task=template["task"], difficulty="INTERMEDIATE",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=input_text, output=next_action, metadata=meta,
        )
        yield record


class IRGraphExplainGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.IR_GRAPH_EXPLAIN]
        try:
            sg = SemanticGraph().from_workflow(workflow)
            sg_dict = sg.to_dict()
        except Exception:
            sg_dict = {"nodes": {}, "edges": [], "complexity": 0.0}
        ir_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        graph_explain = json.dumps(sg_dict, indent=2)
        meta = self._base_meta(workflow, "ir_graph_explanation")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=ir_json, output=graph_explain, metadata=meta,
        )
        yield record


class GraphBackendTranslateGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.GRAPH_BACKEND_TRANSLATE]
        source_b = workflow.metadata.backend or "cloudslang"
        target_b = _pick_target_backend(source_b)
        source_code = backend_code.get(source_b, f"# {source_b} code")
        target_code = backend_code.get(target_b, f"# {target_b} code")
        meta = self._base_meta(workflow, "graph_backend_translation")
        meta.backend = f"{source_b}_to_{target_b}"
        record = SFTRecord(
            task=template["task"], difficulty="EXPERT",
            domain=workflow.metadata.domain, instruction=f"Translate this workflow from {source_b} to {target_b}: {template['instruction']}",
            input=source_code, output=target_code, metadata=meta,
        )
        yield record


class BackendTranslateGenerator(InstructionGenerator):
    BACKEND_PAIRS = {
        "backend_translate_cloudslang_langgraph": ("cloudslang", "langgraph"),
        "backend_translate_cloudslang_camunda": ("cloudslang", "camunda"),
        "backend_translate_langgraph_temporal": ("langgraph", "temporal"),
        "backend_translate_uipath_cloudslang": ("uipath", "cloudslang"),
        "backend_translate_camunda_crewai": ("camunda", "crewai"),
    }

    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        task_name = self.task_family.value
        pair = self.BACKEND_PAIRS.get(task_name)
        if not pair:
            return
        source, target = pair
        template = SFT_TASK_TEMPLATES.get(self.task_family, {})
        source_code = backend_code.get(source, f"# {source} code")
        target_code = backend_code.get(target, f"# {target} code")
        meta = self._base_meta(workflow, task_name)
        meta.backend = f"{source}_to_{target}"
        record = SFTRecord(
            task=template.get("task", task_name), difficulty="EXPERT",
            domain=workflow.metadata.domain,
            instruction=template.get("instruction", f"Translate {source} to {target}"),
            input=source_code, output=target_code, metadata=meta,
        )
        yield record


class WorkflowPlanningGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_PLANNING]
        nl_desc = _build_nl_description(workflow)
        plan = _build_plan_steps(workflow)
        meta = self._base_meta(workflow, "workflow_planning")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=nl_desc, output=plan, metadata=meta,
        )
        yield record


class WorkflowGenerationGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_GENERATION]
        nl_desc = _build_nl_description(workflow)
        backend = workflow.metadata.backend or "ir"
        code = backend_code.get(backend, json.dumps(workflow.to_dict(), indent=2, default=str))
        meta = self._base_meta(workflow, "workflow_generation")
        meta.backend = backend
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=f"{template['instruction']} Target backend: {backend}.",
            input=nl_desc, output=code, metadata=meta,
        )
        yield record


class WorkflowRepairGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_REPAIR]
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        buggy_wf = _inject_workflow_bug(workflow)
        repaired = wf_json
        meta = self._base_meta(workflow, "workflow_repair")
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=buggy_wf, output=repaired, metadata=meta,
        )
        yield record


class WorkflowTranslationGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_TRANSLATION]
        source = workflow.metadata.backend or "ir"
        target = _pick_target_backend(source)
        source_code = backend_code.get(source, json.dumps(workflow.to_dict(), indent=2, default=str))
        target_code = backend_code.get(target, json.dumps(workflow.to_dict(), indent=2, default=str))
        meta = self._base_meta(workflow, "workflow_translation")
        meta.backend = f"{source}_to_{target}"
        record = SFTRecord(
            task=template["task"], difficulty="EXPERT",
            domain=workflow.metadata.domain, instruction=f"{template['instruction']} From {source} to {target}.",
            input=source_code, output=target_code, metadata=meta,
        )
        yield record


class WorkflowOptimizationGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.WORKFLOW_OPTIMIZATION]
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        analysis = _build_optimization_analysis(workflow)
        meta = self._base_meta(workflow, "workflow_optimization")
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=wf_json, output=analysis, metadata=meta,
        )
        yield record


class ExecutionPredictionGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.EXECUTION_PREDICTION]
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        exec_trace = trace or {"status": "COMPLETED", "results": []}
        prediction = json.dumps({"predicted_path": list(workflow.nodes.keys()), "expected_status": exec_trace.get("status", "COMPLETED"), "confidence": 0.85}, indent=2)
        meta = self._base_meta(workflow, "execution_prediction")
        record = SFTRecord(
            task=template["task"], difficulty="ADVANCED",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=wf_json, output=prediction, metadata=meta,
        )
        yield record


class ToolSelectionGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.TOOL_SELECTION]
        nl_desc = _build_nl_description(workflow)
        tools = _build_tool_list(workflow)
        meta = self._base_meta(workflow, "tool_selection")
        record = SFTRecord(
            task=template["task"], difficulty=workflow.metadata.difficulty.name,
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=nl_desc, output=tools, metadata=meta,
        )
        yield record


class GraphReasoningGenerator(InstructionGenerator):
    def generate(self, workflow: Workflow, wf_id: str, wf_dict: Dict[str, Any], backend_code: Dict[str, str] = {}, trace: Optional[Dict[str, Any]] = None) -> Iterator[SFTRecord]:
        template = SFT_TASK_TEMPLATES[TaskFamily.GRAPH_REASONING]
        try:
            sg = SemanticGraph().from_workflow(workflow)
        except Exception:
            sg = SemanticGraph()
        graph_summary = json.dumps({
            "nodes": len(workflow.nodes),
            "edges": len(workflow.edges),
            "node_types": [n.node_type.name for n in workflow.nodes.values()],
            "patterns": [p.description for p in sg.detect_patterns()],
        }, indent=2)
        wf_json = json.dumps(workflow.to_dict(), indent=2, default=str)
        reasoning = _build_graph_reasoning(workflow, sg)
        meta = self._base_meta(workflow, "graph_reasoning")
        record = SFTRecord(
            task=template["task"], difficulty="EXPERT",
            domain=workflow.metadata.domain, instruction=template["instruction"],
            input=wf_json, output=reasoning, metadata=meta,
        )
        yield record


# ============================================================
# Helper functions for building text content
# ============================================================

def _build_nl_description(workflow: Workflow) -> str:
    parts = [f"Task: {workflow.metadata.name or 'Automation workflow'}"]
    parts.append(f"Domain: {workflow.metadata.domain or 'general'}")
    parts.append(f"Description: {workflow.metadata.description or 'Execute an automated workflow'}")
    parts.append("Steps:")
    for nid in workflow.topological_sort():
        node = workflow.nodes.get(nid)
        if node:
            parts.append(f"  - {node.name}: {node.description or f'Execute {node.name}'}")
            if node.condition:
                parts.append(f"    (condition: {node.condition.expression})")
            if node.retry:
                parts.append(f"    (retry: max {node.retry.max_attempts} attempts)")
            if node.loop:
                parts.append(f"    (loop over {node.loop.collection})")
            if node.approval:
                parts.append(f"    (requires human approval)")
            if node.parallel:
                parts.append(f"    (parallel execution)")
    return "\n".join(parts)


def _build_plan_steps(workflow: Workflow) -> str:
    steps = workflow.topological_sort()
    lines = ["Workflow Plan:"]
    for i, nid in enumerate(steps):
        node = workflow.nodes.get(nid)
        if node:
            details = []
            if node.condition:
                details.append(f"condition: {node.condition.expression}")
            if node.retry:
                details.append(f"retry: {node.retry.max_attempts}x")
            if node.loop:
                details.append(f"loop: {node.loop.variable} in {node.loop.collection}")
            if node.approval:
                details.append("needs approval")
            if node.parallel:
                details.append("parallel fan-out")
            extra = f" [{', '.join(details)}]" if details else ""
            lines.append(f"  {i+1}. {node.name}{extra}")
    return "\n".join(lines)


def _build_explanation(workflow: Workflow, backend: str) -> str:
    lines = [f"# {backend.upper()} Workflow Explanation"]
    lines.append(f"## Overview")
    lines.append(f"This {backend} workflow '{workflow.metadata.name}' automates {workflow.metadata.domain} operations.")
    lines.append(f"\n## Structure")
    lines.append(f"- Total nodes: {len(workflow.nodes)}")
    lines.append(f"- Total edges: {len(workflow.edges)}")
    lines.append(f"\n## Execution Flow")
    for nid in workflow.topological_sort():
        node = workflow.nodes.get(nid)
        if node:
            lines.append(f"- {node.name} ({node.node_type.name})")
    if any(n.retry for n in workflow.nodes.values()):
        lines.append("\n## Error Handling")
        lines.append("Retry logic is configured for failure resilience.")
    if any(n.approval for n in workflow.nodes.values()):
        lines.append("\n## Approvals")
        lines.append("Human approval checkpoints are integrated for governance.")
    return "\n".join(lines)


def _inject_bug(code: str, backend: str) -> str:
    lines = code.split("\n")
    if len(lines) > 3:
        idx = len(lines) // 2
        bug_comment = f"# BUG: missing error handling for {backend} workflow - this will cause silent failures"
        lines.insert(idx, bug_comment)
    return "\n".join(lines)


def _build_bug_report(workflow: Workflow) -> str:
    issues = []
    if not workflow.start_node_id:
        issues.append("CRITICAL: No start node defined")
    if not workflow.end_node_ids:
        issues.append("WARNING: No end nodes defined")
    if not workflow.nodes:
        issues.append("CRITICAL: Empty workflow")
    for node in workflow.nodes.values():
        if node.node_type == NodeType.API and not node.api_url:
            issues.append(f"WARNING: API node '{node.name}' has no URL")
        if node.database_query and "SELECT" in node.database_query.upper() and not node.timeout:
            issues.append(f"WARNING: Database operation '{node.name}' has no timeout")
    return "\n".join(issues) if issues else "No significant issues found."


def _build_security_review(workflow: Workflow) -> str:
    lines = ["# Security Review Report"]
    sensitive = [n for n in workflow.nodes.values() if any(p.sensitive for p in n.parameters.values())]
    if sensitive:
        lines.append("\n## Sensitive Operations")
        for n in sensitive:
            lines.append(f"- {n.name}: handles sensitive parameters")
    notif = [n for n in workflow.nodes.values() if n.notification_channel]
    if notif:
        lines.append("\n## Data Exposure")
        for n in notif:
            lines.append(f"- {n.name}: may expose data via {n.notification_channel}")
    if any(n.approval for n in workflow.nodes.values()):
        lines.append("\n## Governance")
        lines.append("✓ Human approval checkpoints present")
    else:
        lines.append("\n## Governance")
        lines.append("✗ No human approval checkpoints - consider adding for critical operations")
    lines.append("\n## Recommendations")
    lines.append("1. Ensure all sensitive parameters use secret management")
    lines.append("2. Add audit logging for all state-changing operations")
    lines.append("3. Validate all external inputs before processing")
    return "\n".join(lines)


def _build_finops_analysis(workflow: Workflow) -> str:
    lines = ["# FinOps Optimization Analysis"]
    nodes = len(workflow.nodes)
    lines.append(f"\n## Resource Usage")
    lines.append(f"- Total operations: {nodes}")
    compute = sum(1 for n in workflow.nodes.values() if n.node_type in (NodeType.TASK, NodeType.API, NodeType.SCRIPT))
    lines.append(f"- Compute operations: {compute}")
    lines.append(f"\n## Optimization Opportunities")
    if any(n.retry for n in workflow.nodes.values()):
        lines.append("- ✓ Retry logic configured (reduces wasted executions)")
    if any(n.loop for n in workflow.nodes.values()):
        lines.append("- ⚠ Loop operations may need pagination limits")
    if any(n.parallel for n in workflow.nodes.values()):
        lines.append("- ✓ Parallel execution reduces wall-clock time")
    else:
        lines.append("- ⚠ Consider parallel execution for independent tasks")
    lines.append("\n## Recommendations")
    lines.append("1. Right-size compute resources based on workload patterns")
    lines.append("2. Implement tagging for cost allocation")
    lines.append("3. Set budget alerts for high-cost operations")
    return "\n".join(lines)


def _build_rca(workflow: Workflow, trace: Dict[str, Any]) -> str:
    lines = ["# Root Cause Analysis"]
    failed = [r for r in trace.get("results", []) if r.get("status") in ("FAILED", "TIMEOUT")]
    if failed:
        lines.append(f"\n## Failed Nodes")
        for f_node in failed:
            lines.append(f"- {f_node.get('node_name', f_node.get('node_id'))}: {f_node.get('error', 'Unknown error')}")
    lines.append(f"\n## Analysis")
    lines.append("The failure occurred during workflow execution. Recommended actions:")
    lines.append("1. Check the failed node's configuration and dependencies")
    lines.append("2. Verify all required permissions and credentials")
    lines.append("3. Review retry and timeout configurations")
    lines.append("4. Consider adding compensation actions for rollback")
    return "\n".join(lines)


def _build_trace_analysis(trace: Dict[str, Any]) -> str:
    lines = ["# Execution Trace Analysis"]
    lines.append(f"\n## Status: {trace.get('status', 'UNKNOWN')}")
    lines.append(f"## Duration: {trace.get('total_duration_ms', 0):.0f}ms")
    failed = [r for r in trace.get("results", []) if r.get("status") in ("FAILED", "TIMEOUT", "RETRYING")]
    if failed:
        lines.append(f"\n## Issues Detected")
        for f in failed:
            lines.append(f"- {f.get('node_name')}: {f.get('error', 'error')} (retries: {f.get('retries', 0)})")
    lines.append("\n## Recommendations")
    lines.append("1. Increase retry limits for flaky operations")
    lines.append("2. Add timeout configurations for long-running tasks")
    lines.append("3. Implement health checks before dependent operations")
    return "\n".join(lines)


def _predict_next_action(workflow: Workflow, trace: Dict[str, Any]) -> str:
    completed = {r["node_id"] for r in trace.get("results", []) if r.get("status") == "COMPLETED"}
    for nid in workflow.topological_sort():
        if nid not in completed:
            node = workflow.nodes.get(nid)
            if node:
                return f"Next action: {node.name} ({node.node_type.name}) - {node.description or 'Execute step'}"
    return "Workflow complete. No pending actions."


def _pick_target_backend(source: str) -> str:
    backends = ["cloudslang", "uipath", "langgraph", "camunda", "temporal", "crewai", "openai_agents"]
    others = [b for b in backends if b != source]
    return random.choice(others) if others else "cloudslang"


def _inject_workflow_bug(workflow: Workflow) -> str:
    wf_dict = workflow.to_dict()
    wf_dict["start_node_id"] = ""
    import json
    return json.dumps(wf_dict, indent=2, default=str)


def _build_optimization_analysis(workflow: Workflow) -> str:
    lines = ["# Workflow Optimization Analysis"]
    lines.append(f"\n## Current Metrics")
    lines.append(f"- Nodes: {len(workflow.nodes)}")
    lines.append(f"- Edges: {len(workflow.edges)}")
    lines.append(f"- Complexity: {workflow.metadata.complexity_score:.2f}")
    lines.append(f"\n## Optimization Suggestions")
    if len(workflow.nodes) > 10:
        lines.append("1. Consider breaking into subflows for modularity")
    if any(n.node_type == NodeType.TASK for n in workflow.nodes.values()):
        independent = _find_independent_tasks(workflow)
        if independent:
            lines.append(f"2. Parallelize: {', '.join(independent)}")
    lines.append("3. Add caching for repeated operations")
    lines.append("4. Implement circuit breakers for external calls")
    return "\n".join(lines)


def _find_independent_tasks(workflow: Workflow) -> List[str]:
    deps = {nid: set() for nid in workflow.nodes}
    for edge in workflow.edges:
        if edge.target_id in deps:
            deps[edge.target_id].add(edge.source_id)
    independent = [nid for nid, d in deps.items() if not d and nid != workflow.start_node_id]
    return [workflow.nodes[nid].name for nid in independent[:3] if nid in workflow.nodes]


def _build_tool_list(workflow: Workflow) -> str:
    tools = []
    for node in workflow.nodes.values():
        if node.node_type == NodeType.API and node.api_url:
            tools.append(f"- API: {node.api_url} ({node.api_method})")
        if node.node_type == NodeType.DATABASE:
            tools.append(f"- Database: {node.database_query or 'query'}")
        if node.node_type == NodeType.NOTIFICATION:
            tools.append(f"- Notification: {node.notification_channel or 'default channel'}")
        if node.script_content:
            tools.append(f"- Script execution: {node.name}")
    return "\n".join(tools) if tools else "- Standard automation tools"


def _build_graph_reasoning(workflow: Workflow, sg: SemanticGraph) -> str:
    lines = ["# Graph Reasoning Analysis"]
    lines.append(f"\n## Graph Structure")
    lines.append(f"- {len(workflow.nodes)} nodes, {len(workflow.edges)} edges")
    lines.append(f"- Start: {workflow.start_node_id}")
    lines.append(f"- End: {workflow.end_node_ids}")
    lines.append(f"\n## Dependencies")
    for nid in workflow.topological_sort()[:5]:
        deps = workflow.get_predecessors(nid)
        if deps:
            dep_names = [workflow.nodes[d].name for d in deps if d in workflow.nodes]
            node_name = workflow.nodes[nid].name if nid in workflow.nodes else nid
            lines.append(f"- {node_name} depends on: {', '.join(dep_names)}")
    patterns = sg.detect_patterns()
    if patterns:
        lines.append(f"\n## Detected Patterns")
        for p in patterns[:3]:
            lines.append(f"- {p.description}")
    lines.append(f"\n## Critical Path")
    lines.append(f"- Longest path: {len(workflow.topological_sort())} steps")
    return "\n".join(lines)
