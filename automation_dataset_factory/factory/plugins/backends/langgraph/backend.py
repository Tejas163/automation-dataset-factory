import os
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import LangGraphValidator


class LangGraphBackend(BackendPlugin):
    """Backend plugin for generating LangGraph state graph workflow code."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'langgraph'."""
        return "langgraph"

    def generate(self, workflow: Workflow) -> str:
        """Generates LangGraph Python code from the given workflow model."""
        name = workflow.metadata.name.replace(" ", "_") or "WorkflowGraph"
        lines = [
            "from typing import Any, Dict, List, Optional, TypedDict, Literal",
            "from langgraph.graph import StateGraph, END",
            "from langgraph.checkpoint.memory import MemorySaver",
            "from typing_extensions import Annotated",
            "",
            f"class {name}State(TypedDict):",
            "    messages: Annotated[List[Dict], 'messages']",
            "    next: str",
            f"    results: Dict[str, Any]",
            "    error: Optional[str]",
            "",
            f"workflow = StateGraph({name}State)",
            "",
        ]
        for nid, node in workflow.nodes.items():
            func_name = node.name.replace(" ", "_").replace("-", "_")
            nt = node.node_type.name if node.node_type else "TASK"
            lines.append(f"")
            if nt == "CONDITION":
                expr = node.condition.expression if node.condition else "state.get('results', {}).get('valid', False)"
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    condition = {repr(expr)}")
                lines.append(f"    return {{'next': 'true_branch' if condition else 'false_branch'}}")
            elif nt == "HUMAN_APPROVAL":
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    return {{'messages': [{{'role': 'human', 'content': 'Approval required: {node.description}'}}]}}")
            elif nt == "LOOP":
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    items = state.get('items', [1, 2, 3])")
                lines.append(f"    return {{'results': {{'processed': items}}}}")
            elif nt == "API":
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    url = {repr(node.api_url or 'http://localhost:8000/api')}")
                lines.append(f"    return {{'results': {{'api_response': f'Called {{url}}'}}}}")
            elif nt == "NOTIFICATION":
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    return {{'messages': [{{'role': 'assistant', 'content': 'Notification: {node.description}'}}]}}")
            else:
                lines.append(f"def {func_name}(state: {name}State) -> Dict[str, Any]:")
                lines.append(f"    return {{'results': {{'{func_name}': 'executed'}}}}")
        lines.append("")
        for edge in workflow.edges:
            src = workflow.nodes.get(edge.source_id)
            tgt = workflow.nodes.get(edge.target_id)
            if src and tgt:
                sn = src.name.replace(" ", "_").replace("-", "_")
                tn = tgt.name.replace(" ", "_").replace("-", "_")
                if edge.edge_type == EdgeType.CONDITIONAL_TRUE:
                    lines.append(f"workflow.add_conditional_edges('{sn}', lambda s: '{tn}' if s.get('next') == 'true_branch' else END)")
                elif edge.edge_type == EdgeType.CONDITIONAL_FALSE:
                    lines.append(f"workflow.add_conditional_edges('{sn}', lambda s: '{tn}' if s.get('next') == 'false_branch' else END)")
                else:
                    lines.append(f"workflow.add_edge('{sn}', '{tn}')")
        lines.append("")
        lines.append("# Set entry point and compile")
        first = list(workflow.nodes.keys())[0] if workflow.nodes else ""
        if first:
            fn = workflow.nodes[first].name.replace(" ", "_").replace("-", "_")
            lines.append(f"workflow.set_entry_point('{fn}')")
        lines.append(f"graph = workflow.compile(checkpointer=MemorySaver())")
        lines.append(f"")
        lines.append(f"# Usage:")
        lines.append(f"# result = graph.invoke({{{name}State(messages=[], next='', results={{}}, error=None)}}, config={{'configurable': {{'thread_id': '1'}}}})")
        return "\n".join(lines)

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against LangGraph-specific rules and constraints."""
        return LangGraphValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the LangGraph templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
