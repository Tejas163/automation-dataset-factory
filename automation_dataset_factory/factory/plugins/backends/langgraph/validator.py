from typing import List, Set
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class LangGraphValidator:
    """Validator for LangGraph-specific workflow rules and constraints."""

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Runs LangGraph-specific validation checks on the given workflow."""
        results = []
        has_tool = any(n.node_type == NodeType.API for n in workflow.nodes.values())
        has_human = any(n.node_type == NodeType.HUMAN_APPROVAL for n in workflow.nodes.values())
        if has_tool:
            results.append(ValidationResult(ValidationLevel.INFO, "LangGraph: API nodes map to @tool", code="LG_TOOL_NODE"))
        if has_human:
            results.append(ValidationResult(ValidationLevel.INFO, "LangGraph: human_approval -> interrupt_before", code="LG_INTERRUPT"))
        if not workflow.nodes:
            results.append(ValidationResult(ValidationLevel.ERROR, "LangGraph requires at least one node", code="LG_NO_NODES"))
        return results
