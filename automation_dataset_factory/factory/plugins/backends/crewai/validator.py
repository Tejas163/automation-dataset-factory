from typing import List
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class CrewAIValidator:
    """Validator for CrewAI-specific workflow rules and constraints."""

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Runs CrewAI-specific validation checks on the given workflow."""
        results = []
        has_llm = any(n.node_type == NodeType.LLM_CALL for n in workflow.nodes.values())
        if has_llm:
            results.append(ValidationResult(ValidationLevel.INFO, "CrewAI: LLM nodes -> Agent tasks", code="CA_AGENT_TASK"))
        task_count = sum(1 for n in workflow.nodes.values() if n.node_type == NodeType.TASK)
        if task_count > 10:
            results.append(ValidationResult(ValidationLevel.WARNING, f"CrewAI: {task_count} tasks may need multiple agents", code="CA_MANY_TASKS"))
        return results
