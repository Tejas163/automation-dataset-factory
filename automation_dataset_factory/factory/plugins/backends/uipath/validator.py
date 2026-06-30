from typing import List
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class UiPathValidator:
    """Validator for UiPath-specific workflow rules and constraints."""

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Runs UiPath-specific validation checks on the given workflow."""
        results = []
        for nid, node in workflow.nodes.items():
            if node.node_type == NodeType.HUMAN_APPROVAL:
                results.append(ValidationResult(ValidationLevel.INFO, f"UiPath: human_approval -> UiPath Modern Approval", node_id=nid, code="UP_APPROVAL"))
            if node.node_type == NodeType.DATABASE and not node.database_query:
                results.append(ValidationResult(ValidationLevel.WARNING, f"UiPath DB activity missing query", node_id=nid, code="UP_DB_QUERY"))
        if not workflow.nodes:
            results.append(ValidationResult(ValidationLevel.ERROR, "UiPath workflow requires at least one activity", code="UP_NO_ACTIVITIES"))
        return results
