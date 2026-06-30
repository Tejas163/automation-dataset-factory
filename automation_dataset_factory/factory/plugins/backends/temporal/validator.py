from typing import List
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class TemporalValidator:
    """Validator for Temporal-specific workflow rules and constraints."""

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Runs Temporal-specific validation checks on the given workflow."""
        results = []
        for nid, node in workflow.nodes.items():
            if node.retry:
                results.append(ValidationResult(ValidationLevel.INFO, f"Temporal: retry -> RetryPolicy", node_id=nid, code="TE_RETRY_POLICY"))
            if node.timeout:
                results.append(ValidationResult(ValidationLevel.INFO, f"Temporal: timeout -> ScheduleToCloseTimeout", node_id=nid, code="TE_TIMEOUT"))
        return results
