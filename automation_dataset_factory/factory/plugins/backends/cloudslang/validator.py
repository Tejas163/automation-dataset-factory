from typing import List
from .....factory.ir.models import Workflow, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


def validate_cloudslang(workflow: Workflow) -> List[ValidationResult]:
    """Validates a workflow against CloudSlang rules.

    Args:
        workflow: The workflow to validate.

    Returns:
        A list of validation results.
    """
    results = []
    valid_namespaces = {"cloudslang", "io.cloudslang", "com.cloudslang", "base", "strings", "lists", "maps", "http", "system"}
    ns = workflow.metadata.name.split(".")[0].lower() if workflow.metadata.name else ""
    if ns and ns not in valid_namespaces and "." not in workflow.metadata.name:
        results.append(ValidationResult(ValidationLevel.WARNING, f"CloudSlang namespace may be invalid: {ns}", code="CS_NAMESPACE"))
    for nid, node in workflow.nodes.items():
        nt = node.node_type.name if node.node_type else ""
        if nt == "LOOP" and node.loop:
            if not node.loop.collection and node.loop.loop_type.name == "FOR_EACH":
                results.append(ValidationResult(ValidationLevel.WARNING, f"CS: for_each loop missing collection", node_id=nid, code="CS_LOOP_COLLECTION"))
        if node.retry and node.retry.max_attempts > 10:
            results.append(ValidationResult(ValidationLevel.WARNING, f"CS: retry attempts > 10", node_id=nid, code="CS_MAX_RETRY"))
    return results


class CloudSlangValidator:
    """Validator for CloudSlang-specific workflow rules and constraints."""

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Runs CloudSlang-specific validation checks on the given workflow."""
        return validate_cloudslang(workflow)
