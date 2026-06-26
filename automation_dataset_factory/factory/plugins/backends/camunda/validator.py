from typing import List
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class CamundaValidator:
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        results = []
        for nid, node in workflow.nodes.items():
            if node.node_type == NodeType.COMPENSATION:
                results.append(ValidationResult(ValidationLevel.INFO, f"Camunda: compensation -> boundary catch compensation", node_id=nid, code="CM_COMPENSATION"))
            if node.node_type == NodeType.TIMEOUT:
                results.append(ValidationResult(ValidationLevel.INFO, f"Camunda: timeout -> boundary timer event", node_id=nid, code="CM_TIMEOUT"))
        if not workflow.nodes:
            results.append(ValidationResult(ValidationLevel.ERROR, "Camunda requires at least one task", code="CM_NO_TASKS"))
        return results
