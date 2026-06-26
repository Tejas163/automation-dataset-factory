from typing import List
from .....factory.ir.models import Workflow, Node, NodeType
from .....factory.validators.base import ValidationResult, ValidationLevel


class OpenAIAgentsValidator:
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        results = []
        for nid, node in workflow.nodes.items():
            if node.node_type == NodeType.HUMAN_APPROVAL:
                results.append(ValidationResult(ValidationLevel.INFO, f"OpenAI Agents: human_approval -> input_guardrail", node_id=nid, code="OA_GUARDRAIL"))
            if node.node_type == NodeType.TOOL_SELECTION: pass
        return results
