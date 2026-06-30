import os
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import TemporalValidator


class TemporalBackend(BackendPlugin):
    """Backend plugin for generating Temporal.io workflow code in Python."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'temporal'."""
        return "temporal"

    def generate(self, workflow: Workflow) -> str:
        """Generates Temporal Python workflow code from the given workflow model."""
        name = workflow.metadata.name.replace(" ", "_") or "Workflow"
        lines = [
            "from temporalio import workflow",
            "from temporalio.client import Client",
            "from temporalio.worker import Worker",
            "from dataclasses import dataclass, field",
            "from typing import Any, Dict, List, Optional",
            "import asyncio",
            "",
            "@dataclass",
            f"class {name}Params:",
            "    input_data: Dict[str, Any] = field(default_factory=dict)",
            "    config: Dict[str, Any] = field(default_factory=dict)",
            "",
            "@workflow.defn",
            f"class {name}Workflow:",
            "",
        ]
        lines.append("    @workflow.run")
        lines.append(f"    async def run(self, params: {name}Params) -> Dict[str, Any]:")
        lines.append("        workflow.logger.info(f\"Starting workflow with params: {params}\")")
        lines.append("        result = {}")
        for nid, node in workflow.nodes.items():
            nt = node.node_type.name if node.node_type else "TASK"
            vname = node.name.replace(" ", "_").replace("-", "_")
            if nt == "CONDITION":
                expr = node.condition.expression if node.condition else "True"
                lines.append(f"        if {repr(expr)}:")
                lines.append(f"            result['{vname}'] = 'condition_true'")
                lines.append("        else:")
                lines.append(f"            result['{vname}'] = 'condition_false'")
            elif nt == "HUMAN_APPROVAL":
                lines.append(f"        # Temporal does not have native human approval; use Signal")
                lines.append(f"        signal = await workflow.wait_condition(lambda: False, timeout=86400)")
                lines.append(f"        result['{vname}'] = 'approved'")
            elif nt == "API":
                url = node.api_url or "http://localhost"
                lines.append(f"        # External API call: {url}")
                lines.append(f"        result['{vname}'] = await workflow.execute_activity('http_call', {repr(url)})")
            elif nt == "LOOP":
                var = node.loop.variable if node.loop else "item"
                col = node.loop.collection if node.loop else "[]"
                lines.append(f"        for {var} in params.input_data.get('items', []):")
                lines.append(f"            result[f'{vname}_{{{var}}}'] = 'processed'")
            elif nt == "NOTIFICATION":
                lines.append(f"        workflow.logger.info('Notification: {node.description}')")
                lines.append(f"        result['{vname}'] = 'notified'")
            elif nt == "SCRIPT":
                lines.append(f"        # Script execution")
                lines.append(f"        result['{vname}'] = 'executed'")
            else:
                lines.append(f"        result['{vname}'] = 'completed'")
        lines.append("        return result")
        lines.append("")
        lines.append("# Activity definitions")
        lines.append("@workflow.defn")
        lines.append("class Activities:")
        lines.append("    @workflow.activity")
        lines.append('    async def http_call(self, url: str) -> Dict[str, Any]:')
        lines.append("        return {'url': url, 'status': 'ok'}")
        return "\n".join(lines)

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against Temporal-specific rules and constraints."""
        return TemporalValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the Temporal templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
