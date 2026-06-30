import os
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType, Edge, RetryStrategy
from .....factory.validators.base import ValidationResult, ValidationLevel
from ...manager import BackendPlugin
from .validator import CloudSlangValidator


class CloudSlangBackend(BackendPlugin):
    """Backend plugin for generating CloudSlang workflow YAML code."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'cloudslang'."""
        return "cloudslang"

    def generate(self, workflow: Workflow) -> str:
        """Generates CloudSlang YAML workflow code from the given workflow model."""
        lines = []
        name = workflow.metadata.name.replace(" ", "_") or "generated_flow"
        lines.append(f"namespace: cloudslang.flows.{name}")
        lines.append(f"imports:")
        lines.append(f"  base: cloudslang.base")
        lines.append(f"  strings: cloudslang.strings")
        lines.append("")
        lines.append(f"flow:")
        lines.append(f"  name: {name}")
        lines.append("")
        lines.append("  inputs:")
        for iname, iparam in workflow.inputs.items():
            lines.append(f"    - {iname}:")
            lines.append(f"        required: {'true' if getattr(iparam, 'required', True) else 'false'}")
        lines.append("")
        lines.append("  outputs:")
        for oname in workflow.outputs:
            lines.append(f"    - {oname}")
        lines.append("")
        lines.append("  workflow:")
        for edge in workflow.edges:
            src = workflow.nodes.get(edge.source_id)
            tgt = workflow.nodes.get(edge.target_id)
            if not src or not tgt:
                continue
            src_name = src.name.replace(" ", "_")
            tgt_name = tgt.name.replace(" ", "_")
            if edge.edge_type == EdgeType.SEQUENCE:
                lines.append(f"    - {src_name}:")
                lines.append(f"        do:")
                lines.append(f"          {src_name}_action:")
                lines.append(f"            - {self._action_for_node(src)}")
                lines.append(f"        navigate:")
                lines.append(f"          - {tgt_name}: SUCCESS")
                lines.append(f"          - FAILURE: failure_handler")
            elif edge.edge_type == EdgeType.CONDITIONAL_TRUE:
                lines.append(f"    - {src_name}:")
                lines.append(f"        do:")
                lines.append(f"          check_condition:")
                lines.append(f"            - {self._action_for_node(src)}")
                lines.append(f"        navigate:")
                lines.append(f"          - {tgt_name}: SUCCESS")
                lines.append(f"          - {self._fallback_name(edge, workflow)}: FAILURE")
            elif edge.edge_type == EdgeType.PARALLEL_FANOUT:
                lines.append(f"    - parallel_{src_name}:")
                lines.append(f"        parallel:")
                lines.append(f"          - {tgt_name}:")
                lines.append(f"              do:")
                lines.append(f"                {tgt_name}_action:")
                lines.append(f"                  - {self._action_for_node(tgt)}")
        lines.append("")
        lines.append("  results:")
        lines.append("    - SUCCESS")
        lines.append("    - FAILURE")
        lines.append("")
        lines.append("  on_failure:")
        lines.append("    - failure_handler:")
        lines.append("        do:")
        lines.append("          notify_failure:")
        lines.append("            - log_error")
        lines.append("")
        return "\n".join(lines)

    def _action_for_node(self, node: Node) -> str:
        if node.node_type == NodeType.API and node.api_url:
            return f'http_request.get(url="{node.api_url}")'
        if node.node_type == NodeType.SCRIPT and node.script_content:
            return f'python.execute(script="{node.script_content[:50]}")'
        if node.node_type == NodeType.DATABASE:
            return f'database.query(sql="{node.database_query or "SELECT 1"}")'
        return f'base.print(message="Executing {node.name}")'

    def _fallback_name(self, edge: Edge, workflow: Workflow) -> str:
        for e in workflow.edges:
            if e.source_id == edge.source_id and e.edge_type == EdgeType.CONDITIONAL_FALSE:
                tgt = workflow.nodes.get(e.target_id)
                if tgt:
                    return tgt.name.replace(" ", "_")
        return "failure_handler"

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against CloudSlang-specific rules and constraints."""
        return CloudSlangValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the CloudSlang templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")

    def ontology_path(self) -> Optional[str]:
        """Returns the path to the CloudSlang ontology file if it exists."""
        p = os.path.join(os.path.dirname(__file__), "ontology.yaml")
        return p if os.path.exists(p) else None
