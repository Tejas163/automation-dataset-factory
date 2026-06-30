import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import UiPathValidator


class UiPathBackend(BackendPlugin):
    """Backend plugin for generating UiPath XAML workflows."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'uipath'."""
        return "uipath"

    def generate(self, workflow: Workflow) -> str:
        """Generates a UiPath XAML workflow string from the given workflow model."""
        wf_name = workflow.metadata.name.replace(" ", "_") or "Main"
        lines = [
            '<Activity mc:Ignorable="sap sap2010" x:Class="' + wf_name + '"',
            '    xmlns="http://schemas.uipath.com/workflow/activities"',
            '    xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"',
            '    xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"',
            '    xmlns:sap="http://schemas.microsoft.com/netfx/2009/xaml/activities/presentation"',
            '    xmlns:sap2010="http://schemas.microsoft.com/netfx/2010/xaml/activities/presentation">',
        ]
        lines.append("  <Sequence>")
        for nid, node in workflow.nodes.items():
            xaml = self._node_to_xaml(node)
            lines.append(f"    {xaml}")
        lines.append("  </Sequence>")
        lines.append("</Activity>")
        project_json = self._generate_project_json(wf_name)
        return "\n".join(lines) + "\n\n# project.json for UiPath:\n" + project_json

    def _node_to_xaml(self, node: Node) -> str:
        nt = node.node_type.name if node.node_type else "TASK"
        name = node.name.replace(" ", "_")
        if nt == "TASK":
            desc = node.description or f"Execute {name}"
            return f'<Sequence DisplayName="{desc}"><WriteLine Text="Executing {name}" /></Sequence>'
        elif nt == "CONDITION":
            expr = node.condition.expression if node.condition else "True"
            return f'<If Condition="{expr}"><If.Then><Sequence /></If.Then><If.Else><Sequence /></If.Else></If>'
        elif nt == "LOOP":
            var = node.loop.variable if node.loop else "item"
            col = node.loop.collection if node.loop else "items"
            return f'<ForEach x:TypeArguments="x:Object" CurrentItem="{var}" ItemsSource="[{col}]"><Sequence /></ForEach>'
        elif nt == "HUMAN_APPROVAL":
            return f'<UiPath.Core.Activities.Approval DisplayName="Approval: {name}" />'
        elif nt == "DATABASE":
            q = node.database_query or "SELECT 1"
            return f'<UiPath.Database.Activities.ExecuteQuery Query="{q}" />'
        elif nt == "NOTIFICATION":
            return f'<UiPath.Core.Activities.SendEmail DisplayName="Send: {name}" />'
        elif nt == "API":
            url = node.api_url or "http://localhost"
            return f'<HttpClient RequestUrl="{url}" Method="{node.api_method}" />'
        else:
            return f'<WriteLine Text="Activity: {name}" />'

    def _generate_project_json(self, name: str) -> str:
        import json
        return json.dumps({
            "name": name, "description": f"UiPath workflow generated from IR",
            "main": "Main.xaml", "schemaVersion": "1.0", "studioVersion": "22.10.3.0",
            "projectVersion": "1.0.0", "runtimeType": "Windows", "outputType": "Process",
            "dependencies": {"UiPath.System.Activities": "[22.10.3.0]", "UiPath.Excel.Activities": "[2.20.1.0]"},
            "webServices": [],
        }, indent=2)

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against UiPath-specific rules and constraints."""
        return UiPathValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the UiPath templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
