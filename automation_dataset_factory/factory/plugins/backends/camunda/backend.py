import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import CamundaValidator


class CamundaBackend(BackendPlugin):
    """Backend plugin for generating Camunda BPMN workflow XML."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'camunda'."""
        return "camunda"

    def generate(self, workflow: Workflow) -> str:
        """Generates a Camunda BPMN XML string from the given workflow model."""
        name = workflow.metadata.name.replace(" ", "_") or "Process"
        doc = '''<?xml version="1.0" encoding="UTF-8"?>
<bpmn:definitions
  xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL"
  xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI"
  xmlns:camunda="http://camunda.org/schema/1.0/bpmn"
  targetNamespace="http://camunda.org/schema/1.0/bpmn">
  <bpmn:process id="''' + name + '''" name="''' + name + '''" isExecutable="true">
'''
        node_ids = list(workflow.nodes.keys())
        for i, nid in enumerate(node_ids):
            node = workflow.nodes[nid]
            nt = node.node_type.name if node.node_type else "TASK"
            eid = f"elem_{i}"
            ename = node.name.replace(" ", "_")
            if nt == "CONDITION":
                doc += f'    <bpmn:exclusiveGateway id="{eid}" name="{ename}" />\n'
            elif nt == "PARALLEL":
                doc += f'    <bpmn:parallelGateway id="{eid}" name="{ename}" />\n'
            elif nt == "HUMAN_APPROVAL":
                doc += f'    <bpmn:userTask id="{eid}" name="{ename}" camunda:assignee="${{approver}}" />\n'
            elif nt == "NOTIFICATION":
                doc += f'    <bpmn:sendTask id="{eid}" name="{ename}" />\n'
            elif nt == "API":
                doc += f'    <bpmn:serviceTask id="{eid}" name="{ename}" camunda:type="external" topic="{ename}" />\n'
            elif nt == "SCRIPT":
                doc += f'    <bpmn:scriptTask id="{eid}" name="{ename}" scriptFormat="groovy"><bpmn:script>// {node.script_content or "exec"}</bpmn:script></bpmn:scriptTask>\n'
            elif nt == "COMPENSATION":
                doc += f'    <bpmn:intermediateThrowEvent id="{eid}" name="{ename}"><bpmn:compensateEventDefinition /></bpmn:intermediateThrowEvent>\n'
            elif nt == "TIMEOUT":
                ms = node.timeout.duration_ms if node.timeout else 60000
                doc += f'    <bpmn:boundaryEvent id="{eid}" name="{ename}" attachedToRef="elem_{i-1}"><bpmn:timerEventDefinition><bpmn:timeDuration xsi:type="bpmn:tFormalExpression">PT{ms//1000}S</bpmn:timeDuration></bpmn:timerEventDefinition></bpmn:boundaryEvent>\n'
            elif nt == "START":
                doc += f'    <bpmn:startEvent id="{eid}" name="{ename}" />\n'
            elif nt == "END":
                doc += f'    <bpmn:endEvent id="{eid}" name="{ename}" />\n'
            else:
                doc += f'    <bpmn:serviceTask id="{eid}" name="{ename}" camunda:topic="{ename}" />\n'
        for edge in workflow.edges:
            i = node_ids.index(edge.source_id) if edge.source_id in node_ids else -1
            j = node_ids.index(edge.target_id) if edge.target_id in node_ids else -1
            if i >= 0 and j >= 0:
                doc += f'    <bpmn:sequenceFlow id="flow_{i}_{j}" sourceRef="elem_{i}" targetRef="elem_{j}" />\n'
        doc += '''  </bpmn:process>
</bpmn:definitions>'''
        return doc

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against Camunda-specific rules and constraints."""
        return CamundaValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the Camunda templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
