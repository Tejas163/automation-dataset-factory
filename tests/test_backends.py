import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.ir import Workflow, Node, Edge, NodeType, EdgeType, Parameter
from automation_dataset_factory.factory.plugins.backends.cloudslang import CloudSlangBackend
from automation_dataset_factory.factory.plugins.backends.uipath import UiPathBackend
from automation_dataset_factory.factory.plugins.backends.langgraph import LangGraphBackend
from automation_dataset_factory.factory.plugins.backends.camunda import CamundaBackend
from automation_dataset_factory.factory.plugins.backends.temporal import TemporalBackend
from automation_dataset_factory.factory.plugins.backends.crewai import CrewAIBackend
from automation_dataset_factory.factory.plugins.backends.openai_agents import OpenAIAgentsBackend


def _make_test_workflow() -> Workflow:
    wf = Workflow()
    wf.metadata.name = "test_deploy"
    wf.metadata.domain = "cloud_compute"
    n1 = Node(name="provision", node_type=NodeType.TASK)
    n1.parameters["type"] = Parameter(name="type", type="string", value="t2.micro")
    n2 = Node(name="verify", node_type=NodeType.CONDITION)
    n3 = Node(name="notify", node_type=NodeType.NOTIFICATION)
    n1id = wf.add_node(n1); n2id = wf.add_node(n2); n3id = wf.add_node(n3)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id, edge_type=EdgeType.SEQUENCE))
    wf.add_edge(Edge(source_id=n2id, target_id=n3id, edge_type=EdgeType.CONDITIONAL_TRUE))
    wf.start_node_id = n1id; wf.end_node_ids = [n3id]
    return wf


def test_cloudslang_backend():
    backend = CloudSlangBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "namespace:" in output
    assert "flow:" in output
    assert "navigate:" in output


def test_uipath_backend():
    backend = UiPathBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "Activity" in output
    assert "Sequence" in output
    assert "project.json" in output


def test_langgraph_backend():
    backend = LangGraphBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "StateGraph" in output
    assert "def " in output
    assert "compile" in output


def test_camunda_backend():
    backend = CamundaBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "bpmn:definitions" in output
    assert "bpmn:process" in output
    assert "bpmn:sequenceFlow" in output


def test_temporal_backend():
    backend = TemporalBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "temporalio" in output
    assert "@workflow.defn" in output
    assert "async def run" in output


def test_crewai_backend():
    backend = CrewAIBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "Agent" in output
    assert "Crew" in output
    assert "kickoff" in output


def test_openai_agents_backend():
    backend = OpenAIAgentsBackend()
    wf = _make_test_workflow()
    output = backend.generate(wf)
    assert "Agent" in output
    assert "Runner" in output
    assert "asyncio.run" in output


def test_cloudslang_backend_name():
    backend = CloudSlangBackend()
    assert backend.name == "cloudslang"


def test_uipath_backend_name():
    backend = UiPathBackend()
    assert backend.name == "uipath"


def test_langgraph_backend_name():
    backend = LangGraphBackend()
    assert backend.name == "langgraph"


def test_all_backends_generate():
    backends = [
        CloudSlangBackend(), UiPathBackend(), LangGraphBackend(),
        CamundaBackend(), TemporalBackend(), CrewAIBackend(), OpenAIAgentsBackend(),
    ]
    wf = _make_test_workflow()
    for b in backends:
        output = b.generate(wf)
        assert output, f"{b.name} should produce non-empty output"
