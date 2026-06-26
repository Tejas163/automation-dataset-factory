import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.validators import (
    WorkflowValidator, ValidationResult, ValidationLevel,
    SchemaValidator, GraphValidator, IRValidator,
)
from automation_dataset_factory.factory.ir import Workflow, Node, Edge, NodeType, EdgeType


def test_validator_empty_workflow():
    v = WorkflowValidator()
    wf = Workflow()
    valid, results = v.validate(wf)
    assert not valid


def test_validator_simple_workflow():
    v = WorkflowValidator()
    wf = Workflow()
    n = Node(name="task1", node_type=NodeType.TASK)
    wf.add_node(n)
    wf.start_node_id = n.id
    wf.end_node_ids = [n.id]
    valid, results = v.validate(wf)
    assert valid


def test_validator_reachable():
    v = WorkflowValidator()
    wf = Workflow()
    n1 = Node(name="n1"); n2 = Node(name="n2")
    n1id = wf.add_node(n1); n2id = wf.add_node(n2)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id))
    wf.start_node_id = n1id
    wf.end_node_ids = [n2id]
    valid, results = v.validate(wf)
    assert valid


def test_validator_unreachable():
    v = WorkflowValidator()
    wf = Workflow()
    n1 = Node(name="n1"); n2 = Node(name="n2")
    n1id = wf.add_node(n1); n2id = wf.add_node(n2)
    wf.start_node_id = n1id
    valid, results = v.validate(wf)
    has_warning = any("unreachable" in r.message.lower() for r in results)
    assert has_warning


def test_schema_validator():
    sv = SchemaValidator()
    wf = Workflow()
    n = Node(name="test")
    n = Node(name="test", node_type=NodeType.TASK)
    n.node_type = None
    wf.add_node(n)
    results = sv.validate(wf)
    assert len(results) > 0  # node has no type, should warn


def test_graph_validator_cycle():
    gv = GraphValidator()
    wf = Workflow()
    n1 = Node(name="a"); n2 = Node(name="b")
    n1id = wf.add_node(n1); n2id = wf.add_node(n2)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id))
    wf.add_edge(Edge(source_id=n2id, target_id=n1id))
    wf.start_node_id = n1id
    results = gv.validate(wf)
    has_cycle_warn = any("cycle" in r.message.lower() for r in results)
    assert has_cycle_warn


def test_ir_validator():
    iv = IRValidator()
    wf = Workflow()
    n = Node(name="test", node_type=NodeType.TASK)
    n.retry = type('RetryConfig', (), {'max_attempts': 0, 'strategy': None})()
    wf.add_node(n)
    results = iv.validate(wf)
    has_error = any("retry" in r.message.lower() and "1" in r.message for r in results)
    assert has_error


def test_validation_result():
    r = ValidationResult(ValidationLevel.ERROR, "test error", code="ERR001")
    assert r.level == ValidationLevel.ERROR
    assert r.message == "test error"
    assert r.code == "ERR001"
