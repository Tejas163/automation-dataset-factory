import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.ir import (
    Workflow, Node, Edge, Parameter, NodeType, EdgeType,
    RetryConfig, LoopConfig, TimeoutConfig,
)


def test_workflow_creation():
    wf = Workflow()
    assert wf.id is not None
    assert len(wf.nodes) == 0
    assert len(wf.edges) == 0


def test_add_node():
    wf = Workflow()
    n = Node(name="test_node", node_type=NodeType.TASK)
    nid = wf.add_node(n)
    assert nid == n.id
    assert len(wf.nodes) == 1
    assert wf.nodes[nid].name == "test_node"


def test_add_edge():
    wf = Workflow()
    n1 = Node(name="start", node_type=NodeType.START)
    n2 = Node(name="end", node_type=NodeType.END)
    n1id = wf.add_node(n1)
    n2id = wf.add_node(n2)
    e = Edge(source_id=n1id, target_id=n2id, edge_type=EdgeType.SEQUENCE)
    eid = wf.add_edge(e)
    assert len(wf.edges) == 1
    assert wf.edges[0].source_id == n1id


def test_get_successors():
    wf = Workflow()
    n1 = Node(name="a", node_type=NodeType.TASK)
    n2 = Node(name="b", node_type=NodeType.TASK)
    n1id = wf.add_node(n1)
    n2id = wf.add_node(n2)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id))
    succ = wf.get_successors(n1id)
    assert n2id in succ


def test_topological_sort():
    wf = Workflow()
    n1 = Node(name="a", node_type=NodeType.TASK)
    n2 = Node(name="b", node_type=NodeType.TASK)
    n3 = Node(name="c", node_type=NodeType.TASK)
    n1id = wf.add_node(n1)
    n2id = wf.add_node(n2)
    n3id = wf.add_node(n3)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id))
    wf.add_edge(Edge(source_id=n2id, target_id=n3id))
    order = wf.topological_sort()
    assert order[0] == n1id
    assert order[-1] == n3id


def test_count_nodes():
    wf = Workflow()
    wf.add_node(Node(name="t1", node_type=NodeType.TASK))
    wf.add_node(Node(name="t2", node_type=NodeType.TASK))
    wf.add_node(Node(name="cond", node_type=NodeType.CONDITION))
    counts = wf.count_nodes()
    assert counts.get("TASK", 0) == 2
    assert counts.get("CONDITION", 0) == 1


def test_retry_config():
    rc = RetryConfig(max_attempts=5, jitter=True)
    assert rc.max_attempts == 5
    assert rc.jitter is True


def test_loop_config():
    lc = LoopConfig(collection="items", variable="item", max_iterations=10)
    assert lc.collection == "items"
    assert lc.max_iterations == 10


def test_timeout_config():
    tc = TimeoutConfig(duration_ms=30000, action_on_timeout="fail")
    assert tc.duration_ms == 30000
    assert tc.action_on_timeout == "fail"


def test_parameter():
    p = Parameter(name="instance_type", type="string", required=True)
    assert p.name == "instance_type"
    assert p.required is True


def test_node_with_params():
    n = Node(name="provision", node_type=NodeType.TASK)
    n.parameters["type"] = Parameter(name="type", type="string", value="t2.micro")
    n.parameters["region"] = Parameter(name="region", type="string", value="us-east-1")
    assert len(n.parameters) == 2


def test_edge_types():
    wf = Workflow()
    n1 = Node(name="n1"); n2 = Node(name="n2"); n3 = Node(name="n3")
    n1id = wf.add_node(n1); n2id = wf.add_node(n2); n3id = wf.add_node(n3)
    wf.add_edge(Edge(source_id=n1id, target_id=n2id, edge_type=EdgeType.CONDITIONAL_TRUE))
    wf.add_edge(Edge(source_id=n1id, target_id=n3id, edge_type=EdgeType.CONDITIONAL_FALSE))
    assert len(wf.edges) == 2
    assert wf.edges[0].edge_type == EdgeType.CONDITIONAL_TRUE


def test_workflow_to_dict():
    wf = Workflow()
    wf.metadata.name = "test_flow"
    n = Node(name="task1", node_type=NodeType.TASK)
    nid = wf.add_node(n)
    d = wf.to_dict()
    assert d["metadata"]["name"] == "test_flow"
    assert nid in d["nodes"]
