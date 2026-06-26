import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.mutation import MutationEngine, MutationType, WorkflowMutator
from automation_dataset_factory.factory.ir import Workflow, Node, NodeType


def test_mutation_engine_creation():
    engine = MutationEngine(seed=42)
    assert engine.seed == 42


def test_parameter_mutation():
    wf = Workflow()
    n = Node(name="test", node_type=NodeType.TASK)
    from automation_dataset_factory.factory.ir import Parameter
    n.parameters["count"] = Parameter(name="count", type="integer", value=10)
    n.parameters["name"] = Parameter(name="name", type="string", value="hello")
    wf.add_node(n)
    mutator = WorkflowMutator(seed=42)
    result = mutator.mutate_parameter_values(wf)
    assert result.mutated is not None
    assert len(result.changes) >= 1 or result.mutation_type == MutationType.PARAMETER_MUTATION


def test_add_retry():
    wf = Workflow()
    n = Node(name="api_call", node_type=NodeType.API)
    wf.add_node(n)
    mutator = WorkflowMutator()
    result = mutator.add_retry_config(wf)
    mutated_node = list(result.mutated.nodes.values())[0]
    assert mutated_node.retry is not None


def test_add_timeout():
    wf = Workflow()
    n = Node(name="db_query", node_type=NodeType.DATABASE)
    wf.add_node(n)
    mutator = WorkflowMutator()
    result = mutator.add_timeout_config(wf)
    mutated_node = list(result.mutated.nodes.values())[0]
    assert mutated_node.timeout is not None


def test_apply_multiple_mutations():
    wf = Workflow()
    wf.add_node(Node(name="task1", node_type=NodeType.TASK))
    wf.add_node(Node(name="task2", node_type=NodeType.TASK))
    engine = MutationEngine(seed=42)
    mutated = engine.apply_multiple(wf, count=3)
    assert mutated is not None
    assert mutated.metadata.mutation_history is not None


def test_generate_variant():
    wf = Workflow()
    wf.add_node(Node(name="task", node_type=NodeType.TASK))
    engine = MutationEngine(seed=42)
    variant = engine.generate_variant(wf, MutationType.PARAMETER_MUTATION)
    assert variant is not None


def test_mutation_result():
    from automation_dataset_factory.factory.mutation import MutationResult
    wf = Workflow(); wf2 = Workflow()
    mr = MutationResult(wf, wf2, MutationType.GRAPH_MUTATION, "test")
    assert mr.accept() is wf2
    assert mr.reject() is wf
