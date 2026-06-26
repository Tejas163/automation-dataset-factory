import sys
import os
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory import AutomationDatasetFactory
from automation_dataset_factory.factory.synthesis import SynthesisEngine, SynthesisConfig
from automation_dataset_factory.factory.exporters import get_exporter
from automation_dataset_factory.factory.planning import WorkflowPlanner, PlanStrategy
from automation_dataset_factory.factory.ontology import OntologyLoader
from automation_dataset_factory.factory.templates import TemplateEngine
from automation_dataset_factory.factory.mutation import MutationEngine
from automation_dataset_factory.factory.validators import WorkflowValidator
from automation_dataset_factory.factory.metrics import MetricsCollector
from automation_dataset_factory.factory.graph import GraphBuilder
from automation_dataset_factory.factory.visualization import WorkflowRenderer
from automation_dataset_factory.factory.replay import ReplayEngine
from automation_dataset_factory.factory.execution import ExecutionEngine
from automation_dataset_factory.factory.semantic import SemanticGraph


def test_factory():
    factory = AutomationDatasetFactory()
    assert factory is not None
    count = 0
    for wf in factory.generate(count=5):
        count += 1
        assert wf.id is not None
    assert count == 5


def test_end_to_end_generation():
    config = SynthesisConfig(num_workflows=3, seed=42, strategy="balanced", validate=True, repair=True, deduplicate=True)
    engine = SynthesisEngine(config)
    workflows = list(engine.generate())
    assert len(workflows) >= 3


def test_planning_to_ir():
    loader = OntologyLoader()
    loader.load_defaults()
    planner = WorkflowPlanner(loader)
    steps = planner.generate_plan(PlanStrategy.SEQUENTIAL, "cloud_compute", 3)
    assert len(steps) >= 3


def test_template_to_workflow():
    engine = TemplateEngine()
    wf = engine.generate()
    assert wf is not None
    assert len(wf.nodes) > 0


def test_mutation_pipeline():
    engine = TemplateEngine()
    wf = engine.generate()
    mutator = MutationEngine(seed=42)
    mutated = mutator.apply_multiple(wf, 3)
    assert mutated is not None
    assert len(mutated.metadata.mutation_history) >= 1


def test_validator_pipeline():
    engine = TemplateEngine()
    wf = engine.generate()
    validator = WorkflowValidator()
    valid, results = validator.validate(wf)
    assert valid is not None


def test_exporter_pipeline():
    config = SynthesisConfig(num_workflows=5, strategy="template_only", validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(config)
    workflows = list(engine.generate())
    exporter = get_exporter("jsonl")
    path = exporter.export_batch(workflows, "test_export.jsonl")
    assert os.path.exists(path)
    os.remove(path)


def test_metrics_pipeline():
    engine = TemplateEngine()
    wf = engine.generate()
    mc = MetricsCollector()
    metrics = mc.collect(wf)
    assert metrics.node_count > 0


def test_graph_builder():
    gb = GraphBuilder()
    wf = gb.create_fan_out_join(num_branches=3)
    assert len(wf.nodes) >= 5
    assert wf.start_node_id != ""


def test_semantic_graph():
    engine = TemplateEngine()
    wf = engine.generate()
    sg = SemanticGraph()
    sg = sg.from_workflow(wf)
    assert len(sg.nodes) == len(wf.nodes)


def test_multiple_strategies():
    for strategy in ["balanced", "template_only", "mutation_only", "planning_only"]:
        config = SynthesisConfig(num_workflows=3, seed=42, strategy=strategy, validate=False, repair=False, deduplicate=False)
        engine = SynthesisEngine(config)
        count = sum(1 for _ in engine.generate())
        assert count == 3


def test_visualization():
    engine = TemplateEngine()
    wf = engine.generate()
    renderer = WorkflowRenderer()
    text = renderer.render(wf, "text")
    assert "Workflow:" in text
    mermaid = renderer.render(wf, "mermaid")
    assert "graph" in mermaid


def test_replay_engine():
    re = ReplayEngine()
    engine = TemplateEngine()
    wf = engine.generate()
    rec = re.record(wf)
    assert rec is not None
    assert re.count() >= 1


def test_execution_engine():
    engine = TemplateEngine()
    wf = engine.generate()
    ee = ExecutionEngine(simulate=True)
    trace = ee.execute(wf)
    assert trace.workflow_id == wf.id
    assert len(trace.results) > 0


def test_domain_diversity():
    config = SynthesisConfig(
        num_workflows=10, seed=42, strategy="planning_only",
        domains=["cloud_compute", "cloud_networking", "security_operations"],
        validate=False, repair=False, deduplicate=False,
    )
    engine = SynthesisEngine(config)
    domains_seen = set()
    for wf in engine.generate():
        domains_seen.add(wf.metadata.domain)
    assert len(domains_seen) > 0


def test_plugin_discovery():
    from automation_dataset_factory.factory.plugins.manager import PluginManager
    pm = PluginManager()
    pm.load_backend("cloudslang")
    pm.load_backend("langgraph")
    backends = pm.list_backends()
    assert "cloudslang" in backends
    assert "langgraph" in backends
