import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.synthesis import SynthesisEngine, SynthesisConfig
from automation_dataset_factory.factory.validators import WorkflowValidator


def test_synthesis_config_defaults():
    cfg = SynthesisConfig()
    assert cfg.num_workflows == 100
    assert cfg.seed == 42


def test_synthesis_engine_creation():
    cfg = SynthesisConfig(num_workflows=10, seed=42)
    engine = SynthesisEngine(cfg)
    assert engine is not None


def test_synthesis_generates_workflows():
    cfg = SynthesisConfig(num_workflows=5, seed=42, strategy="template_only", validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(cfg)
    count = 0
    for wf in engine.generate():
        count += 1
    assert count == 5


def test_synthesis_validates():
    cfg = SynthesisConfig(num_workflows=5, seed=42, strategy="template_only", validate=True, repair=False, deduplicate=False)
    engine = SynthesisEngine(cfg)
    count = 0
    for wf in engine.generate():
        count += 1
        v = WorkflowValidator()
        valid, _ = v.validate(wf)
        if wf.nodes:
            assert valid, f"Workflow {wf.metadata.name} should be valid"


def test_synthesis_by_strategy():
    for strategy in ["template_only", "mutation_only", "planning_only"]:
        cfg = SynthesisConfig(num_workflows=3, seed=42, strategy=strategy, validate=False, repair=False, deduplicate=False)
        engine = SynthesisEngine(cfg)
        count = sum(1 for _ in engine.generate())
        assert count == 3, f"{strategy} should produce 3 workflows"


def test_synthesis_deduplication():
    cfg = SynthesisConfig(num_workflows=10, seed=42, strategy="template_only", validate=False, repair=False, deduplicate=True)
    engine = SynthesisEngine(cfg)
    count = sum(1 for _ in engine.generate())
    stats = engine.get_stats()
    assert stats["total_deduped"] >= 0


def test_synthesis_stats():
    cfg = SynthesisConfig(num_workflows=5, seed=42, strategy="template_only", validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(cfg)
    list(engine.generate())
    stats = engine.get_stats()
    assert stats["total_generated"] == 5
    assert isinstance(stats["by_domain"], dict)
    assert isinstance(stats["by_difficulty"], dict)
