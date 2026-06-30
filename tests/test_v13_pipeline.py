import sys
import os
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata, Workflow, Node, NodeType, Edge, EdgeType, Difficulty
from automation_dataset_factory.factory.instructions.base import TaskFamily, InstructionGenerator
from automation_dataset_factory.factory.instructions.generators import InstructionEngine, NLToPlanningGenerator, PlanningToIRGenerator, _build_nl_description
from automation_dataset_factory.factory.curriculum.assigner import CurriculumAssigner, CurriculumConfig, CurriculumLevel
from automation_dataset_factory.factory.quality.scorer import QualityScorer, QualityConfig, QualityScore
from automation_dataset_factory.factory.balancer.engine import BalancerEngine, BalancerConfig
from automation_dataset_factory.factory.benchmarks.datasets import BenchmarkGenerator, BenchmarkConfig
from automation_dataset_factory.factory.pipeline.engine import PipelineEngine, PipelineConfig
from automation_dataset_factory.factory.exporters.base import get_sft_exporter, SFTJSONLExporter
from automation_dataset_factory.factory.synthesis.engine import SynthesisEngine, SynthesisConfig
from automation_dataset_factory.factory.templates.engine import TemplateEngine


# ============================================================
# V13 Instruction Engine Tests
# ============================================================

def test_instruction_families():
    ie = InstructionEngine(seed=42)
    assert ie is not None
    families = [TaskFamily.NL_TO_PLANNING, TaskFamily.PLANNING_TO_IR, TaskFamily.PLANNING_TO_CLOUDSLANG,
                TaskFamily.WORKFLOW_SECURITY, TaskFamily.WORKFLOW_RCA, TaskFamily.IR_GRAPH_EXPLAIN]
    for fam in families:
        gen = ie._generator_for_family(fam)
        assert gen is not None, f"Generator for {fam} should exist"
        assert gen.task_family == fam


def test_instruction_generates_records():
    engine = TemplateEngine()
    wf = engine.generate()
    wf.metadata.domain = "cloud_compute"
    ie = InstructionEngine(seed=42)
    records = list(ie.generate_all(wf))
    assert len(records) > 0
    for rec in records:
        assert isinstance(rec, SFTRecord)
        assert rec.instruction
        assert rec.output
        assert rec.task
        assert rec.domain


def test_nl_to_planning_generator():
    engine = TemplateEngine()
    wf = engine.generate()
    gen = NLToPlanningGenerator(TaskFamily.NL_TO_PLANNING)
    records = list(gen.generate(wf, wf.id, wf.to_dict()))
    assert len(records) >= 1
    rec = records[0]
    assert "plan" in rec.output.lower() or "steps" in rec.output.lower() or "Workflow Plan" in rec.output


def test_planning_to_ir_generator():
    engine = TemplateEngine()
    wf = engine.generate()
    gen = PlanningToIRGenerator(TaskFamily.PLANNING_TO_IR)
    records = list(gen.generate(wf, wf.id, wf.to_dict()))
    assert len(records) >= 1
    rec = records[0]
    assert rec.task == "planning_to_ir"


def test_sft_record_schema():
    rec = SFTRecord(
        id="test-1", task="nl_to_planning", difficulty="INTERMEDIATE",
        domain="cloud_compute",
        instruction="Convert this NL description to a plan",
        input="Provision a VM and configure networking",
        output="1. provision_instance\n2. create_vpc\n3. configure_security",
        metadata=SFTMetadata(backend="ir", workflow_id="wf-1", complexity=2.5, task_family="nl_to_planning"),
    )
    d = rec.to_dict()
    assert d["id"] == "test-1"
    assert d["task"] == "nl_to_planning"
    assert d["difficulty"] == "INTERMEDIATE"
    assert d["metadata"]["backend"] == "ir"
    assert d["metadata"]["complexity"] == 2.5
    assert d["metadata"]["task_family"] == "nl_to_planning"
    assert "instruction" in d
    assert "output" in d


# ============================================================
# V13 Curriculum Tests
# ============================================================

def test_curriculum_assignment():
    assigner = CurriculumAssigner()
    engine = TemplateEngine()
    wf = engine.generate()
    level = assigner.assign(wf)
    assert level in (CurriculumLevel.BEGINNER, CurriculumLevel.INTERMEDIATE, CurriculumLevel.ADVANCED, CurriculumLevel.EXPERT)
    assert isinstance(level.value, str)


def test_curriculum_record():
    assigner = CurriculumAssigner()
    rec = SFTRecord(task="planning_to_ir", difficulty="BEGINNER", domain="compute",
                    instruction="test instruction", output="test output",
                    metadata=SFTMetadata(complexity=1.0, task_family="planning_to_ir"))
    level = assigner.assign_record(rec)
    assert level in CurriculumLevel.__members__.values()


def test_curriculum_score_increases_with_complexity():
    assigner = CurriculumAssigner()
    engine = TemplateEngine()

    wf_simple = engine.get_template("sequential_provisioning").instantiate()
    wf_complex = engine.get_template("security_compliance_scan").instantiate()

    score_simple = assigner.compute_score(wf_simple)
    score_complex = assigner.compute_score(wf_complex)
    assert score_complex >= score_simple, "Complex workflow should score higher"


# ============================================================
# V13 Quality Tests
# ============================================================

def test_quality_scorer():
    scorer = QualityScorer()
    rec = SFTRecord(task="test", difficulty="INTERMEDIATE", domain="cloud",
                    instruction="Convert this workflow into a CloudSlang definition with proper error handling and retry logic",
                    output="namespace: test\nflow:\n  name: test_flow\n  workflow:\n    - step1:\n        do:\n          - execute\n        navigate:\n          - SUCCESS: step2",
                    metadata=SFTMetadata(complexity=3.0, task_family="planning_to_cloudslang"))
    score = scorer.score_record(rec)
    assert score.overall > 0
    assert score.field_completeness == 1.0
    assert score.length_adequacy > 0


def test_quality_scores_empty_low():
    scorer = QualityScorer()
    rec = SFTRecord(task="", difficulty="", domain="", instruction="", output="")
    score = scorer.score_record(rec)
    assert score.overall < 0.6
    assert score.field_completeness < 0.5


def test_quality_deduplication():
    scorer = QualityScorer()
    rec1 = SFTRecord(task="test", difficulty="INTERMEDIATE", domain="cloud",
                     instruction="test instruction", output="test output")
    rec2 = SFTRecord(task="test", difficulty="INTERMEDIATE", domain="cloud",
                     instruction="test instruction", output="test output")
    s1 = scorer.score_record(rec1)
    s2 = scorer.score_record(rec2)
    assert s1.instruction_uniqueness > 0
    assert s2.instruction_uniqueness == 0.0


# ============================================================
# V13 Balancer Tests
# ============================================================

def test_balancer_basic():
    records = []
    for i in range(20):
        rec = SFTRecord(task="test", difficulty="BEGINNER" if i < 10 else "ADVANCED",
                        domain="cloud", instruction=f"test {i}", output=f"output {i}",
                        metadata=SFTMetadata(task_family="nl_to_planning" if i < 10 else "planning_to_ir",
                                             backend="cloudslang" if i < 10 else "langgraph"))
        records.append(rec)
    balancer = BalancerEngine(BalancerConfig(seed=42))
    result = balancer.balance(records, ["difficulty"])
    assert len(result.records) > 0


def test_balancer_by_field():
    records = []
    for i in range(30):
        rec = SFTRecord(task="test", difficulty="BEGINNER" if i < 5 else "INTERMEDIATE" if i < 15 else "EXPERT",
                        domain="cloud", instruction=f"test {i}", output=f"output {i}")
        records.append(rec)
    balancer = BalancerEngine(BalancerConfig(seed=42))
    result = balancer.balance_by_field(records, "difficulty")
    assert result.original_counts is not None


# ============================================================
# V13 Pipeline Tests
# ============================================================

def test_pipeline_generates_records():
    config = PipelineConfig(
        num_workflows=3, seed=42, strategy="template_only",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=os.path.join(tempfile.gettempdir(), "test_sft_out.jsonl"),
        log_interval=1, stream_batch_size=10,
    )
    pipeline = PipelineEngine(config)
    all_records = []
    for batch in pipeline.run():
        all_records.extend(batch)
    assert len(all_records) > 0
    for rec in all_records:
        assert isinstance(rec, SFTRecord)
        assert rec.instruction
        assert rec.output


def test_pipeline_curriculum_assigned():
    config = PipelineConfig(
        num_workflows=2, seed=42, strategy="template_only",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=os.path.join(tempfile.gettempdir(), "test_sft_curriculum.jsonl"),
    )
    pipeline = PipelineEngine(config)
    all_records = []
    for batch in pipeline.run():
        all_records.extend(batch)
    records_with_curriculum = [r for r in all_records if r.metadata.curriculum_level]
    assert len(records_with_curriculum) > 0


def test_pipeline_full():
    config = PipelineConfig(
        num_workflows=2, seed=42, strategy="template_only",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=os.path.join(tempfile.gettempdir(), "test_sft_full.jsonl"),
    )
    pipeline = PipelineEngine(config)
    stats = pipeline.run_pipeline()
    assert stats.total_workflows > 0
    assert stats.total_records > 0
    assert stats.total_records >= stats.quality_passed


# ============================================================
# V13 Benchmark Tests
# ============================================================

def test_benchmark_generation():
    config = BenchmarkConfig(num_workflows=2, seed=42)
    bg = BenchmarkGenerator(config)
    bset = bg.generate_planning_benchmark()
    assert bset.name == "workflow_planning"
    assert len(bset.records) > 0


def test_benchmark_all_types():
    config = BenchmarkConfig(num_workflows=2, seed=42)
    bg = BenchmarkGenerator(config)
    benchmarks = bg.generate_all()
    assert len(benchmarks) >= 8
    for b in benchmarks:
        assert len(b.records) > 0, f"Benchmark {b.name} should have records"


# ============================================================
# V13 Exporter Tests
# ============================================================

def test_sft_jsonl_exporter():
    exporter = SFTJSONLExporter()
    records = [
        SFTRecord(id="1", task="test", difficulty="BEGINNER", domain="cloud",
                  instruction="test instruction", output="test output",
                  metadata=SFTMetadata(task_family="nl_to_planning"))
    ]
    path = os.path.join(tempfile.gettempdir(), "test_sft_export.jsonl")
    result = exporter.export_records_batch(records, path)
    assert os.path.exists(result)
    with open(result) as f:
        data = json.loads(f.readline())
        assert data["id"] == "1"
        assert data["task"] == "test"
    os.remove(result)


def test_sft_exporter_formats():
    records = [
        SFTRecord(id="1", task="test", difficulty="BEGINNER", domain="cloud",
                  instruction="test instruction", output="test output",
                  metadata=SFTMetadata(task_family="nl_to_planning", backend="ir"))
    ]
    for fmt in ["jsonl", "parquet", "sqlite"]:
        try:
            exporter = get_sft_exporter(fmt)
            path = os.path.join(tempfile.gettempdir(), f"test_sft.{fmt}")
            result = exporter.export_records_batch(records, path)
            assert os.path.exists(result), f"Export {fmt} should create file"
            if fmt == "jsonl":
                os.remove(result)
            elif fmt == "sqlite":
                os.remove(result)
            elif fmt == "parquet":
                os.remove(result)
        except (ImportError, ValueError) as e:
            pass  # Skip if dependency not installed


# ============================================================
# V13 End-to-End Integration Tests
# ============================================================

def test_end_to_end_sft_pipeline(tmp_path):
    config = PipelineConfig(
        num_workflows=5, seed=42, strategy="balanced",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=str(tmp_path / "automation_sft.jsonl"),
    )
    pipeline = PipelineEngine(config)
    stats = pipeline.run_pipeline()

    assert stats.total_workflows > 0
    assert stats.total_records > 0
    assert stats.total_records >= stats.quality_passed
    assert stats.records_per_second > 0


def test_end_to_end_with_balancing(tmp_path):
    config = PipelineConfig(
        num_workflows=5, seed=42, strategy="balanced",
        curriculum_enabled=True, balance_enabled=True,
        sft_output=str(tmp_path / "balanced_sft.jsonl"),
        balance_dimensions=["difficulty"],
    )
    pipeline = PipelineEngine(config)
    result = pipeline.run_with_balancing()

    assert len(result.records) > 0
    assert result.balanced_counts is not None


def test_pipeline_stats_json(tmp_path):
    config = PipelineConfig(
        num_workflows=3, seed=42, strategy="template_only",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=str(tmp_path / "stats_test.jsonl"),
    )
    pipeline = PipelineEngine(config)
    stats = pipeline.run_pipeline()
    stats_dict = stats.to_dict()
    assert "total_workflows" in stats_dict
    assert "total_records" in stats_dict
    assert "records_per_second" in stats_dict
    assert stats_dict["total_workflows"] > 0


def test_pipeline_multi_family(tmp_path):
    config = PipelineConfig(
        num_workflows=3, seed=42, strategy="balanced",
        curriculum_enabled=True, balance_enabled=False,
        sft_output=str(tmp_path / "multi_family.jsonl"),
        task_families=["nl_to_planning", "planning_to_ir", "ir_graph_explanation"],
    )
    pipeline = PipelineEngine(config)
    all_records = []
    for batch in pipeline.run():
        all_records.extend(batch)
    families = set(r.metadata.task_family for r in all_records)
    assert len(families) <= 3  # Only requested families
    for fam in families:
        assert fam in ("nl_to_planning", "planning_to_ir", "ir_graph_explanation")


# ============================================================
# V13 CLI Tests (via direct function calls)
# ============================================================

def test_cli_build_sft():
    from automation_dataset_factory.factory.cli.main import cmd_build_sft
    class Args:
        input = ""
        num_workflows = 5
        seed = 42
        output = os.path.join(tempfile.gettempdir(), "test_sft_output.jsonl")
        strategy = "balanced"
        quality_threshold = 0.5
        curriculum = True
        deduplication = True
        balancing = False
        target_per_class = 0
        checkpoint_dir = ""
        resume = False
        max_records = 0
        log_interval = 1000
    args = Args()
    try:
        cmd_build_sft(args)
        assert os.path.exists(args.output)
        os.remove(args.output)
    except SystemExit:
        pass


def test_cli_curriculum():
    from automation_dataset_factory.factory.cli.main import cmd_curriculum
    rec = SFTRecord(id="test", task="test", difficulty="BEGINNER", domain="cloud",
                    instruction="test instruction", output="test output",
                    metadata=SFTMetadata(task_family="nl_to_planning", complexity=1.0))
    input_path = os.path.join(tempfile.gettempdir(), "curriculum_in.jsonl")
    output_path = os.path.join(tempfile.gettempdir(), "curriculum_out.jsonl")
    with open(input_path, 'w') as f:
        f.write(json.dumps(rec.to_dict()) + '\n')
    try:
        cmd_curriculum(type('Args', (), {'input': input_path, 'output': output_path, 'level': None})())
        assert os.path.exists(output_path)
        with open(output_path) as f:
            data = json.loads(f.readline())
            assert "curriculum_level" in data.get("metadata", {})
        os.remove(output_path)
    except SystemExit:
        pass
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


def test_cli_quality():
    from automation_dataset_factory.factory.cli.main import cmd_quality
    rec = SFTRecord(id="test", task="test", difficulty="INTERMEDIATE", domain="cloud",
                    instruction="Convert this cloud workflow into a detailed plan with multiple steps and error handling",
                    output="Step 1: provision_instance\nStep 2: configure\nStep 3: verify",
                    metadata=SFTMetadata(task_family="nl_to_planning"))
    input_path = os.path.join(tempfile.gettempdir(), "quality_in.jsonl")
    output_path = os.path.join(tempfile.gettempdir(), "quality_out.jsonl")
    with open(input_path, 'w') as f:
        f.write(json.dumps(rec.to_dict()) + '\n')
    try:
        cmd_quality(type('Args', (), {'input': input_path, 'output': output_path, 'threshold': 0.3, 'min_instruction_len': 5, 'max_instruction_len': 2048})())
        assert os.path.exists(output_path)
        os.remove(output_path)
    except SystemExit:
        pass
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


def test_cli_deduplicate():
    from automation_dataset_factory.factory.cli.main import cmd_deduplicate
    input_path = os.path.join(tempfile.gettempdir(), "dedup_in.jsonl")
    output_path = os.path.join(tempfile.gettempdir(), "dedup_out.jsonl")
    with open(input_path, 'w') as f:
        f.write(json.dumps(SFTRecord(id="1", task="t", difficulty="B", domain="d", instruction="same", output="same").to_dict()) + '\n')
        f.write(json.dumps(SFTRecord(id="2", task="t", difficulty="B", domain="d", instruction="same", output="same").to_dict()) + '\n')
        f.write(json.dumps(SFTRecord(id="3", task="t", difficulty="B", domain="d", instruction="different", output="different").to_dict()) + '\n')
    try:
        cmd_deduplicate(type('Args', (), {'input': input_path, 'output': output_path})())
        assert os.path.exists(output_path)
        with open(output_path) as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 2
        os.remove(output_path)
    except SystemExit:
        pass
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


def test_cli_balance():
    from automation_dataset_factory.factory.cli.main import cmd_balance
    input_path = os.path.join(tempfile.gettempdir(), "balance_in.jsonl")
    output_path = os.path.join(tempfile.gettempdir(), "balance_out.jsonl")
    with open(input_path, 'w') as f:
        for i in range(10):
            rec = SFTRecord(id=str(i), task="test", difficulty="BEGINNER" if i < 8 else "ADVANCED",
                            domain="cloud", instruction=f"test {i}", output=f"output {i}",
                            metadata=SFTMetadata(task_family="nl_to_planning"))
            f.write(json.dumps(rec.to_dict()) + '\n')
    try:
        cmd_balance(type('Args', (), {'input': input_path, 'output': output_path, 'dimensions': ["difficulty"], 'target_per_class': 0})())
        assert os.path.exists(output_path)
        os.remove(output_path)
    except SystemExit:
        pass
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


# ============================================================
# V13 Workflow-Level Instruction Count Tests
# ============================================================

def test_workflow_produces_multiple_records():
    config = SynthesisConfig(num_workflows=1, seed=42, strategy="template_only", validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(config)
    ie = InstructionEngine(seed=42)
    for wf in engine.generate():
        records = list(ie.generate_all(wf))
        assert len(records) >= 5, f"Each workflow should produce 5+ records, got {len(records)}"


def test_instruction_diversity():
    config = SynthesisConfig(num_workflows=3, seed=42, strategy="balanced", validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(config)
    ie = InstructionEngine(seed=42)
    all_tasks = set()
    for wf in engine.generate():
        for rec in ie.generate_all(wf):
            all_tasks.add(rec.task)
    assert len(all_tasks) >= 3, f"Should have 3+ unique task types, got {len(all_tasks)}: {all_tasks}"


def test_generated_output_contains_code():
    engine = TemplateEngine()
    wf = engine.get_template("sequential_provisioning").instantiate()
    ie = InstructionEngine(seed=42)
    records = list(ie.generate_all(wf))
    planning_recs = [r for r in records if "planning_to" in r.metadata.task_family or "nl_to_planning" in r.metadata.task_family]
    assert len(planning_recs) > 0
    for rec in planning_recs:
        assert rec.output
        assert len(rec.output) > 20


# ============================================================
# V19+ Regression Tests: record count & dedup rate guarantees
# ============================================================

def test_100_workflows_produce_1000_records():
    """Regression: 100 workflows must generate >= 1000 SFT records.
       Previously the dedup signature (hash of static instruction+task)
       caused >99.99% of records to be falsely deduplicated."""
    config = PipelineConfig(
        num_workflows=100, seed=42, strategy="balanced",
        curriculum_enabled=True, balance_enabled=False,
        deduplicate=True, quality_threshold=0.3,
        log_interval=50, stream_batch_size=100,
        sft_output=os.path.join(tempfile.gettempdir(), "regression_100.jsonl"),
    )
    pipeline = PipelineEngine(config)
    stats = pipeline.run_pipeline()
    assert stats.total_records >= 1000, (
        f"100 workflows must produce >= 1000 records, got {stats.total_records}"
    )


def test_dedup_rate_below_30_percent():
    """Regression: dedup rate must not exceed 30% for unique workflows.
       The old dedup signature caused >99.99% false dedup rate."""
    config = PipelineConfig(
        num_workflows=50, seed=42, strategy="balanced",
        curriculum_enabled=True, balance_enabled=False,
        deduplicate=True, quality_threshold=0.3,
        log_interval=50, stream_batch_size=100,
        sft_output=os.path.join(tempfile.gettempdir(), "regression_dedup.jsonl"),
    )
    pipeline = PipelineEngine(config)
    all_records = []
    dedup_hits = 0
    for batch in pipeline.run():
        all_records.extend(batch)
    total_passed = len(all_records)
    total_deduped = pipeline.stats.total_deduped
    total = total_passed + total_deduped
    if total > 0:
        dedup_rate = (total_deduped / total) * 100
    else:
        dedup_rate = 0.0
    assert dedup_rate < 30.0, (
        f"Dedup rate must be < 30%, got {dedup_rate:.1f}% "
        f"({total_deduped} deduped out of {total})"
    )


def test_dedup_preserves_true_duplicates():
    """Intentional duplicates must still be removed."""
    from automation_dataset_factory.factory.production.deduplicator import Deduplicator
    dedup = Deduplicator()
    rec = SFTRecord(
        id="dup-test", task="nl_to_planning", difficulty="BEGINNER",
        domain="cloud", instruction="test instruction", input="test input",
        output="test output",
        metadata=SFTMetadata(workflow_id="wf-1", task_family="nl_to_planning"),
    )
    assert not dedup.is_duplicate(rec), "First occurrence is not a duplicate"
    assert dedup.is_duplicate(rec), "Second occurrence IS a duplicate"


def test_multiple_workflows_different_records():
    """Each workflow should produce distinct records (different input/output)."""
    config = PipelineConfig(
        num_workflows=3, seed=42, strategy="template_only",
        curriculum_enabled=False, balance_enabled=False,
        deduplicate=True, quality_threshold=0.3,
        log_interval=1, stream_batch_size=100,
        sft_output=os.path.join(tempfile.gettempdir(), "distinct_test.jsonl"),
    )
    pipeline = PipelineEngine(config)
    all_records = []
    record_count = 0
    for batch in pipeline.run():
        all_records.extend(batch)
        record_count = len(all_records)
    assert record_count >= 15, (
        f"3 workflows should produce >= 15 distinct records, got {record_count}"
    )


def test_each_workflow_produces_all_task_families():
    """Every workflow must emit records for all active generator families."""
    config = SynthesisConfig(num_workflows=1, seed=42, strategy="template_only",
                              validate=False, repair=False, deduplicate=False)
    engine = SynthesisEngine(config)
    ie = InstructionEngine(seed=42)
    for wf in engine.generate():
        records = list(ie.generate_all(wf))
    tasks = set(r.task for r in records)
    expected = {"nl_to_planning", "planning_to_ir", "planning_to_cloudslang",
                "planning_to_uipath", "planning_to_langgraph", "planning_to_camunda",
                "planning_to_temporal", "planning_to_crewai", "planning_to_agents",
                "ir_graph_explanation"}
    missing = expected - tasks
    assert not missing, f"Workflow missing task families: {missing}"
    assert len(tasks) >= len(expected)
