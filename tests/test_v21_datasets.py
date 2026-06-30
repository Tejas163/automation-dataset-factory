import json
import os
import sys
import tempfile
import shutil
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automation_dataset_factory.factory.datasets.schemas import (
    SFTRecord, DPORecord, ORPORecord, KTORecord, GRPORecord, RLVRRecord, EvaluationRecord,
)
from automation_dataset_factory.factory.datasets.streaming import (
    read_jsonl, write_jsonl, count_jsonl, peek_jsonl, stream_records, chunked,
)
from automation_dataset_factory.factory.datasets.checkpoint import CheckpointState, close_connection as ckpt_close
from automation_dataset_factory.factory.datasets.quality import QualityFilter
from automation_dataset_factory.factory.datasets.curriculum import CurriculumScheduler
from automation_dataset_factory.factory.datasets.dedup import Deduplicator
from automation_dataset_factory.factory.datasets.balancing import Balancer
from automation_dataset_factory.factory.datasets.plugins import Plugin, PluginManager
from automation_dataset_factory.factory.datasets.base import BuilderConfig, DatasetBuilder
from automation_dataset_factory.factory.datasets.sft import SFTDatasetBuilder
from automation_dataset_factory.factory.datasets.dpo import DPODatasetBuilder
from automation_dataset_factory.factory.datasets.orpo import ORPODatasetBuilder
from automation_dataset_factory.factory.datasets.kto import KTODatasetBuilder
from automation_dataset_factory.factory.datasets.grpo import GRPODatasetBuilder
from automation_dataset_factory.factory.datasets.rlvr import RLVRDatasetBuilder
from automation_dataset_factory.factory.datasets.evaluation import EvaluationDatasetBuilder
from automation_dataset_factory.factory.ir.models import Workflow, WorkflowMetadata, Node, NodeType, Edge, EdgeType, Parameter


# ========== Fixtures ==========

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    ckpt_close()
    shutil.rmtree(d)


@pytest.fixture
def sample_workflow():
    wf = Workflow()
    wf.metadata.name = "test_workflow"
    wf.metadata.description = "A test workflow for dataset building"
    wf.metadata.domain = "CLOUD"
    wf.metadata.difficulty = "INTERMEDIATE"
    wf.metadata.backend = "test"
    wf.metadata.complexity_score = 0.7
    n1 = Node(id="n1", name="scan_resources", node_type=NodeType.TASK, description="Scan cloud resources", script_content="List all compute instances in us-east-1")
    n2 = Node(id="n2", name="analyze_logs", node_type=NodeType.LLM_CALL, description="Analyze system logs", llm_prompt="Analyze these logs for anomalies")
    n3 = Node(id="n3", name="generate_report", node_type=NodeType.SCRIPT, description="Generate summary report", script_content="Report generated: all systems operational")
    wf.add_node(n1)
    wf.add_node(n2)
    wf.add_node(n3)
    wf.add_edge(Edge(id="e1", source_id="n1", target_id="n2", edge_type=EdgeType.SEQUENCE))
    wf.add_edge(Edge(id="e2", source_id="n2", target_id="n3", edge_type=EdgeType.SEQUENCE))
    wf.start_node_id = "n1"
    wf.end_node_ids = ["n3"]
    return wf


@pytest.fixture
def workflow_gen(sample_workflow):
    def gen():
        for _ in range(3):
            yield sample_workflow
    return gen()


@pytest.fixture
def sft_record():
    return SFTRecord(instruction="test instruction", input="test input", output="test output")


@pytest.fixture
def dpo_record():
    return DPORecord(instruction="test", chosen="good response", rejected="bad response")


@pytest.fixture
def orpo_record():
    return ORPORecord(instruction="test", chosen="good", rejected="bad", chosen_score=0.9, rejected_score=0.3)


@pytest.fixture
def kto_record():
    return KTORecord(instruction="test", response="some response", label="desirable")


@pytest.fixture
def grpo_record():
    return GRPORecord(instruction="test", completions=["a", "b", "c"], rewards=[1.0, 0.5, 0.0], advantages=[0.8, -0.2, -0.6])


@pytest.fixture
def rlvr_record():
    return RLVRRecord(instruction="test", reasoning_steps=["step1", "step2"], final_answer="42", reward=1.0, verifier_score=0.9)


@pytest.fixture
def eval_record():
    return EvaluationRecord(instruction="test", input="input", reference_output="expected", category="reasoning")


# ========== Test Schemas ==========

class TestSFTRecord:
    def test_create(self):
        rec = SFTRecord(instruction="instr", input="inp", output="out", task="task", domain="CLOUD", difficulty="BEGINNER")
        assert rec.instruction == "instr"
        assert rec.input == "inp"
        assert rec.output == "out"
        assert rec.domain == "CLOUD"

    def test_to_dict(self):
        rec = SFTRecord(instruction="instr", output="out")
        d = rec.to_dict()
        assert d["instruction"] == "instr"
        assert d["output"] == "out"
        assert "id" in d
        assert "quality_score" in d

    def test_from_dict(self):
        d = {"instruction": "a", "input": "b", "output": "c", "task": "d", "domain": "CLOUD", "difficulty": "INTERMEDIATE", "quality_score": 0.8, "curriculum_level": 1, "metadata": {}}
        rec = SFTRecord.from_dict(d)
        assert rec.instruction == "a"
        assert rec.output == "c"
        assert rec.quality_score == 0.8
        assert rec.curriculum_level == 1

    def test_roundtrip(self):
        rec1 = SFTRecord(instruction="hello", output="world", domain="CLOUD", quality_score=0.9)
        rec2 = SFTRecord.from_dict(rec1.to_dict())
        assert rec1.instruction == rec2.instruction
        assert rec1.output == rec2.output
        assert rec1.quality_score == rec2.quality_score


class TestDPORecord:
    def test_create(self):
        rec = DPORecord(instruction="instr", chosen="good", rejected="bad")
        assert rec.chosen == "good"
        assert rec.rejected == "bad"

    def test_to_dict(self):
        rec = DPORecord(instruction="i", chosen="c", rejected="r")
        d = rec.to_dict()
        assert d["chosen"] == "c"
        assert d["rejected"] == "r"

    def test_from_dict(self):
        d = {"instruction": "i", "chosen": "c", "rejected": "r", "task": "", "domain": "CLOUD", "difficulty": "INTERMEDIATE", "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = DPORecord.from_dict(d)
        assert rec.chosen == "c"
        assert rec.rejected == "r"


class TestORPORecord:
    def test_create(self):
        rec = ORPORecord(instruction="i", chosen="c", rejected="r", chosen_score=0.9, rejected_score=0.2)
        assert rec.chosen_score == 0.9
        assert rec.rejected_score == 0.2

    def test_to_dict(self):
        rec = ORPORecord(instruction="i", chosen="c", rejected="r")
        d = rec.to_dict()
        assert d["chosen_score"] == 1.0
        assert d["rejected_score"] == 0.0

    def test_from_dict(self):
        d = {"instruction": "i", "chosen": "c", "rejected": "r", "chosen_score": 0.8, "rejected_score": 0.3, "task": "", "domain": "", "difficulty": "INTERMEDIATE", "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = ORPORecord.from_dict(d)
        assert rec.chosen_score == 0.8
        assert rec.rejected_score == 0.3


class TestKTORecord:
    def test_create(self):
        rec = KTORecord(instruction="i", response="r", label="undesirable")
        assert rec.label == "undesirable"

    def test_to_dict(self):
        rec = KTORecord(instruction="i", response="r", label="desirable")
        d = rec.to_dict()
        assert d["label"] == "desirable"

    def test_from_dict(self):
        d = {"instruction": "i", "response": "r", "label": "undesirable", "task": "", "domain": "", "difficulty": "INTERMEDIATE", "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = KTORecord.from_dict(d)
        assert rec.label == "undesirable"


class TestGRPORecord:
    def test_create(self):
        rec = GRPORecord(instruction="i", completions=["a", "b"], rewards=[1.0, 0.5], advantages=[0.5, -0.5])
        assert len(rec.completions) == 2
        assert rec.rewards == [1.0, 0.5]

    def test_to_dict(self):
        rec = GRPORecord(instruction="i", completions=["x"], rewards=[0.8], advantages=[0.0])
        d = rec.to_dict()
        assert d["completions"] == ["x"]
        assert d["rewards"] == [0.8]

    def test_from_dict(self):
        d = {"instruction": "i", "completions": ["a", "b"], "rewards": [1.0, 0.0], "advantages": [0.5, -0.5], "task": "", "domain": "", "difficulty": "INTERMEDIATE", "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = GRPORecord.from_dict(d)
        assert rec.completions == ["a", "b"]
        assert rec.advantages == [0.5, -0.5]


class TestRLVRRecord:
    def test_create(self):
        rec = RLVRRecord(instruction="i", reasoning_steps=["s1", "s2"], final_answer="ans", reward=0.9, verifier_score=0.8)
        assert len(rec.reasoning_steps) == 2
        assert rec.final_answer == "ans"

    def test_to_dict(self):
        rec = RLVRRecord(instruction="i", reasoning_steps=["s1"], final_answer="ans")
        d = rec.to_dict()
        assert d["reasoning_steps"] == ["s1"]
        assert d["final_answer"] == "ans"

    def test_from_dict(self):
        d = {"instruction": "i", "reasoning_steps": ["s1", "s2"], "final_answer": "ans", "reward": 0.9, "verifier_score": 0.8, "task": "", "domain": "", "difficulty": "INTERMEDIATE", "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = RLVRRecord.from_dict(d)
        assert rec.reward == 0.9
        assert rec.verifier_score == 0.8


class TestEvaluationRecord:
    def test_create(self):
        rec = EvaluationRecord(instruction="i", input="in", reference_output="exp", category="reasoning", metrics=["exact_match", "f1"])
        assert rec.category == "reasoning"
        assert "f1" in rec.metrics

    def test_to_dict(self):
        rec = EvaluationRecord(instruction="i", reference_output="exp")
        d = rec.to_dict()
        assert d["reference_output"] == "exp"

    def test_from_dict(self):
        d = {"instruction": "i", "input": "", "reference_output": "exp", "task": "", "domain": "", "difficulty": "INTERMEDIATE", "category": "reasoning", "metrics": ["exact_match"], "quality_score": 1.0, "curriculum_level": 0, "metadata": {}}
        rec = EvaluationRecord.from_dict(d)
        assert rec.reference_output == "exp"
        assert rec.category == "reasoning"


# ========== Test Streaming ==========

class TestStreaming:
    def test_write_and_read_jsonl(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        records = [SFTRecord(instruction=f"test_{i}") for i in range(5)]
        count = write_jsonl(path, (r for r in records))
        assert count == 5
        assert os.path.exists(path)

    def test_count_jsonl(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        with open(path, "w") as f:
            for i in range(10):
                f.write(json.dumps({"id": str(i)}) + "\n")
        assert count_jsonl(path) == 10

    def test_peek_jsonl(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        with open(path, "w") as f:
            for i in range(10):
                f.write(json.dumps({"id": str(i), "val": i}) + "\n")
        peeked = peek_jsonl(path, n=3)
        assert len(peeked) == 3
        assert peeked[0]["id"] == "0"

    def test_peek_more_than_available(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        with open(path, "w") as f:
            for i in range(2):
                f.write(json.dumps({"id": str(i)}) + "\n")
        peeked = peek_jsonl(path, n=10)
        assert len(peeked) == 2

    def test_stream_records(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        with open(path, "w") as f:
            for i in range(3):
                f.write(json.dumps(SFTRecord(instruction=f"t{i}").to_dict()) + "\n")
        records = list(stream_records(path, SFTRecord))
        assert len(records) == 3
        assert all(isinstance(r, SFTRecord) for r in records)

    def test_chunked(self):
        items = list(range(10))
        chunks = list(chunked((x for x in items), size=3))
        assert len(chunks) == 4
        assert chunks[0] == [0, 1, 2]
        assert chunks[-1] == [9]

    def test_write_empty(self, temp_dir):
        path = os.path.join(temp_dir, "empty.jsonl")
        count = write_jsonl(path, (r for r in []))
        assert count == 0

    def test_read_jsonl_skip_empty_lines(self, temp_dir):
        path = os.path.join(temp_dir, "test.jsonl")
        with open(path, "w") as f:
            f.write('{"a": 1}\n\n{"a": 2}\n\n')
        data = list(read_jsonl(path))
        assert len(data) == 2

    def test_flush_interval(self, temp_dir):
        path = os.path.join(temp_dir, "flush.jsonl")
        records = [SFTRecord(instruction=f"r{i}") for i in range(5)]
        count = write_jsonl(path, (r for r in records), flush_interval=2)
        assert count == 5

    def test_chunked_empty(self):
        chunks = list(chunked((x for x in []), size=5))
        assert len(chunks) == 0


# ========== Test Checkpoint ==========

class TestCheckpoint:
    def test_create(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        assert cs.get_total_records() == 0
        assert cs.get_total_workflows() == 0

    def test_mark_workflow_done(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        cs.mark_workflow_done("wf1", 5)
        assert cs.is_workflow_done("wf1")
        assert not cs.is_workflow_done("wf2")
        assert cs.get_total_workflows() == 1
        assert cs.get_total_records() == 5

    def test_multiple_workflows(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        cs.mark_workflow_done("wf1", 10)
        cs.mark_workflow_done("wf2", 20)
        cs.mark_workflow_done("wf3", 30)
        assert cs.get_total_workflows() == 3
        assert cs.get_total_records() == 60

    def test_hash_tracking(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        assert not cs.is_hash_seen("abc123")
        cs.record_hash("abc123", "rec1")
        assert cs.is_hash_seen("abc123")
        cs.record_hash("abc123", "rec1_dup")
        assert cs.is_hash_seen("abc123")

    def test_resume_restores_state(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs1 = CheckpointState(db_path=path)
        cs1.mark_workflow_done("wf1", 5)
        cs1.record_hash("h1", "r1")
        ckpt_close(path)
        cs2 = CheckpointState(db_path=path)
        assert cs2.is_workflow_done("wf1")
        assert cs2.is_hash_seen("h1")
        assert cs2.get_total_records() == 5

    def test_clear(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        cs.mark_workflow_done("wf1", 5)
        cs.record_hash("h1", "r1")
        cs.clear()
        assert not cs.is_workflow_done("wf1")
        assert not cs.is_hash_seen("h1")
        assert cs.get_total_records() == 0

    def test_in_memory(self):
        cs = CheckpointState(db_path=":memory:")
        cs.mark_workflow_done("wf1", 100)
        assert cs.get_total_records() == 100
        assert cs.is_workflow_done("wf1")

    def test_close_connection(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        cs.mark_workflow_done("wf1", 1)
        ckpt_close(path)
        cs2 = CheckpointState(db_path=path)
        assert cs2.is_workflow_done("wf1")

    def test_close_all(self, temp_dir):
        path1 = os.path.join(temp_dir, "ckpt1.db")
        path2 = os.path.join(temp_dir, "ckpt2.db")
        cs1 = CheckpointState(db_path=path1)
        cs2 = CheckpointState(db_path=path2)
        cs1.mark_workflow_done("wf1", 1)
        cs2.mark_workflow_done("wf2", 2)
        ckpt_close()
        assert CheckpointState(db_path=path1).is_workflow_done("wf1")
        assert CheckpointState(db_path=path2).is_workflow_done("wf2")

    def test_record_count_after_resume(self, temp_dir):
        path = os.path.join(temp_dir, "ckpt.db")
        cs = CheckpointState(db_path=path)
        cs.mark_workflow_done("wf1", 10)
        cs.mark_workflow_done("wf2", 20)
        ckpt_close(path)
        cs2 = CheckpointState(db_path=path)
        cs2.mark_workflow_done("wf3", 30)
        assert cs2.get_total_records() == 60
        assert cs2.get_total_workflows() == 3


# ========== Test Quality ==========

class TestQuality:
    def test_accept_above_threshold(self):
        qf = QualityFilter(threshold=0.5)
        rec = SFTRecord(instruction="valid instruction here", output="valid output", quality_score=0.8)
        assert qf.accept(rec)

    def test_reject_below_threshold(self):
        qf = QualityFilter(threshold=0.5)
        rec = SFTRecord(instruction="valid", output="valid", quality_score=0.2)
        assert not qf.accept(rec)

    def test_reject_short_instruction(self):
        qf = QualityFilter(min_instruction_len=10)
        rec = SFTRecord(instruction="short", output="output", quality_score=1.0)
        assert not qf.accept(rec)

    def test_accept_min_instruction_boundary(self):
        qf = QualityFilter(min_instruction_len=5)
        rec = SFTRecord(instruction="12345", output="output", quality_score=1.0)
        assert qf.accept(rec)

    def test_reject_long_instruction(self):
        qf = QualityFilter(max_instruction_len=10)
        rec = SFTRecord(instruction="a" * 20, output="output", quality_score=1.0)
        assert not qf.accept(rec)

    def test_reject_short_output(self):
        qf = QualityFilter(min_output_len=5)
        rec = SFTRecord(instruction="instruction", output="ab", quality_score=1.0)
        assert not qf.accept(rec)

    def test_dpo_output_check(self):
        qf = QualityFilter(min_output_len=1)
        rec = DPORecord(instruction="instruction", chosen="good response", rejected="bad response")
        assert qf.accept(rec)

    def test_scoring(self):
        qf = QualityFilter()
        rec = SFTRecord(instruction="short", quality_score=0.5)
        score = qf.score(rec)
        assert 0.0 <= score <= 1.0

    def test_custom_filter(self):
        qf = QualityFilter(custom_filters=[lambda r: r.domain != ""])
        rec = SFTRecord(instruction="test", output="test", domain="", quality_score=1.0)
        assert not qf.accept(rec)

    def test_custom_filter_passes(self):
        qf = QualityFilter(min_instruction_len=1, custom_filters=[lambda r: r.domain != ""])
        rec = SFTRecord(instruction="test instruction", output="test output", domain="CLOUD", quality_score=1.0)
        assert qf.accept(rec)


# ========== Test Curriculum ==========

class TestCurriculum:
    def test_get_level_beginner(self):
        cs = CurriculumScheduler()
        rec = SFTRecord(difficulty="BEGINNER")
        assert cs.get_level(rec) == 0

    def test_get_level_expert(self):
        cs = CurriculumScheduler()
        rec = SFTRecord(difficulty="EXPERT")
        assert cs.get_level(rec) == 3

    def test_accept_at_level(self):
        cs = CurriculumScheduler(initial_level=1)
        rec = SFTRecord(difficulty="INTERMEDIATE")
        assert cs.accept_level(cs.get_level(rec))

    def test_reject_above_level(self):
        cs = CurriculumScheduler(initial_level=0)
        rec = SFTRecord(difficulty="EXPERT")
        assert not cs.accept_level(cs.get_level(rec), max_gap=0)

    def test_advance(self):
        cs = CurriculumScheduler(initial_level=0)
        cs.advance()
        assert cs.current_level == 1

    def test_advance_past_max(self):
        cs = CurriculumScheduler(initial_level=3)
        cs.advance()
        assert cs.current_level == 3

    def test_disabled(self):
        cs = CurriculumScheduler(enabled=False)
        rec = SFTRecord(difficulty="EXPERT")
        assert cs.accept_level(cs.get_level(rec))

    def test_set_level(self):
        cs = CurriculumScheduler(initial_level=0)
        cs.set_level(2)
        assert cs.current_level == 2


# ========== Test Dedup ==========

class TestDedup:
    def test_not_duplicate_first_seen(self):
        d = Deduplicator()
        rec = SFTRecord(instruction="hello", output="world")
        assert not d.is_duplicate(rec)

    def test_duplicate_second_seen(self):
        d = Deduplicator()
        rec1 = SFTRecord(instruction="hello", output="world")
        rec2 = SFTRecord(instruction="hello", output="world")
        d.is_duplicate(rec1)
        assert d.is_duplicate(rec2)

    def test_not_duplicate_different(self):
        d = Deduplicator()
        r1 = SFTRecord(instruction="hello", output="world")
        r2 = SFTRecord(instruction="different", output="different")
        assert not d.is_duplicate(r1)
        assert not d.is_duplicate(r2)

    def test_disabled(self):
        d = Deduplicator(enabled=False)
        r1 = SFTRecord(instruction="same", output="same")
        r2 = SFTRecord(instruction="same", output="same")
        assert not d.is_duplicate(r1)
        assert not d.is_duplicate(r2)

    def test_total_unique(self):
        d = Deduplicator()
        d.is_duplicate(SFTRecord(instruction="a", output="1"))
        d.is_duplicate(SFTRecord(instruction="b", output="2"))
        d.is_duplicate(SFTRecord(instruction="a", output="1"))
        assert d.total_unique == 2

    def test_dpo_dedup(self):
        d = Deduplicator()
        r1 = DPORecord(instruction="hello", chosen="good", rejected="bad")
        r2 = DPORecord(instruction="hello", chosen="good", rejected="bad")
        assert not d.is_duplicate(r1)
        assert d.is_duplicate(r2)

    def test_custom_hash(self):
        d = Deduplicator(hash_func=lambda r: r.task)
        r1 = SFTRecord(instruction="a", output="b", task="same")
        r2 = SFTRecord(instruction="c", output="d", task="same")
        assert not d.is_duplicate(r1)
        assert d.is_duplicate(r2)


# ========== Test Balancing ==========

class TestBalancing:
    def test_accept_when_disabled(self):
        b = Balancer(enabled=False)
        rec = SFTRecord(domain="CLOUD", difficulty="INTERMEDIATE")
        assert b.accept(rec)

    def test_accept_within_limit(self):
        b = Balancer(enabled=True, target_per_class=3)
        for _ in range(3):
            rec = SFTRecord(domain="CLOUD", difficulty="BEGINNER")
            assert b.accept(rec)

    def test_reject_after_limit(self):
        b = Balancer(enabled=True, target_per_class=2)
        for _ in range(2):
            b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))
        assert not b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))

    def test_different_classes_separate_counts(self):
        b = Balancer(enabled=True, target_per_class=2)
        for _ in range(2):
            assert b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))
        assert b.accept(SFTRecord(domain="AWS", difficulty="BEGINNER"))

    def test_reset(self):
        b = Balancer(enabled=True, target_per_class=1)
        b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))
        b.reset()
        assert b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))

    def test_zero_target_means_unlimited(self):
        b = Balancer(enabled=True, target_per_class=0)
        for _ in range(100):
            assert b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))

    def test_custom_dimensions(self):
        b = Balancer(enabled=True, target_per_class=1, dimensions=["domain"])
        assert b.accept(SFTRecord(domain="CLOUD", difficulty="BEGINNER"))
        assert not b.accept(SFTRecord(domain="CLOUD", difficulty="EXPERT"))

    def test_unknown_dimension_fallsback(self):
        b = Balancer(enabled=True, target_per_class=5)
        rec = SFTRecord(domain="", difficulty="")
        assert b.accept(rec)


# ========== Test Plugins ==========

class TestPlugins:
    def test_transform_record(self):
        class UpperPlugin(Plugin):
            def on_record(self, record):
                record.instruction = record.instruction.upper()
                return record
        pm = PluginManager([UpperPlugin("upper")])
        rec = SFTRecord(instruction="hello")
        transformed = pm.transform(rec)
        assert transformed.instruction == "HELLO"

    def test_filter_reject(self):
        class RejectPlugin(Plugin):
            def filter(self, record):
                return False
        pm = PluginManager([RejectPlugin("rejector")])
        assert not pm.accept(SFTRecord())

    def test_filter_accept(self):
        class AcceptPlugin(Plugin):
            def filter(self, record):
                return record.quality_score > 0.5
        pm = PluginManager([AcceptPlugin("acceptor")])
        assert pm.accept(SFTRecord(quality_score=1.0))
        assert not pm.accept(SFTRecord(quality_score=0.0))

    def test_register_dynamically(self):
        pm = PluginManager()
        assert len(pm.plugins) == 0
        pm.register(Plugin("dynamic"))
        assert len(pm.plugins) == 1

    def test_batch_callbacks(self):
        calls = []
        class CallbackPlugin(Plugin):
            def on_batch_start(self):
                calls.append("start")
            def on_batch_end(self, count):
                calls.append(("end", count))
            def on_build_complete(self, total):
                calls.append(("complete", total))
        pm = PluginManager([CallbackPlugin("cb")])
        pm.on_batch_start()
        pm.on_batch_end(10)
        pm.on_build_complete(100)
        assert calls == ["start", ("end", 10), ("complete", 100)]

    def test_chained_transforms(self):
        class PrefixPlugin(Plugin):
            def on_record(self, record):
                record.instruction = "prefix_" + record.instruction
                return record
        class SuffixPlugin(Plugin):
            def on_record(self, record):
                record.instruction = record.instruction + "_suffix"
                return record
        pm = PluginManager([PrefixPlugin("pre"), SuffixPlugin("suf")])
        rec = pm.transform(SFTRecord(instruction="test"))
        assert rec.instruction == "prefix_test_suffix"

    def test_chained_filters(self):
        pm = PluginManager([
            type("F1", (Plugin,), {"__init__": lambda self: Plugin.__init__(self, "f1"), "filter": lambda self, r: r.quality_score > 0.5})(),
            type("F2", (Plugin,), {"__init__": lambda self: Plugin.__init__(self, "f2"), "filter": lambda self, r: r.domain == "CLOUD"})(),
        ])
        assert pm.accept(SFTRecord(quality_score=0.8, domain="CLOUD"))
        assert not pm.accept(SFTRecord(quality_score=0.8, domain="AWS"))
        assert not pm.accept(SFTRecord(quality_score=0.3, domain="CLOUD"))


# ========== Test Builder Base ==========

class TestBuilderBase:
    def test_config_defaults(self):
        c = BuilderConfig()
        assert c.output == "dataset.jsonl"
        assert c.quality_threshold == 0.5
        assert c.curriculum is True
        assert c.deduplication is True

    def test_config_custom(self):
        c = BuilderConfig(output="out.jsonl", quality_threshold=0.8, deduplication=False)
        assert c.output == "out.jsonl"
        assert c.quality_threshold == 0.8
        assert c.deduplication is False

    def test_builder_base_abstract(self):
        with pytest.raises(TypeError):
            DatasetBuilder(BuilderConfig())

    def test_builder_stats_empty(self, temp_dir):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                return iter([])
            @property
            def record_type(self):
                return SFTRecord
        cfg = BuilderConfig(checkpoint_dir=os.path.join(temp_dir, "ckpt"))
        builder = TestBuilder(cfg)
        stats = builder.get_stats()
        assert stats["emitted"] == 0
        assert stats["filtered_by_quality"] == 0
        assert stats["deduplicated"] == 0

    def test_builder_build_empty_workflows(self, temp_dir):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                return iter([])
            @property
            def record_type(self):
                return SFTRecord
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = TestBuilder(cfg)
        count = builder.build_to_file(iter([]))
        assert count == 0

    def test_builder_basic_build(self, temp_dir, sample_workflow):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                yield SFTRecord(instruction=wf.metadata.name, output="test")
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = TestBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(5)))
        assert count == 5

    def test_builder_max_records(self, temp_dir, sample_workflow):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                for i in range(5):
                    yield SFTRecord(instruction=wf.id + str(i), output="test")
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), max_records=3, deduplication=False)
        builder = TestBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(10)))
        assert count == 3

    def test_builder_with_checkpoint(self, temp_dir):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                yield SFTRecord(instruction=wf.id, output="test output")
        ckpt_dir = os.path.join(temp_dir, "ckpt")
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), checkpoint_dir=ckpt_dir, resume=True, deduplication=False)
        builder = TestBuilder(cfg)
        wf1 = Workflow(); wf1.metadata.domain = "CLOUD"
        wf2 = Workflow(); wf2.metadata.domain = "CLOUD"
        wf3 = Workflow(); wf3.metadata.domain = "CLOUD"
        count = builder.build_to_file(iter([wf1, wf2, wf3]))
        assert count == 3
        assert builder.checkpoint is not None
        assert builder.checkpoint.get_total_workflows() == 3

    def test_builder_resume_skips_done(self, temp_dir):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                yield SFTRecord(instruction=wf.id, output="test output")
        ckpt_dir = os.path.join(temp_dir, "ckpt")
        wf1 = Workflow(); wf1.metadata.domain = "CLOUD"
        wf2 = Workflow(); wf2.metadata.domain = "CLOUD"
        wf3 = Workflow(); wf3.metadata.domain = "CLOUD"
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), checkpoint_dir=ckpt_dir, resume=True, deduplication=False)
        builder = TestBuilder(cfg)
        count1 = builder.build_to_file(iter([wf1, wf2]))
        cfg2 = BuilderConfig(output=os.path.join(temp_dir, "out2.jsonl"), checkpoint_dir=ckpt_dir, resume=True, deduplication=False)
        builder2 = TestBuilder(cfg2)
        count2 = builder2.build_to_file(iter([wf1, wf2, wf3]))
        assert count2 == 1

    def test_builder_quality_filter(self, temp_dir, sample_workflow):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                yield SFTRecord(instruction="test instruction", output="test output", quality_score=0.3)
                yield SFTRecord(instruction="test2 instruction", output="test2 output", quality_score=0.9)
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), quality_threshold=0.5, deduplication=False)
        builder = TestBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(1)))
        assert count == 1
        assert builder.get_stats()["filtered_by_quality"] == 1

    def test_builder_dedup(self, temp_dir, sample_workflow):
        class TestBuilder(DatasetBuilder):
            def workflow_to_records(self, wf):
                yield SFTRecord(instruction="this is a long enough instruction", output="same output text")
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=True)
        builder = TestBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 1
        assert builder.get_stats()["deduplicated"] == 2


# ========== Test SFT Builder ==========

class TestSFTDatasetBuilder:
    def test_create(self):
        builder = SFTDatasetBuilder(BuilderConfig())
        assert builder.record_type == SFTRecord

    def test_build_single_workflow(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(1)))
        assert count == 3

    def test_build_multiple_workflows(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = SFTDatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(5)))
        assert count == 15

    def test_records_have_instruction(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.instruction for r in records)

    def test_records_have_domain(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.domain == "CLOUD" for r in records)

    def test_records_have_difficulty(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.difficulty == "INTERMEDIATE" for r in records)

    def test_records_have_metadata(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all("workflow_id" in r.metadata for r in records)
        assert all("node_type" in r.metadata for r in records)

    def test_each_node_yields_record(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        node_types = {r.metadata["node_type"] for r in records}
        assert "TASK" in node_types
        assert "LLM_CALL" in node_types
        assert "SCRIPT" in node_types

    def test_quality_filtering(self, temp_dir, sample_workflow):
        sample_workflow.metadata.complexity_score = 0.1
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), quality_threshold=0.5)
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.quality_score >= 0.5

    def test_dedup_deduplicates(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=True)
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(2))))
        assert len(records) == 3

    def test_stats_populated(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(3))))
        stats = builder.get_stats()
        assert stats["emitted"] == 9

    def test_curriculum_accepts_all_default(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), curriculum=True)
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert len(records) == 3

    def test_writes_to_file(self, temp_dir, sample_workflow):
        out = os.path.join(temp_dir, "sft.jsonl")
        cfg = BuilderConfig(output=out, deduplication=False)
        builder = SFTDatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 9
        assert os.path.exists(out)

    def test_max_records(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), max_records=2)
        builder = SFTDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(10))))
        assert len(records) == 2


# ========== Test DPO Builder ==========

class TestDPODatasetBuilder:
    def test_create(self):
        builder = DPODatasetBuilder(BuilderConfig())
        assert builder.record_type == DPORecord

    def test_build_returns_dpo_records(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, DPORecord) for r in records)

    def test_chosen_not_equal_rejected(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.chosen != r.rejected

    def test_chosen_is_meaningful(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.chosen) > 0

    def test_rejected_indicates_failure(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert any(kw in r.rejected.lower() for kw in ["error", "fail", "timeout", "invalid", "denied"])

    def test_has_instruction(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.instruction for r in records)

    def test_node_type_in_metadata(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all("node_type" in r.metadata for r in records)

    def test_build_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = DPODatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 9

    def test_quality_score_set(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.quality_score > 0 for r in records)

    def test_domain_inherited(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = DPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.domain == "CLOUD" for r in records)


# ========== Test ORPO Builder ==========

class TestORPODatasetBuilder:
    def test_create(self):
        builder = ORPODatasetBuilder(BuilderConfig())
        assert builder.record_type == ORPORecord

    def test_build_returns_orpo(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = ORPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, ORPORecord) for r in records)

    def test_scores_different(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = ORPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.chosen_score > r.rejected_score

    def test_chosen_has_higher_score(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = ORPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.chosen_score > 0.5

    def test_scores_in_range(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = ORPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert 0.0 <= r.chosen_score <= 1.0
            assert 0.0 <= r.rejected_score <= 1.0

    def test_chosen_rejected_different(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = ORPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.chosen != r.rejected

    def test_output_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = ORPODatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(4)))
        assert count == 12


# ========== Test KTO Builder ==========

class TestKTODatasetBuilder:
    def test_create(self):
        builder = KTODatasetBuilder(BuilderConfig())
        assert builder.record_type == KTORecord

    def test_build_returns_kto(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = KTODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, KTORecord) for r in records)

    def test_has_label(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = KTODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(r.label in ("desirable", "undesirable") for r in records)

    def test_output_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False, quality_threshold=0.0)
        builder = KTODatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 9

    def test_quality_score_reflects_label(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = KTODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(5))))
        for r in records:
            if r.label == "desirable":
                assert r.quality_score >= 0.5
            else:
                assert r.quality_score <= 0.5

    def test_label_in_metadata(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = KTODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all("label" in r.metadata for r in records)


# ========== Test GRPO Builder ==========

class TestGRPODatasetBuilder:
    def test_create(self):
        builder = GRPODatasetBuilder(BuilderConfig())
        assert builder.record_type == GRPORecord

    def test_build_returns_grpo(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = GRPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, GRPORecord) for r in records)

    def test_has_completions_and_rewards(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = GRPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.completions) >= 1
            assert len(r.rewards) == len(r.completions)

    def test_advantages_normalized(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = GRPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            if len(r.advantages) > 1:
                assert abs(sum(r.advantages)) < 0.01

    def test_output_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = GRPODatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 3

    def test_rewards_in_range(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = GRPODatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(2))))
        for r in records:
            for rev in r.rewards:
                assert 0.0 <= rev <= 1.0


# ========== Test RLVR Builder ==========

class TestRLVRDatasetBuilder:
    def test_create(self):
        builder = RLVRDatasetBuilder(BuilderConfig())
        assert builder.record_type == RLVRRecord

    def test_build_returns_rlvr(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = RLVRDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, RLVRRecord) for r in records)

    def test_has_reasoning_steps(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = RLVRDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.reasoning_steps) > 0

    def test_has_final_answer(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = RLVRDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.final_answer) > 0

    def test_scores_in_range(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = RLVRDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(3))))
        for r in records:
            assert 0.0 <= r.reward <= 1.0
            assert 0.0 <= r.verifier_score <= 1.0

    def test_output_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = RLVRDatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 3

    def test_steps_from_topological_sort(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = RLVRDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.reasoning_steps) <= 6


# ========== Test Evaluation Builder ==========

class TestEvaluationDatasetBuilder:
    def test_create(self):
        builder = EvaluationDatasetBuilder(BuilderConfig())
        assert builder.record_type == EvaluationRecord

    def test_build_returns_eval(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        assert all(isinstance(r, EvaluationRecord) for r in records)

    def test_has_reference_output(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.reference_output) > 0

    def test_category_inferred(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert r.category in ("reasoning", "generation", "tool_use", "planning", "multi_step")

    def test_has_metrics(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert len(r.metrics) > 0
            assert "exact_match" in r.metrics

    def test_output_count(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = EvaluationDatasetBuilder(cfg)
        count = builder.build_to_file((sample_workflow for _ in range(3)))
        assert count == 3

    def test_metadata_has_workflow_info(self, temp_dir, sample_workflow):
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"))
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((sample_workflow for _ in range(1))))
        for r in records:
            assert "num_nodes" in r.metadata
            assert r.metadata["num_nodes"] == 3

    def test_category_changes_with_node_types(self, temp_dir):
        wf = Workflow()
        wf.metadata.name = "database workflow"
        wf.metadata.description = "A long enough description for database query workflow"
        wf.metadata.domain = "CLOUD"
        n1 = Node(id="n1", node_type=NodeType.DATABASE, name="query database", description="Execute database query on cloud instance")
        wf.add_node(n1)
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((wf for _ in range(1))))
        assert records[0].category == "tool_use"

    def test_generation_category(self, temp_dir):
        wf = Workflow()
        wf.metadata.name = "generation workflow"
        wf.metadata.description = "A long enough description for LLM generation task"
        wf.metadata.domain = "CLOUD"
        n1 = Node(id="n1", node_type=NodeType.LLM_CALL, name="generate text", llm_prompt="write a long response")
        wf.add_node(n1)
        cfg = BuilderConfig(output=os.path.join(temp_dir, "out.jsonl"), deduplication=False)
        builder = EvaluationDatasetBuilder(cfg)
        records = list(builder.build((wf for _ in range(1))))
        assert records[0].category == "generation"


# ========== Test CLIV21 Commands ==========

class TestCLIV21Commands:
    def test_build_sft_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-sft", "-n", "5", "-o", "test.jsonl"])
        assert args.command == "build-sft"
        assert args.num_workflows == 5
        assert args.output == "test.jsonl"

    def test_build_dpo_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-dpo", "-n", "10", "-o", "dpo.jsonl", "--quality-threshold", "0.7"])
        assert args.command == "build-dpo"
        assert args.num_workflows == 10
        assert args.quality_threshold == 0.7

    def test_build_orpo_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-orpo", "--resume", "--no-curriculum"])
        assert args.command == "build-orpo"
        assert args.resume is True
        assert args.curriculum is False

    def test_build_kto_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-kto", "--balancing", "--target-per-class", "100"])
        assert args.command == "build-kto"
        assert args.balancing is True
        assert args.target_per_class == 100

    def test_build_grpo_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-grpo", "--checkpoint-dir", "my_ckpt", "--no-dedup"])
        assert args.command == "build-grpo"
        assert args.checkpoint_dir == "my_ckpt"
        assert args.deduplication is False

    def test_build_rlvr_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-rlvr"])
        assert args.command == "build-rlvr"

    def test_build_eval_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-eval", "--max-records", "500"])
        assert args.command == "build-eval"
        assert args.max_records == 500

    def test_build_sft_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-sft"])
        assert args.num_workflows == 100
        assert args.quality_threshold == 0.5
        assert args.curriculum is True
        assert args.deduplication is True
        assert args.balancing is False
        assert args.resume is False

    def test_build_dpo_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-dpo"])
        assert args.output == "dpo.jsonl"

    def test_build_orpo_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-orpo"])
        assert args.output == "orpo.jsonl"

    def test_build_kto_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-kto"])
        assert args.output == "kto.jsonl"

    def test_build_grpo_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-grpo"])
        assert args.output == "grpo.jsonl"

    def test_build_rlvr_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-rlvr"])
        assert args.output == "rlvr.jsonl"

    def test_build_eval_defaults(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["build-eval"])
        assert args.output == "eval.jsonl"
