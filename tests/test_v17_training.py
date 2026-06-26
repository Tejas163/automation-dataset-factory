import json
import os
import sys
import tempfile
import shutil
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata
from automation_dataset_factory.factory.training.tokenizer import TrainingTokenizer, TokenizerReport
from automation_dataset_factory.factory.training.validation import (
    TrainingValidator,
    TrainingValidationResult,
    TrainingValidationError,
)
from automation_dataset_factory.factory.training.statistics import (
    TrainingStatistics,
    SUPPORTED_SEQUENCE_LENGTHS,
)
from automation_dataset_factory.factory.training.sequence_builder import (
    SequenceBuilder,
    TrainingSequence,
)
from automation_dataset_factory.factory.training.packing import (
    SequencePacker,
    FixedLengthPacker,
    PackedSequence,
)
from automation_dataset_factory.factory.training.curriculum import (
    CurriculumPlanner,
    CurriculumStage,
    CurriculumSchedule,
    DIFFICULTY_ORDER,
)
from automation_dataset_factory.factory.training.sampling import (
    Sampler,
    StratifiedSampler,
    ReservoirSampler,
    create_sampler,
)
from automation_dataset_factory.factory.training.mixture import (
    DatasetMixture,
    MixtureComponent,
    DomainMixture,
)
from automation_dataset_factory.factory.training.dataset_builder import (
    DatasetBuilder,
    DatasetBuilderConfig,
    BuilderProgress,
)
from automation_dataset_factory.factory.training.exporter import (
    TrainingExporter,
    ExportResult,
    SplitInfo,
)
from automation_dataset_factory.factory.training.configs import (
    ConfigGenerator,
    TrainingConfig,
)


def _make_record(
    record_id: str = "test-001",
    instruction: str = "Write a Python function to list all EC2 instances in AWS.",
    output: str = "def list_ec2_instances(region='us-east-1'):\n    import boto3\n    ec2 = boto3.client('ec2', region_name=region)\n    return ec2.describe_instances()",
    difficulty: str = "INTERMEDIATE",
    domain: str = "devops",
    task: str = "aws_ec2_list",
    backend: str = "cloudslang",
    task_family: str = "cloud_compute",
    input_text: str = "",
) -> SFTRecord:
    return SFTRecord(
        id=record_id,
        task=task,
        difficulty=difficulty,
        domain=domain,
        instruction=instruction,
        input=input_text,
        output=output,
        metadata=SFTMetadata(
            backend=backend,
            workflow_id=f"wf-{record_id}",
            complexity=0.5,
            strategy="direct",
            template="function",
            curriculum_level=difficulty,
            execution_validated=True,
            generation_seed=42,
            quality_score=0.95,
            task_family=task_family,
            domains=[domain],
        ),
    )


def _make_short_record(record_id: str = "bad-001") -> SFTRecord:
    return SFTRecord(
        id=record_id,
        task="test",
        difficulty="INVALID",
        domain="",
        instruction="hi",
        output="ok",
        metadata=SFTMetadata(backend="", task_family=""),
    )


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TestTrainingTokenizer:
    def test_create_tokenizer(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        assert tok.model_name_or_path == "microsoft/phi-2"
        assert tok.max_length > 0

    def test_encode_decode(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        ids = tok.encode("Hello world")
        assert isinstance(ids, list)
        assert len(ids) > 0
        decoded = tok.decode(ids)
        assert isinstance(decoded, str)

    def test_count_tokens(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        count = tok.count_tokens("Hello world")
        assert count > 0

    def test_special_tokens(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        st = tok.special_tokens
        assert isinstance(st, dict)

    def test_chat_template(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = tok.apply_chat_template(messages)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_encode_chat(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        messages = [
            {"role": "user", "content": "What is AWS?"},
            {"role": "assistant", "content": "Amazon Web Services"},
        ]
        encoded = tok.encode_chat(messages)
        assert "input_ids" in encoded
        assert "attention_mask" in encoded
        assert len(encoded["input_ids"]) > 0

    def test_get_report(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        report = tok.get_report(texts_tokenized=100, total_tokens=5000)
        assert report.total_texts == 100
        assert report.total_tokens == 5000
        assert report.avg_tokens_per_text == 50.0
        assert report.model_name == "microsoft/phi-2"

    def test_tokenizer_report_to_dict(self):
        report = TokenizerReport(
            model_name="test-model",
            vocab_size=1000,
            total_texts=50,
            total_tokens=500,
            avg_tokens_per_text=10.0,
        )
        d = report.to_dict()
        assert d["model_name"] == "test-model"
        assert d["vocab_size"] == 1000

    def test_tokenizer_report_to_markdown(self):
        report = TokenizerReport(model_name="test", total_texts=10, total_tokens=100)
        md = report.to_markdown()
        assert "# Tokenizer Report" in md
        assert "test" in md

    def test_tokenizer_report_save(self):
        report = TokenizerReport(model_name="test", total_texts=10, total_tokens=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.md")
            report.save(path)
            assert os.path.exists(path)

    def test_tokenizer_report_save_json(self):
        report = TokenizerReport(model_name="test", total_texts=10, total_tokens=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save_json(path)
            assert os.path.exists(path)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestTrainingValidator:
    def test_validate_valid_record(self):
        v = TrainingValidator()
        record = _make_record()
        is_valid, errors = v.validate_record(record)
        assert is_valid
        assert len(errors) == 0

    def test_validate_invalid_record(self):
        v = TrainingValidator()
        record = _make_short_record()
        is_valid, errors = v.validate_record(record)
        assert not is_valid
        assert len(errors) > 0

    def test_duplicate_detection(self):
        v = TrainingValidator()
        r1 = _make_record(record_id="a")
        r2 = _make_record(record_id="b")
        assert not v.is_duplicate(r1)
        assert v.is_duplicate(r2)

    def test_not_duplicate_different_content(self):
        v = TrainingValidator()
        r1 = _make_record(record_id="a", instruction="Do X", output="Result X")
        r2 = _make_record(record_id="b", instruction="Do Y", output="Result Y")
        assert not v.is_duplicate(r1)
        assert not v.is_duplicate(r2)

    def test_validate_stream(self):
        v = TrainingValidator()
        records = [
            _make_record(record_id="good-1"),
            _make_short_record(record_id="bad-1"),
            _make_record(record_id="good-2"),
        ]
        results = list(v.validate_stream(iter(records)))
        assert len(results) == 3
        passed = [r for r in results if r[1]]
        failed = [r for r in results if not r[1]]
        assert len(passed) == 1
        assert len(failed) == 2

    def test_validate_stream_duplicates(self):
        v = TrainingValidator()
        records = [
            _make_record(record_id="a"),
            _make_record(record_id="b"),
            _make_record(record_id="c"),
        ]
        results = list(v.validate_stream(iter(records)))
        passed = [r for r in results if r[1]]
        assert len(passed) == 1
        assert len(results) == 3

    def test_get_result(self):
        v = TrainingValidator()
        record = _make_record()
        v.validate_record(record)
        v.is_duplicate(record)
        result = v.get_result()
        assert isinstance(result, TrainingValidationResult)

    def test_reset(self):
        v = TrainingValidator()
        r1 = _make_record(record_id="a")
        r2 = _make_record(record_id="b")
        v.is_duplicate(r1)
        assert v.is_duplicate(r2)
        v.reset()
        assert not v.is_duplicate(r2)

    def test_validation_error_dataclass(self):
        err = TrainingValidationError(record_id="r1", field="instruction", message="Too short")
        assert err.record_id == "r1"
        assert err.field == "instruction"

    def test_validation_result_merge(self):
        r1 = TrainingValidationResult(total=5, passed=4, failed=1)
        r2 = TrainingValidationResult(total=3, passed=2, failed=1)
        r1.merge(r2)
        assert r1.total == 8
        assert r1.passed == 6
        assert r1.failed == 2

    def test_validation_result_to_dict(self):
        r = TrainingValidationResult(total=10, passed=8, failed=2, duplicates_removed=1)
        d = r.to_dict()
        assert d["total"] == 10
        assert d["duplicates_removed"] == 1

    def test_validation_result_to_markdown(self):
        r = TrainingValidationResult(total=10, passed=8, failed=2)
        md = r.to_markdown()
        assert "Validation Results" in md


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

class TestTrainingStatistics:
    def test_empty_stats(self):
        s = TrainingStatistics()
        d = s.to_dict()
        assert d["total_records"] == 0
        assert d["total_tokens"] == 0

    def test_update_with_record(self):
        s = TrainingStatistics()
        record = _make_record()
        s.update(record, token_count=50, output_tokens=20)
        assert s.total_records == 1
        assert s.total_tokens == 50
        assert s.total_output_tokens == 20

    def test_domain_distribution(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a", domain="devops"), 10, 5)
        s.update(_make_record(record_id="b", domain="cloud"), 10, 5)
        assert s.domain_distribution == {"devops": 1, "cloud": 1}

    def test_task_family_distribution(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a", task_family="compute"), 10, 5)
        s.update(_make_record(record_id="b", task_family="network"), 10, 5)
        assert s.task_family_distribution == {"compute": 1, "network": 1}

    def test_backend_distribution(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a", backend="cloudslang"), 10, 5)
        s.update(_make_record(record_id="b", backend="terraform"), 10, 5)
        assert s.backend_distribution == {"cloudslang": 1, "terraform": 1}

    def test_difficulty_distribution(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a", difficulty="BEGINNER"), 10, 5)
        s.update(_make_record(record_id="b", difficulty="EXPERT"), 10, 5)
        assert s.difficulty_distribution == {"BEGINNER": 1, "EXPERT": 1}

    def test_token_buckets(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=100)
        assert s.token_buckets["0-256"] == 1

    def test_response_length_buckets(self):
        s = TrainingStatistics()
        record = _make_record(record_id="a")
        s.update(record, token_count=10)
        bucket_name = "100-200" if len(record.output) <= 200 else "200-500"
        assert s.response_length_buckets[bucket_name] == 1

    def test_finalize(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=100, output_tokens=40)
        s.update(_make_record(record_id="b"), token_count=200, output_tokens=80)
        d = s.to_dict()
        assert d["avg_total_tokens"] == 150.0
        assert d["avg_output_tokens"] == 60.0

    def test_max_min_tokens(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=50)
        s.update(_make_record(record_id="b"), token_count=200)
        d = s.to_dict()
        assert d["max_tokens"] == 200
        assert d["min_tokens"] == 50

    def test_markdown_output(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=100, output_tokens=40)
        md = s.to_markdown()
        assert "Training Statistics" in md
        assert "Domain Distribution" in md

    def test_save_report(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stats.md")
            s.save_report(path)
            assert os.path.exists(path)

    def test_save_json(self):
        s = TrainingStatistics()
        s.update(_make_record(record_id="a"), token_count=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stats.json")
            s.save_json(path)
            assert os.path.exists(path)
            with open(path) as f:
                data = json.load(f)
            assert data["total_records"] == 1

    def test_update_from_sequence(self):
        s = TrainingStatistics()
        s.update_from_sequence(input_ids_len=1024, labels_len=512, domain="devops", difficulty="INTERMEDIATE")
        assert s.total_records == 1
        assert s.total_tokens == 1024
        assert s.domain_distribution.get("devops") == 1
        assert s.sequence_length_distribution["1024"] == 1


# ---------------------------------------------------------------------------
# Sequence Builder
# ---------------------------------------------------------------------------

class TestSequenceBuilder:
    def test_build_chat(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, format="chat", max_length=1024)
        record = _make_record()
        seq = builder.build(record)
        assert seq is not None
        assert len(seq.input_ids) > 0
        assert len(seq.input_ids) == len(seq.attention_mask)
        assert len(seq.input_ids) == len(seq.labels)

    def test_build_instruction(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, format="instruction", max_length=1024)
        record = _make_record()
        seq = builder.build(record)
        assert seq is not None
        assert seq.record_id == "test-001"

    def test_build_text(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, format="text", max_length=1024)
        record = _make_record()
        seq = builder.build(record)
        assert seq is not None

    def test_build_stream(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, format="chat", max_length=1024)
        records = [_make_record(record_id=f"r{i}") for i in range(3)]
        sequences = list(builder.build_stream(iter(records)))
        assert len(sequences) == 3

    def test_labels_mask_output_only(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, format="instruction", max_length=2048)
        record = _make_record()
        seq = builder.build(record)
        assert seq is not None
        neg_count = sum(1 for l in seq.labels if l == -100)
        pos_count = sum(1 for l in seq.labels if l != -100)
        assert neg_count > 0
        assert pos_count > 0

    def test_sequence_to_dict(self):
        seq = TrainingSequence(
            input_ids=[1, 2, 3],
            attention_mask=[1, 1, 1],
            labels=[-100, 2, 3],
            record_id="r1",
            domain="devops",
        )
        d = seq.to_dict()
        assert d["input_ids"] == [1, 2, 3]
        assert d["length"] == 3

    def test_build_from_chat(self):
        tok = TrainingTokenizer(model_name_or_path="microsoft/phi-2")
        builder = SequenceBuilder(tok, max_length=1024)
        record = _make_record()
        messages = [
            {"role": "user", "content": record.instruction},
            {"role": "assistant", "content": record.output},
        ]
        seq = builder.build_from_chat(messages, record)
        assert seq is not None
        assert seq.domain == "devops"


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------

class TestSequencePacker:
    def _make_seq(self, length: int, rid: str = "r1", domain: str = "devops") -> TrainingSequence:
        return TrainingSequence(
            input_ids=list(range(length)),
            attention_mask=[1] * length,
            labels=list(range(length)),
            record_id=rid,
            domain=domain,
            length=length,
        )

    def test_pack_single(self):
        packer = SequencePacker(max_length=2048, pad_token_id=0, eos_token_id=50256)
        seq = self._make_seq(500)
        packed = list(packer.pack(iter([seq])))
        assert len(packed) == 1
        assert packed[0].sequence_length == 2048
        assert packed[0].num_sequences == 1

    def test_pack_multiple(self):
        packer = SequencePacker(max_length=2048, pad_token_id=0, eos_token_id=50256)
        seqs = [self._make_seq(200, rid=f"r{i}") for i in range(5)]
        packed = list(packer.pack(iter(seqs)))
        assert len(packed) >= 1
        total_input = sum(p.num_sequences for p in packed)
        assert total_input == 5

    def test_pack_fills_buffer(self):
        packer = SequencePacker(max_length=1024, pad_token_id=0, eos_token_id=50256)
        seqs = [self._make_seq(600, rid=f"r{i}") for i in range(4)]
        packed = list(packer.pack(iter(seqs)))
        assert len(packed) >= 2

    def test_padded_to_max_length(self):
        packer = SequencePacker(max_length=512, pad_token_id=0, eos_token_id=50256)
        seq = self._make_seq(50)
        packed = list(packer.pack(iter([seq])))
        assert len(packed[0].input_ids) == 512
        assert packed[0].attention_mask[:51] == [1] * 51
        assert packed[0].attention_mask[51:] == [0] * (512 - 51)

    def test_labels_include_eos(self):
        packer = SequencePacker(max_length=512, pad_token_id=0, eos_token_id=50256)
        seq = self._make_seq(50)
        packed = list(packer.pack(iter([seq])))
        assert packed[0].labels[50] == 50256

    def test_labels_mask_padding(self):
        packer = SequencePacker(max_length=512, pad_token_id=0, eos_token_id=50256)
        seq = self._make_seq(50)
        packed = list(packer.pack(iter([seq])))
        assert packed[0].labels[51:] == [-100] * (512 - 51)

    def test_record_ids(self):
        packer = SequencePacker(max_length=2048, pad_token_id=0, eos_token_id=50256)
        seqs = [self._make_seq(200, rid=f"r{i}") for i in range(3)]
        packed = list(packer.pack(iter(seqs)))[0]
        assert len(packed.record_ids) == 3

    def test_packed_sequence_to_dict(self):
        ps = PackedSequence(
            input_ids=[1, 2],
            attention_mask=[1, 1],
            labels=[-100, 2],
            sequence_length=2,
            num_sequences=1,
        )
        d = ps.to_dict()
        assert d["sequence_length"] == 2

    def test_pack_empty(self):
        packer = SequencePacker(max_length=512)
        packed = list(packer.pack(iter([])))
        assert len(packed) == 0


class TestFixedLengthPacker:
    def _make_seq(self, length: int, rid: str = "r1") -> TrainingSequence:
        return TrainingSequence(
            input_ids=list(range(length)),
            attention_mask=[1] * length,
            labels=list(range(length)),
            record_id=rid,
            length=length,
        )

    def test_fixed_length(self):
        packer = FixedLengthPacker(max_length=1024)
        seq = self._make_seq(500)
        packed = packer.pack(seq)
        assert packed.sequence_length == 1024
        assert len(packed.input_ids) == 1024
        assert packed.num_sequences == 1

    def test_truncation(self):
        packer = FixedLengthPacker(max_length=128)
        seq = self._make_seq(500)
        packed = packer.pack(seq)
        assert len(packed.input_ids) == 128


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------

class TestCurriculumPlanner:
    def test_build_default_stages(self):
        cp = CurriculumPlanner()
        cp.build_default_stages(max_sequence_length=4096)
        assert len(cp.stages) > 0
        assert cp.stages[0].difficulty_levels == ["BEGINNER"]

    def test_build_difficulty_stages(self):
        cp = CurriculumPlanner()
        cp.build_difficulty_stages()
        assert len(cp.stages) == 4
        assert cp.stages[0].name == "difficulty_beginner"
        assert cp.stages[3].name == "difficulty_expert"

    def test_build_domain_stages(self):
        cp = CurriculumPlanner()
        cp.build_domain_stages(["devops", "cloud", "rpa"])
        assert len(cp.stages) == 3

    def test_assign_record(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        record = _make_record(difficulty="BEGINNER")
        stage = cp.assign(record)
        assert stage is not None
        assert "BEGINNER" in stage.difficulty_levels

    def test_assign_expert(self):
        cp = CurriculumPlanner()
        cp.build_default_stages(max_sequence_length=8192)
        record = _make_record(difficulty="EXPERT")
        stage = cp.assign(record)
        assert stage is not None
        assert stage.sequence_length == 8192

    def test_get_stage(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        stage = cp.get_stage("stage_1")
        assert stage is not None
        assert stage.name == "stage_1"
        assert cp.get_stage("nonexistent") is None

    def test_get_sequence_length(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        record = _make_record(difficulty="BEGINNER")
        length = cp.get_sequence_length(record)
        assert length > 0

    def test_stage_count(self):
        cp = CurriculumPlanner()
        assert cp.stage_count == 0
        cp.build_default_stages()
        assert cp.stage_count > 0

    def test_add_stage(self):
        cp = CurriculumPlanner()
        stage = CurriculumStage(name="custom", difficulty_levels=["EXPERT"], sequence_length=8192)
        cp.add_stage(stage)
        assert cp.stage_count == 1
        assert cp.stages[0].order == 1

    def test_clear(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        cp.clear()
        assert cp.stage_count == 0

    def test_get_schedule(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        schedule = cp.get_schedule()
        assert isinstance(schedule, CurriculumSchedule)
        assert len(schedule.stages) > 0

    def test_schedule_to_dict(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        schedule = cp.get_schedule()
        d = schedule.to_dict()
        assert len(d) > 0

    def test_schedule_to_markdown(self):
        cp = CurriculumPlanner()
        cp.build_default_stages()
        schedule = cp.get_schedule()
        md = schedule.to_markdown()
        assert "Curriculum Schedule" in md

    def test_split_by_stage(self):
        cp = CurriculumPlanner()
        cp.build_default_stages(max_sequence_length=8192)
        records = [
            (_make_record(record_id="a", difficulty="BEGINNER"), 100, 40),
            (_make_record(record_id="b", difficulty="EXPERT"), 500, 200),
            (_make_record(record_id="c", difficulty="INTERMEDIATE"), 200, 80),
        ]
        split = cp.split_by_stage(iter(records))
        assert len(split) > 0

    def test_assign_none_when_no_stages(self):
        cp = CurriculumPlanner()
        record = _make_record()
        assert cp.assign(record) is None


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

class TestSampler:
    def test_uniform(self):
        records = [_make_record(record_id=f"r{i}") for i in range(10)]
        sampler = Sampler(strategy="uniform")
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) == 10

    def test_temperature(self):
        records = [_make_record(record_id=f"r{i}") for i in range(100)]
        sampler = Sampler(strategy="temperature", temperature=2.0)
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) > 0

    def test_top_k(self):
        records = [_make_record(record_id=f"r{i}") for i in range(500)]
        sampler = Sampler(strategy="top_k", k=100)
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) >= 100

    def test_weighted(self):
        records = [
            _make_record(record_id="a", domain="devops"),
            _make_record(record_id="b", domain="cloud"),
        ]
        sampler = Sampler(strategy="weighted", weights={"devops": 1.0, "cloud": 0.0})
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) == 1

    def test_unknown_strategy(self):
        records = [_make_record(record_id="r1")]
        sampler = Sampler(strategy="unknown")
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) == 1

    def test_create_sampler(self):
        sampler = create_sampler(strategy="uniform")
        assert isinstance(sampler, Sampler)
        assert sampler.strategy == "uniform"


class TestStratifiedSampler:
    def test_sample(self):
        records = [
            _make_record(record_id="a", domain="devops"),
            _make_record(record_id="b", domain="cloud"),
        ]
        sampler = StratifiedSampler(domain_rates={"devops": 1.0, "cloud": 0.5})
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) >= 1

    def test_get_stats(self):
        records = [
            _make_record(record_id="a", domain="devops"),
            _make_record(record_id="b", domain="cloud"),
        ]
        sampler = StratifiedSampler(domain_rates={"devops": 1.0, "cloud": 0.5})
        list(sampler.sample(iter(records)))
        stats = sampler.get_stats()
        assert "devops" in stats


class TestReservoirSampler:
    def test_sample(self):
        records = [_make_record(record_id=f"r{i}") for i in range(100)]
        sampler = ReservoirSampler(k=10)
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) >= 10

    def test_small_set(self):
        records = [_make_record(record_id=f"r{i}") for i in range(5)]
        sampler = ReservoirSampler(k=10)
        sampled = list(sampler.sample(iter(records)))
        assert len(sampled) == 5


# ---------------------------------------------------------------------------
# Mixture
# ---------------------------------------------------------------------------

class TestDatasetMixture:
    def test_mixture(self):
        mix = DatasetMixture()
        mix.add_component("a", iter([_make_record(record_id=f"a{i}") for i in range(3)]), weight=1.0)
        mix.add_component("b", iter([_make_record(record_id=f"b{i}") for i in range(3)]), weight=1.0)
        results = list(mix.mixture())
        assert len(results) == 6

    def test_empty_mixture(self):
        mix = DatasetMixture()
        results = list(mix.mixture())
        assert len(results) == 0

    def test_proportional_mixture(self):
        mix = DatasetMixture()
        mix.add_component("a", iter([_make_record(record_id="a1")]), weight=1.0)
        mix.add_component("b", iter([_make_record(record_id="b1")]), weight=1.0)
        results = list(mix.proportional_mixture())
        assert len(results) == 2

    def test_clear(self):
        mix = DatasetMixture()
        mix.add_component("a", iter([]), weight=1.0)
        mix.clear()
        assert len(mix.components) == 0

    def test_get_weights(self):
        mix = DatasetMixture()
        mix.add_component("a", iter([]), weight=2.0)
        mix.add_component("b", iter([]), weight=3.0)
        weights = mix.get_weights()
        assert weights == {"a": 2.0, "b": 3.0}


class TestDomainMixture:
    def test_mixture(self):
        dm = DomainMixture(domain_weights={"devops": 2.0, "cloud": 1.0})
        dm.add_record(_make_record(record_id="a", domain="devops"))
        dm.add_record(_make_record(record_id="b", domain="cloud"))
        results = list(dm.mixture())
        assert len(results) == 2

    def test_empty_domains(self):
        dm = DomainMixture(domain_weights={})
        results = list(dm.mixture())
        assert len(results) == 0

    def test_unknown_domain(self):
        dm = DomainMixture(domain_weights={"devops": 1.0})
        dm.add_record(_make_record(record_id="a", domain="unknown"))
        results = list(dm.mixture())
        assert len(results) == 1


# ---------------------------------------------------------------------------
# Dataset Builder
# ---------------------------------------------------------------------------

class TestDatasetBuilder:
    def test_create(self):
        config = DatasetBuilderConfig(dataset_dir="nonexistent")
        builder = DatasetBuilder(config)
        assert builder.config.dataset_dir == "nonexistent"
        assert not builder.config.validate or builder.config.validate

    def test_builder_progress(self):
        p = BuilderProgress(total_shards=10, processed_shards=3, total_records=100)
        d = p.to_dict()
        assert d["total_shards"] == 10
        assert d["processed_shards"] == 3

    def test_config_defaults(self):
        config = DatasetBuilderConfig()
        assert "train" in config.splits

    def test_get_progress(self):
        config = DatasetBuilderConfig(dataset_dir="nonexistent")
        builder = DatasetBuilder(config)
        progress = builder.get_progress()
        assert progress.total_records == 0


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------

try:
    import datasets as _ds_mod
    HAS_DATASETS = getattr(_ds_mod, '__file__', None) is not None
except Exception:
    HAS_DATASETS = False


class TestTrainingExporter:
    def test_export_pretokenized_jsonl(self):
        exporter = TrainingExporter()
        seqs = [
            TrainingSequence(input_ids=[1, 2, 3], attention_mask=[1, 1, 1], labels=[-100, 2, 3], record_id="r1"),
            TrainingSequence(input_ids=[4, 5], attention_mask=[1, 1], labels=[-100, 5], record_id="r2"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "output.jsonl")
            result = exporter.export_pretokenized(iter(seqs), path, format="jsonl")
            assert os.path.exists(result)
            with open(result) as f:
                lines = f.readlines()
            assert len(lines) == 2

    def test_export_pretokenized_json(self):
        exporter = TrainingExporter()
        seqs = [
            TrainingSequence(input_ids=[1], attention_mask=[1], labels=[-100], record_id="r1"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "output.json")
            result = exporter.export_pretokenized(iter(seqs), path, format="json")
            assert os.path.exists(result)

    @pytest.mark.skipif(not HAS_DATASETS, reason="datasets library not installed")
    def test_export_to_huggingface(self):
        exporter = TrainingExporter()
        seqs = [
            TrainingSequence(input_ids=[1, 2], attention_mask=[1, 1], labels=[-100, 2], record_id="r1"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = exporter.export_to_huggingface(train=iter(seqs))
            assert result.total_records == 1
            assert result.total_sequences == 1
            assert "train" in result.splits

    @pytest.mark.skipif(not HAS_DATASETS, reason="datasets library not installed")
    def test_export_to_huggingface_multisplit(self):
        exporter = TrainingExporter()
        train = [TrainingSequence(input_ids=[1], attention_mask=[1], labels=[-100], record_id="t1")]
        val = [TrainingSequence(input_ids=[2], attention_mask=[1], labels=[-100], record_id="v1")]
        with tempfile.TemporaryDirectory() as tmp:
            exporter.output_dir = tmp
            result = exporter.export_to_huggingface(train=iter(train), validation=iter(val))
            assert result.total_records == 2


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

class TestConfigGenerator:
    def test_default_config(self):
        gen = ConfigGenerator()
        assert gen.config.model_name_or_path == "microsoft/phi-2"

    def test_custom_config(self):
        config = TrainingConfig(model_name_or_path="unsloth/gemma-2b", max_seq_length=4096)
        gen = ConfigGenerator(config)
        assert gen.config.model_name_or_path == "unsloth/gemma-2b"
        assert gen.config.max_seq_length == 4096

    def test_generate_unsloth(self):
        gen = ConfigGenerator()
        yaml = gen.generate_unsloth()
        assert "Unsloth Training Config" in yaml
        assert "microsoft/phi-2" in yaml

    def test_generate_transformers(self):
        gen = ConfigGenerator()
        config = gen.generate_transformers()
        assert "model_name_or_path" in config
        assert "microsoft/phi-2" in config

    def test_generate_axolotl(self):
        gen = ConfigGenerator()
        yaml = gen.generate_axolotl()
        assert "Axolotl Training Config" in yaml
        assert "microsoft/phi-2" in yaml

    def test_generate_llama_factory(self):
        gen = ConfigGenerator()
        yaml = gen.generate_llama_factory()
        assert "LLaMA Factory Training Config" in yaml
        assert "microsoft/phi-2" in yaml

    def test_save_all(self):
        gen = ConfigGenerator()
        with tempfile.TemporaryDirectory() as tmp:
            paths = gen.save_all(tmp)
            assert len(paths) == 4
            for p in paths:
                assert os.path.exists(p)

    def test_to_dict(self):
        gen = ConfigGenerator()
        d = gen.to_dict()
        assert d["model_name_or_path"] == "microsoft/phi-2"

    def test_config_dataclass_defaults(self):
        config = TrainingConfig()
        assert config.num_train_epochs == 3
        assert config.learning_rate == 2e-5
        assert config.lora_r == 16

    def test_config_custom_values(self):
        config = TrainingConfig(
            model_name_or_path="meta-llama/Llama-3.2-1B",
            use_lora=False,
            max_seq_length=8192,
            num_train_epochs=5,
        )
        assert config.max_seq_length == 8192
        assert not config.use_lora
        assert config.num_train_epochs == 5
