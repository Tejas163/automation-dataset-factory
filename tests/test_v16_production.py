import json
import os
import sys
import tempfile
import shutil
import pytest
from uuid import uuid4

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata
from automation_dataset_factory.factory.production.manifest import (
    ProductionManifest, RepoSource, load_repo_manifest,
)
from automation_dataset_factory.factory.production.scheduler import (
    ProductionScheduler, ProductionSchedule,
)
from automation_dataset_factory.factory.production.statistics import DatasetStatistics
from automation_dataset_factory.factory.production.deduplicator import Deduplicator
from automation_dataset_factory.factory.production.tokenizer import Tokenizer, TokenCount, TokenizerStats
from automation_dataset_factory.factory.production.splits import Splitter, SplitResult
from automation_dataset_factory.factory.production.sharding import (
    ShardWriter, ShardInfo, read_shard, list_shards,
)
from automation_dataset_factory.factory.production.validator import (
    ShardValidator, ValidationResult, ValidationError, validate_all_shards,
)
from automation_dataset_factory.factory.production.reports import (
    DatasetReport, build_production_manifest,
)
from automation_dataset_factory.factory.production.packaging import package_records, PackageResult
from automation_dataset_factory.factory.production.runner import ProductionPipeline, ProductionConfig


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def temp_dir():
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def sample_records():
    records = []
    for i in range(20):
        records.append(SFTRecord(
            id=str(uuid4()),
            task="nl_to_planning" if i % 2 == 0 else "planning_to_ir",
            difficulty="BEGINNER" if i < 5 else "INTERMEDIATE" if i < 10 else "ADVANCED" if i < 15 else "EXPERT",
            domain="cloud_compute" if i < 10 else "devops_pipeline",
            instruction=f"Instruction {i}" * 10,
            input=f"Input {i}" * 5,
            output=f"Output {i}" * 10,
            metadata=SFTMetadata(
                backend="cloudslang" if i % 2 == 0 else "github_actions",
                workflow_id=f"wf-{i}",
                complexity=float(i) / 10.0,
                strategy="template_based",
                curriculum_level="BEGINNER" if i < 5 else "INTERMEDIATE",
                quality_score=0.9 - i * 0.02,
                task_family="nl_to_planning" if i % 2 == 0 else "planning_to_ir",
                domains=["cloud_compute"],
            ),
        ))
    return records


@pytest.fixture
def sample_jsonl(temp_dir, sample_records):
    path = os.path.join(temp_dir, "test.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for rec in sample_records:
            f.write(json.dumps(rec.to_dict(), default=str) + "\n")
    return path


# ============================================================
# Manifest Tests
# ============================================================

class TestManifest:
    def test_create_manifest(self):
        m = ProductionManifest(
            dataset_version="1.0.0",
            total_records=1000,
            total_repos=5,
            domains={"cloud": 500, "devops": 500},
            task_families={"planning": 600, "repair": 400},
            difficulty_distribution={"BEGINNER": 300, "INTERMEDIATE": 400, "ADVANCED": 300},
            backend_distribution={"cloudslang": 500, "github_actions": 500},
            split_sizes={"train": 800, "validation": 100, "test": 100},
            shard_count=10,
        )
        d = m.to_dict()
        assert d["dataset_version"] == "1.0.0"
        assert d["total_records"] == 1000
        assert d["total_repos"] == 5
        assert d["shard_count"] == 10

    def test_manifest_save_load_json(self, temp_dir):
        m = ProductionManifest(
            total_records=500, total_repos=3,
            domains={"cloud": 300, "devops": 200},
        )
        path = os.path.join(temp_dir, "manifest.json")
        m.save(path)
        loaded = ProductionManifest.load(path)
        assert loaded is not None
        assert loaded.total_records == 500
        assert loaded.total_repos == 3

    def test_manifest_load_nonexistent(self, temp_dir):
        loaded = ProductionManifest.load(os.path.join(temp_dir, "nonexistent.json"))
        assert loaded is None

    def test_repo_source_creation(self):
        rs = RepoSource(url="https://github.com/owner/repo", branch="main", license="MIT")
        assert rs.url == "https://github.com/owner/repo"
        assert rs.branch == "main"
        assert rs.license == "MIT"

    def test_load_repo_manifest_txt(self, temp_dir):
        path = os.path.join(temp_dir, "repos.txt")
        with open(path, "w") as f:
            f.write("https://github.com/owner/repo1\n")
            f.write("# comment\n")
            f.write("https://github.com/owner/repo2\n")
        repos = load_repo_manifest(path)
        assert len(repos) == 2
        assert repos[0].url == "https://github.com/owner/repo1"

    def test_load_repo_manifest_json(self, temp_dir):
        path = os.path.join(temp_dir, "repos.json")
        data = [
            {"url": "https://github.com/owner/repo1", "branch": "main", "license": "MIT"},
            {"url": "https://github.com/owner/repo2", "branch": "master"},
        ]
        with open(path, "w") as f:
            json.dump(data, f)
        repos = load_repo_manifest(path)
        assert len(repos) == 2
        assert repos[0].license == "MIT"
        assert repos[1].branch == "master"


# ============================================================
# Scheduler Tests
# ============================================================

class TestScheduler:
    def test_create_scheduler(self, temp_dir):
        cp = os.path.join(temp_dir, "checkpoint.json")
        sched = ProductionScheduler(checkpoint_path=cp)
        assert sched is not None

    def test_build_schedule(self, temp_dir):
        cp = os.path.join(temp_dir, "checkpoint.json")
        sched = ProductionScheduler(checkpoint_path=cp)
        repos = [
            RepoSource(url="https://github.com/owner/repo1", branch="main", license="MIT"),
            RepoSource(url="https://github.com/owner/repo2"),
        ]
        schedule = sched.load_or_create(repos)
        assert len(schedule) == 2
        assert schedule[0].repo_url == "https://github.com/owner/repo1"

    def test_mark_completed(self, temp_dir):
        cp = os.path.join(temp_dir, "checkpoint.json")
        sched = ProductionScheduler(checkpoint_path=cp)
        repos = [RepoSource(url="https://github.com/owner/repo1")]
        sched.load_or_create(repos)
        sched.mark_completed("https://github.com/owner/repo1", records=100, workflows=5, elapsed=10.0)
        summary = sched.get_summary()
        assert summary["completed"] == 1

    def test_mark_failed(self, temp_dir):
        cp = os.path.join(temp_dir, "checkpoint.json")
        sched = ProductionScheduler(checkpoint_path=cp)
        repos = [RepoSource(url="https://github.com/owner/repo1")]
        sched.load_or_create(repos)
        sched.mark_failed("https://github.com/owner/repo1", "timeout")
        summary = sched.get_summary()
        assert summary["failed"] == 1

    def test_save_checkpoint(self, temp_dir):
        cp = os.path.join(temp_dir, "checkpoint.json")
        sched = ProductionScheduler(checkpoint_path=cp)
        repos = [RepoSource(url="https://github.com/owner/repo1")]
        sched.load_or_create(repos)
        sched.mark_completed("https://github.com/owner/repo1")
        sched.save_checkpoint()
        assert os.path.exists(cp)


# ============================================================
# Statistics Tests
# ============================================================

class TestStatistics:
    def test_empty_stats(self):
        stats = DatasetStatistics()
        assert stats.total_records == 0

    def test_update_stats(self):
        stats = DatasetStatistics()
        record = SFTRecord(
            id="test-id", task="nl_to_planning", difficulty="INTERMEDIATE",
            domain="cloud_compute", instruction="Do X", output="Result Y",
            metadata=SFTMetadata(
                backend="cloudslang", quality_score=0.85, task_family="nl_to_planning",
                curriculum_level="INTERMEDIATE",
            ),
        )
        stats.update(record, repo_url="https://github.com/test/repo")
        assert stats.total_records == 1
        assert stats.domain_distribution.get("cloud_compute") == 1
        assert stats.repository_provenance.get("https://github.com/test/repo") == 1

    def test_finalize(self):
        stats = DatasetStatistics()
        for i in range(10):
            record = SFTRecord(
                id=str(uuid4()), task="test", difficulty="BEGINNER", domain="cloud",
                instruction="X" * (10 + i), output="Y" * (5 + i),
                metadata=SFTMetadata(backend="ir", quality_score=0.5 + i * 0.04, task_family="test"),
            )
            stats.update(record)
        stats.finalize()
        assert stats.total_records == 10
        assert 0.6 < stats.avg_quality_score < 0.8
        assert stats.avg_instruction_length > 0
        assert stats.avg_output_length > 0

    def test_quality_buckets(self):
        stats = DatasetStatistics()
        for qs in [0.95, 0.85, 0.65, 0.45, 0.15]:
            record = SFTRecord(id=str(uuid4()), difficulty="BEGINNER", instruction="X", output="Y",
                               metadata=SFTMetadata(quality_score=qs))
            stats.update(record)
        assert stats.quality_distribution.get("0.9-1.0", 0) == 1
        assert stats.quality_distribution.get("0.7-0.9", 0) == 1
        assert stats.quality_distribution.get("0.5-0.7", 0) == 1
        assert stats.quality_distribution.get("0.3-0.5", 0) == 1
        assert stats.quality_distribution.get("0.0-0.3", 0) == 1

    def test_to_dict(self):
        stats = DatasetStatistics()
        record = SFTRecord(
            id="test", task="test", difficulty="BEGINNER", domain="cloud",
            instruction="X", output="Y",
            metadata=SFTMetadata(backend="ir", quality_score=0.9, task_family="test"),
        )
        stats.update(record)
        stats.finalize()
        d = stats.to_dict()
        assert "total_records" in d
        assert "domain_distribution" in d
        assert "task_family_distribution" in d


# ============================================================
# Deduplicator Tests
# ============================================================

class TestDeduplicator:
    def test_detect_duplicate(self):
        dedup = Deduplicator()
        r1 = SFTRecord(id="1", task="test", instruction="Hello world", output="Result")
        r2 = SFTRecord(id="2", task="test", instruction="Hello world", output="Result")
        assert not dedup.is_duplicate(r1)
        assert dedup.is_duplicate(r2)
        assert dedup.dedup_count == 1
        assert dedup.unique_count == 1

    def test_no_false_positive(self):
        dedup = Deduplicator()
        r1 = SFTRecord(id="1", task="task_a", instruction="Different instruction", output="Different output")
        r2 = SFTRecord(id="2", task="task_b", instruction="Another instruction", output="Another output")
        assert not dedup.is_duplicate(r1)
        assert not dedup.is_duplicate(r2)
        assert dedup.unique_count == 2
        assert dedup.dedup_count == 0

    def test_filter_generator(self):
        dedup = Deduplicator()
        records = [
            SFTRecord(id="1", task="test", instruction="Same", output="Same"),
            SFTRecord(id="2", task="test", instruction="Same", output="Same"),
            SFTRecord(id="3", task="test", instruction="Different", output="Different"),
        ]
        result = list(dedup.filter(iter(records)))
        assert len(result) == 2

    def test_reset(self):
        dedup = Deduplicator()
        r = SFTRecord(id="1", task="test", instruction="X", output="Y")
        dedup.is_duplicate(r)
        dedup.is_duplicate(r)
        assert dedup.dedup_count == 1
        dedup.reset()
        assert dedup.dedup_count == 0
        assert dedup.total_seen == 0


# ============================================================
# Tokenizer Tests
# ============================================================

class TestTokenizer:
    def test_count_words(self):
        tokenizer = Tokenizer()
        count = tokenizer.count("hello world test")
        assert count >= 3

    def test_empty_text(self):
        tokenizer = Tokenizer()
        assert tokenizer.count("") == 0

    def test_count_record(self):
        tokenizer = Tokenizer()
        record = SFTRecord(
            instruction="Do this task step by step",
            input="Some input context",
            output="Result output here",
        )
        tc = tokenizer.count_record(record)
        assert tc.instruction_tokens > 0
        assert tc.input_tokens > 0
        assert tc.output_tokens > 0
        assert tc.total_tokens == tc.instruction_tokens + tc.input_tokens + tc.output_tokens

    def test_tokenize_record_updates_complexity(self):
        tokenizer = Tokenizer()
        record = SFTRecord(instruction="Test instruction", output="Test output")
        result = tokenizer.tokenize_record(record)
        assert result.metadata.complexity > 0

    def test_compute_stats_empty(self):
        tokenizer = Tokenizer()
        stats = tokenizer.compute_stats([])
        assert stats.records_tokenized == 0

    def test_compute_stats(self):
        tokenizer = Tokenizer()
        counts = [TokenCount(total_tokens=100), TokenCount(total_tokens=200), TokenCount(total_tokens=300)]
        stats = tokenizer.compute_stats(counts)
        assert stats.records_tokenized == 3
        assert stats.total_tokens == 600
        assert stats.avg_tokens_per_record == 200.0
        assert stats.max_tokens == 300
        assert stats.min_tokens == 100

    def test_token_buckets(self):
        tokenizer = Tokenizer()
        counts = [TokenCount(total_tokens=t) for t in [50, 300, 800, 1500, 3000, 5000]]
        stats = tokenizer.compute_stats(counts)
        assert stats.token_buckets["0-256"] == 1
        assert stats.token_buckets["256-512"] == 1
        assert stats.token_buckets["512-1024"] == 1


# ============================================================
# Splits Tests
# ============================================================

class TestSplitter:
    def test_assign_train(self):
        splitter = Splitter(train_ratio=1.0, val_ratio=0.0, test_ratio=0.0)
        assert splitter.assign(uuid4()) == "train"

    def test_assign_val(self):
        splitter = Splitter(train_ratio=0.0, val_ratio=1.0, test_ratio=0.0)
        assert splitter.assign(uuid4()) == "validation"

    def test_assign_test(self):
        splitter = Splitter(train_ratio=0.0, val_ratio=0.0, test_ratio=1.0)
        assert splitter.assign(uuid4()) == "test"

    def test_assign_deterministic(self):
        splitter = Splitter(seed=42)
        rid = "test-id-12345"
        assert splitter.assign(rid) == splitter.assign(rid)

    def test_split_stream(self):
        splitter = Splitter(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
        records = [(SFTRecord(id=str(uuid4()), instruction="X", output="Y"), 100) for _ in range(100)]
        splits = list(splitter.split_stream(iter(records)))
        assert len(splits) == 100
        split_names = [s[0] for s in splits]
        assert "train" in split_names
        assert "validation" in split_names
        assert "test" in split_names

    def test_compute_stats(self):
        splitter = Splitter()
        splits = ["train", "train", "validation", "test"]
        tokens = [100, 200, 150, 50]
        result = splitter.compute_stats(splits, tokens)
        assert result.train_count == 2
        assert result.val_count == 1
        assert result.test_count == 1
        assert result.train_tokens == 300


# ============================================================
# Sharding Tests
# ============================================================

class TestSharding:
    def test_shard_writer_creates_shards(self, temp_dir, sample_records):
        writer = ShardWriter(temp_dir, "train", "jsonl", records_per_shard=5)
        for rec in sample_records:
            writer.write(rec)
        writer.close()
        assert len(writer.shards) == 4

    def test_shard_writer_single_shard(self, temp_dir, sample_records):
        writer = ShardWriter(temp_dir, "train", "jsonl", records_per_shard=100)
        for rec in sample_records:
            writer.write(rec)
        writer.close()
        assert len(writer.shards) == 1

    def test_read_shard_jsonl(self, temp_dir, sample_records):
        writer = ShardWriter(temp_dir, "train", "jsonl", records_per_shard=10)
        for rec in sample_records:
            writer.write(rec)
        writer.close()
        shard_path = writer.shards[0].path
        read_records = list(read_shard(shard_path))
        assert len(read_records) == 10
        assert isinstance(read_records[0], SFTRecord)

    def test_list_shards(self, temp_dir, sample_records):
        for split in ["train", "validation", "test"]:
            writer = ShardWriter(temp_dir, split, "jsonl", records_per_shard=10)
            for rec in sample_records:
                writer.write(rec)
            writer.close()
        shards = list_shards(temp_dir)
        assert len(shards) == 6

    def test_shard_info_dataclass(self):
        info = ShardInfo(split="train", shard_index=0, path="/tmp/shard.jsonl", record_count=100)
        assert info.split == "train"
        assert info.record_count == 100
        assert info.format == "jsonl"

    def test_shard_writer_context_manager(self, temp_dir, sample_records):
        with ShardWriter(temp_dir, "train", "jsonl", records_per_shard=10) as writer:
            for rec in sample_records:
                writer.write(rec)
        assert len(writer.shards) >= 1


# ============================================================
# Validator Tests
# ============================================================

class TestValidator:
    def test_validate_valid_jsonl(self, temp_dir, sample_jsonl):
        validator = ShardValidator()
        result = validator.validate_file(sample_jsonl)
        assert result.valid
        assert result.record_count == 20

    def test_validate_invalid_missing_fields(self, temp_dir):
        path = os.path.join(temp_dir, "bad.jsonl")
        with open(path, "w") as f:
            f.write('{"id": "1"}\n')
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert not result.valid

    def test_validate_empty_file(self, temp_dir):
        path = os.path.join(temp_dir, "empty.jsonl")
        with open(path, "w") as f:
            f.write("")
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert result.valid

    def test_validate_invalid_json(self, temp_dir):
        path = os.path.join(temp_dir, "corrupt.jsonl")
        with open(path, "w") as f:
            f.write("not json\n")
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert not result.valid

    def test_validate_invalid_difficulty(self, temp_dir):
        path = os.path.join(temp_dir, "bad_diff.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({
                "id": "1", "task": "test", "difficulty": "INVALID",
                "domain": "cloud", "instruction": "Do X", "output": "Result Y",
                "metadata": {},
            }) + "\n")
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert not result.valid

    def test_validate_short_instruction(self, temp_dir):
        path = os.path.join(temp_dir, "short.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({
                "id": "1", "task": "test", "difficulty": "BEGINNER",
                "domain": "cloud", "instruction": "Hi", "output": "Result Y",
                "metadata": {},
            }) + "\n")
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert not result.valid

    def test_validate_short_output(self, temp_dir):
        path = os.path.join(temp_dir, "short_out.jsonl")
        with open(path, "w") as f:
            f.write(json.dumps({
                "id": "1", "task": "test", "difficulty": "BEGINNER",
                "domain": "cloud", "instruction": "Long enough instruction",
                "output": "Hi", "metadata": {},
            }) + "\n")
        validator = ShardValidator()
        result = validator.validate_file(path)
        assert not result.valid

    def test_validate_all_shards(self, temp_dir, sample_records):
        for split in ["train", "validation"]:
            writer = ShardWriter(temp_dir, split, "jsonl", records_per_shard=10)
            for rec in sample_records:
                writer.write(rec)
            writer.close()
        results = validate_all_shards(temp_dir)
        assert len(results) >= 2


# ============================================================
# Packaging Tests
# ============================================================

class TestPackaging:
    def test_package_records(self, temp_dir, sample_records):
        result = package_records(
            iter(sample_records), temp_dir,
            formats=["jsonl"], records_per_shard=10,
        )
        assert result.total_records == 20
        assert len(result.shards) == 2

    def test_package_result_dataclass(self):
        result = PackageResult(output_dir="/tmp", formats=["jsonl"])
        assert result.output_dir == "/tmp"
        assert result.formats == ["jsonl"]

    def test_package_multiple_formats(self, temp_dir, sample_records):
        result = package_records(
            iter(sample_records), temp_dir,
            formats=["jsonl"], records_per_shard=10,
        )
        assert result.total_shards >= 1
        assert result.total_records == 20


# ============================================================
# Reports Tests
# ============================================================

class TestReports:
    def test_dataset_report_creation(self):
        stats = DatasetStatistics()
        record = SFTRecord(
            id="test", task="test", difficulty="BEGINNER", domain="cloud",
            instruction="X", output="Y",
            metadata=SFTMetadata(backend="ir", quality_score=0.9, task_family="test"),
        )
        stats.update(record)
        stats.finalize()
        report = DatasetReport(
            dataset_version="1.0.0",
            statistics=stats,
            token_stats={"total_tokens": 100, "avg_tokens_per_record": 10.0},
            split_details={"train": 80, "validation": 10, "test": 10},
            shard_details=[{"split": "train", "shard_index": 0}],
        )
        assert report.dataset_version == "1.0.0"
        d = report.to_dict()
        assert "statistics" in d
        assert "token_stats" in d

    def test_report_markdown(self):
        stats = DatasetStatistics()
        for i in range(5):
            stats.update(SFTRecord(
                id=str(uuid4()), difficulty="BEGINNER", domain="cloud",
                instruction="X", output="Y",
                metadata=SFTMetadata(backend="ir", quality_score=0.9, task_family="test"),
            ))
        stats.finalize()
        report = DatasetReport(statistics=stats)
        md = report.to_markdown()
        assert "Dataset Report" in md
        assert "Overview" in md
        assert "Domain Distribution" in md

    def test_report_save_json(self, temp_dir):
        report = DatasetReport(dataset_version="1.0.0")
        path = os.path.join(temp_dir, "report.json")
        report.save_json(path)
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert data["dataset_version"] == "1.0.0"

    def test_report_save_markdown(self, temp_dir):
        stats = DatasetStatistics()
        stats.update(SFTRecord(id="1", difficulty="BEGINNER", instruction="X", output="Y",
                               metadata=SFTMetadata(backend="ir", quality_score=0.9)))
        stats.finalize()
        report = DatasetReport(statistics=stats)
        path = os.path.join(temp_dir, "report.md")
        report.save_markdown(path)
        assert os.path.exists(path)

    def test_build_production_manifest(self):
        stats = DatasetStatistics()
        stats.domain_distribution = {"cloud": 100}
        stats.repository_provenance = {"https://github.com/test": 50}
        stats.split_sizes = {"train": 800, "validation": 100, "test": 100}
        stats.unique_records = 1000
        token_stats = {"total_tokens": 50000, "avg_tokens_per_record": 50.0, "max_tokens": 200}
        manifest = build_production_manifest(
            stats=stats, token_stats=token_stats,
            split_details={"train": 800, "validation": 100, "test": 100},
            shard_count=10, config_used={"seed": 42},
        )
        assert manifest.total_records == 1000
        assert manifest.shard_count == 10
        assert "estimated_training_cost" in manifest.to_dict()
        assert manifest.to_dict()["estimated_training_cost"]["estimated_cost_usd"] > 0


# ============================================================
# ProductionRunner Tests
# ============================================================

class TestProductionRunner:
    def test_config_creation(self):
        config = ProductionConfig(
            manifest_path="test.yaml",
            output_dir="dataset",
            shard_size=5000,
            quality_threshold=0.4,
        )
        assert config.manifest_path == "test.yaml"
        assert config.shard_size == 5000
        assert config.quality_threshold == 0.4

    def test_pipeline_creation(self):
        config = ProductionConfig()
        pipeline = ProductionPipeline(config)
        assert pipeline is not None
        assert pipeline.config == config

    def test_dict_to_record(self, sample_records):
        config = ProductionConfig()
        pipeline = ProductionPipeline(config)
        d = sample_records[0].to_dict()
        record = pipeline._dict_to_record(d)
        assert isinstance(record, SFTRecord)
        assert record.id == d["id"]
        assert record.task == d["task"]
        assert record.instruction == d["instruction"]


# ============================================================
# Integration Tests
# ============================================================

class TestProductionIntegration:
    def test_end_to_end_build_process(self, temp_dir, sample_records):
        manifest_path = os.path.join(temp_dir, "manifest.txt")
        with open(manifest_path, "w") as f:
            f.write("https://github.com/example/test-repo\n")

        intermediate = os.path.join(temp_dir, "intermediate.jsonl")
        with open(intermediate, "w", encoding="utf-8") as f:
            for rec in sample_records:
                f.write(json.dumps(rec.to_dict(), default=str) + "\n")

        config = ProductionConfig(
            manifest_path=manifest_path,
            output_dir=os.path.join(temp_dir, "dataset"),
            intermediate_path=intermediate,
            checkpoint_path=os.path.join(temp_dir, "checkpoint.json"),
            shard_size=5,
            formats=["jsonl"],
        )
        pipeline = ProductionPipeline(config)
        stats = pipeline.process()
        assert stats["total_records"] > 0
        assert stats["shard_count"] > 0
        assert "train" in stats.get("split_sizes", {})

    def test_verify_output(self, temp_dir, sample_records):
        output_dir = os.path.join(temp_dir, "dataset")
        intermediate = os.path.join(temp_dir, "intermediate.jsonl")
        with open(intermediate, "w", encoding="utf-8") as f:
            for rec in sample_records:
                f.write(json.dumps(rec.to_dict(), default=str) + "\n")

        config = ProductionConfig(
            output_dir=output_dir,
            intermediate_path=intermediate,
            shard_size=5,
            formats=["jsonl"],
        )
        pipeline = ProductionPipeline(config)
        pipeline.process()
        results = pipeline.verify()
        assert len(results) > 0
        assert all(r.get("valid", False) for r in results)

    def test_generate_report(self, temp_dir, sample_records):
        output_dir = os.path.join(temp_dir, "dataset")
        intermediate = os.path.join(temp_dir, "intermediate.jsonl")
        with open(intermediate, "w", encoding="utf-8") as f:
            for rec in sample_records:
                f.write(json.dumps(rec.to_dict(), default=str) + "\n")

        config = ProductionConfig(
            output_dir=output_dir,
            intermediate_path=intermediate,
            shard_size=10,
            formats=["jsonl"],
        )
        pipeline = ProductionPipeline(config)
        pipeline.process()
        report = pipeline.generate_report()
        assert report is not None
        assert os.path.exists(os.path.join(output_dir, "reports", "dataset_report.md"))
        assert os.path.exists(os.path.join(output_dir, "manifests", "production_manifest.yaml"))

    def test_split_integrity(self, temp_dir, sample_records, sample_jsonl):
        from automation_dataset_factory.factory.production.splits import Splitter
        from automation_dataset_factory.factory.production.tokenizer import Tokenizer

        splitter = Splitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        tokenizer = Tokenizer()

        splits = []
        tokens = []
        records = []
        with open(sample_jsonl, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata
                md = d.get("metadata", {}) or {}
                rec = SFTRecord(
                    id=str(d.get("id", "")), task=str(d.get("task", "")),
                    difficulty=str(d.get("difficulty", "")), domain=str(d.get("domain", "")),
                    instruction=str(d.get("instruction", "")), input=str(d.get("input", "")),
                    output=str(d.get("output", "")),
                    metadata=SFTMetadata(
                        backend=md.get("backend", ""), task_family=md.get("task_family", ""),
                        quality_score=float(md.get("quality_score", 1.0)),
                    ),
                )
                tc = tokenizer.count_record(rec)
                records.append(rec)
                splits.append(splitter.assign(rec.id))
                tokens.append(tc.total_tokens)

        result = splitter.compute_stats(splits, tokens)
        total = result.train_count + result.val_count + result.test_count
        assert total == len(records)

    def test_dedup_global(self, temp_dir):
        dedup = Deduplicator()
        records = [
            SFTRecord(id="1", task="test", instruction="Identical instruction", output="Identical output"),
            SFTRecord(id="2", task="test", instruction="Identical instruction", output="Identical output"),
            SFTRecord(id="3", task="test", instruction="Different instruction", output="Different output"),
        ]
        unique = list(dedup.filter(iter(records)))
        assert len(unique) == 2
