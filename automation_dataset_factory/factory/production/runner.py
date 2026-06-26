import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from uuid import uuid4
from datetime import datetime

from ..ir.models import SFTRecord, SFTMetadata
from ..checkpoints.engine import CheckpointManager
from ..corpus.config import CorpusConfig
from ..corpus.pipeline import CorpusPipeline, CorpusProgress
from ..quality.scorer import QualityScorer, QualityConfig
from ..curriculum.assigner import CurriculumAssigner, CurriculumLevel

from .manifest import ProductionManifest, RepoSource, load_repo_manifest
from .scheduler import ProductionScheduler, ProductionSchedule
from .statistics import DatasetStatistics
from .deduplicator import Deduplicator
from .tokenizer import Tokenizer, TokenCount, TokenizerStats
from .splits import Splitter, SplitResult
from .sharding import ShardWriter, ShardInfo, list_shards
from .validator import ShardValidator, validate_all_shards
from .reports import DatasetReport, build_production_manifest


@dataclass
class ProductionConfig:
    manifest_path: str = "manifest.yaml"
    output_dir: str = "dataset"
    workspace: str = "workspace/production"
    checkpoint_path: str = "checkpoints/production"
    intermediate_path: str = "dataset/intermediate.jsonl"
    format: str = "jsonl"
    shard_size: int = 10000
    quality_threshold: float = 0.3
    max_records_per_repo: int = 200
    test_ratio: float = 0.1
    val_ratio: float = 0.1
    seed: int = 42
    max_repos: int = 0
    enabled_technologies: List[str] = field(default_factory=list)
    formats: List[str] = field(default_factory=lambda: ["jsonl", "parquet"])


class ProductionPipeline:
    def __init__(self, config: ProductionConfig = None):
        self.config = config or ProductionConfig()
        self.scheduler = ProductionScheduler(checkpoint_path=self.config.checkpoint_path)
        self.tokenizer = Tokenizer()
        self.deduplicator = Deduplicator()
        self.splitter = Splitter(
            train_ratio=1.0 - self.config.val_ratio - self.config.test_ratio,
            val_ratio=self.config.val_ratio,
            test_ratio=self.config.test_ratio,
            seed=self.config.seed,
        )
        self.stats = DatasetStatistics()
        self.token_stats = TokenizerStats()
        self._start_time: float = 0.0
        self._total_records_written: int = 0
        self._repos_to_process: List[str] = []

    def run(self) -> DatasetStatistics:
        self._start_time = time.time()
        repos = load_repo_manifest(self.config.manifest_path)
        if self.config.max_repos > 0:
            repos = repos[:self.config.max_repos]

        unprocessed = self.scheduler.load_or_create(repos)

        if not unprocessed:
            print("All repositories already processed.")
        else:
            os.makedirs(os.path.dirname(self.config.intermediate_path) or ".", exist_ok=True)
            self._process_repos(unprocessed)
            self.scheduler.save_checkpoint()

        elapsed = time.time() - self._start_time
        print(f"\nBuild phase complete in {elapsed:.1f}s")
        print(f"  Total records written: {self._total_records_written}")
        print(f"  Checkpoint saved: {self.config.checkpoint_path}")

        return self.stats

    def _process_repos(self, unprocessed: List[ProductionSchedule]):
        total = len(unprocessed)
        for idx, schedule in enumerate(unprocessed):
            url = schedule.repo_url
            print(f"\n[{idx+1}/{total}] Processing: {url}")
            self.scheduler.mark_started(url)
            repo_start = time.time()

            try:
                records_generated, workflows_found = self._process_single_repo(url)
                elapsed = time.time() - repo_start
                self.scheduler.mark_completed(url, records_generated, workflows_found, elapsed)
                print(f"  -> {records_generated} records, {workflows_found} workflows ({elapsed:.1f}s)")
            except Exception as e:
                elapsed = time.time() - repo_start
                self.scheduler.mark_failed(url, str(e))
                print(f"  -> FAILED: {e} ({elapsed:.1f}s)")

            if (idx + 1) % 5 == 0 or idx == total - 1:
                self.scheduler.save_checkpoint()

    def _process_single_repo(self, url: str) -> Tuple[int, int]:
        corpus_config = self._build_corpus_config(url)
        pipeline = CorpusPipeline(corpus_config)
        repo_records = list(pipeline.generate_records_from_repo(url))

        if not repo_records:
            return 0, 0

        records_generated = len(repo_records)
        workflows_found = records_generated

        with open(self.config.intermediate_path, "a", encoding="utf-8") as f:
            for record in repo_records:
                f.write(json.dumps(record.to_dict(), default=str) + "\n")
                self._total_records_written += 1

        return records_generated, workflows_found

    def _build_corpus_config(self, url: str) -> CorpusConfig:
        config = CorpusConfig()
        config.workspace.path = self.config.workspace
        config.dataset.quality_threshold = self.config.quality_threshold
        config.dataset.max_records_per_repo = self.config.max_records_per_repo
        if self.config.enabled_technologies:
            config.technologies.enabled = self.config.enabled_technologies
        return config

    def process(self) -> Dict[str, Any]:
        intermediate = self.config.intermediate_path
        if not os.path.exists(intermediate):
            raise FileNotFoundError(f"Intermediate file not found: {intermediate}")

        print("Post-processing phase: dedup, tokenize, split, shard, package")
        print(f"  Output: {self.config.output_dir}")

        self._start_time = time.time()
        self.deduplicator.reset()
        os.makedirs(self.config.output_dir, exist_ok=True)

        writers = {}
        for fmt in self.config.formats:
            writers[fmt] = {
                "train": ShardWriter(self.config.output_dir, "train", fmt, self.config.shard_size),
                "validation": ShardWriter(self.config.output_dir, "validation", fmt, self.config.shard_size),
                "test": ShardWriter(self.config.output_dir, "test", fmt, self.config.shard_size),
            }

        token_counts: Dict[str, int] = {}
        splits: List[str] = []
        all_token_counts: List[int] = []

        with open(intermediate, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue

                record = self._dict_to_record(d)
                if self.deduplicator.is_duplicate(record):
                    continue

                tc = self.tokenizer.count_record(record)
                token_counts[record.id] = tc.total_tokens
                tokens = tc.total_tokens
                all_token_counts.append(tokens)

                split = self.splitter.assign(record.id)
                splits.append(split)

                for fmt in self.config.formats:
                    writers[fmt][split].write(record, token_count=tokens)

                self.stats.update(record)

        self.stats.duplicate_count = self.deduplicator.dedup_count
        self.stats.unique_records = self.deduplicator.unique_count
        self.stats.finalize()

        self.token_stats = self.tokenizer.compute_stats(
            [TokenCount(total_tokens=t) for t in all_token_counts]
        )

        split_result = self.splitter.compute_stats(splits, all_token_counts)
        self.stats.split_sizes = {
            "train": split_result.train_count,
            "validation": split_result.val_count,
            "test": split_result.test_count,
        }

        for fmt in self.config.formats:
            for split in ["train", "validation", "test"]:
                writers[fmt][split].close()

        all_shards = []
        for fmt in self.config.formats:
            for split in ["train", "validation", "test"]:
                all_shards.extend(writers[fmt][split].shards)
        self.stats.shard_count = len(all_shards)

        self._write_shard_indices(all_shards)
        self._write_train_val_test_split_index(all_shards)

        elapsed = time.time() - self._start_time
        print(f"\nPost-processing complete in {elapsed:.1f}s")
        print(f"  Records read: {self.deduplicator.total_seen}")
        print(f"  Duplicates removed: {self.deduplicator.dedup_count}")
        print(f"  Unique records: {self.deduplicator.unique_count}")
        print(f"  Shards written: {self.stats.shard_count}")

        return self.stats.to_dict()

    def _dict_to_record(self, d: Dict) -> SFTRecord:
        md = d.get("metadata", {}) or {}
        return SFTRecord(
            id=str(d.get("id", "")),
            task=str(d.get("task", "")),
            difficulty=str(d.get("difficulty", "INTERMEDIATE")),
            domain=str(d.get("domain", "")),
            instruction=str(d.get("instruction", "")),
            input=str(d.get("input", "")),
            output=str(d.get("output", "")),
            metadata=SFTMetadata(
                backend=md.get("backend", ""),
                workflow_id=md.get("workflow_id", ""),
                complexity=float(md.get("complexity", 0.0)),
                strategy=md.get("strategy", ""),
                template=md.get("template", ""),
                mutation_history=md.get("mutation_history", []),
                curriculum_level=md.get("curriculum_level", ""),
                execution_validated=bool(md.get("execution_validated", False)),
                generation_seed=int(md.get("generation_seed", 0)),
                quality_score=float(md.get("quality_score", 1.0)),
                task_family=md.get("task_family", ""),
                domains=md.get("domains", []),
            ),
        )

    def _write_shard_indices(self, shards: List[ShardInfo]):
        index_dir = os.path.join(self.config.output_dir, "shards")
        os.makedirs(index_dir, exist_ok=True)
        for fmt in self.config.formats:
            fmt_shards = [s for s in shards if s.format == fmt]
            if not fmt_shards:
                continue
            data = {"format": fmt, "shards": []}
            for s in fmt_shards:
                data["shards"].append({
                    "split": s.split,
                    "shard_index": s.shard_index,
                    "path": os.path.relpath(s.path, self.config.output_dir),
                    "record_count": s.record_count,
                    "total_tokens": s.total_tokens,
                    "file_size_bytes": s.file_size_bytes,
                })
            path = os.path.join(index_dir, f"index_{fmt}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

    def _write_train_val_test_split_index(self, shards: List[ShardInfo]):
        index_dir = os.path.join(self.config.output_dir, "shards")
        os.makedirs(index_dir, exist_ok=True)
        splits_info = {}
        for s in shards:
            splits_info.setdefault(s.split, {"shards": 0, "records": 0, "tokens": 0})
            splits_info[s.split]["shards"] += 1
            splits_info[s.split]["records"] += s.record_count
            splits_info[s.split]["tokens"] += s.total_tokens
        path = os.path.join(index_dir, "splits.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(splits_info, f, indent=2)

    def verify(self) -> List[Dict[str, Any]]:
        results = validate_all_shards(self.config.output_dir)
        valid = sum(1 for r in results if r.valid)
        total = len(results)
        print(f"Verification: {valid}/{total} shards valid")
        for r in results:
            status = "PASS" if r.valid else "FAIL"
            print(f"  [{status}] {os.path.relpath(r.shard_path, self.config.output_dir)} "
                  f"({r.record_count} records, {r.file_size_bytes} bytes)")
            if not r.valid:
                for err in r.errors[:3]:
                    print(f"         {err.field}: {err.message}")
        return [r.__dict__ for r in results]

    def generate_report(self) -> DatasetReport:
        all_shards = list_shards(self.config.output_dir)
        validation_results = validate_all_shards(self.config.output_dir)
        split_details = {}
        for s in all_shards:
            split_details[s.split] = split_details.get(s.split, 0) + s.record_count

        token_dict = {
            "total_tokens": self.token_stats.total_tokens,
            "total_instruction_tokens": self.token_stats.total_instruction_tokens,
            "total_input_tokens": self.token_stats.total_input_tokens,
            "total_output_tokens": self.token_stats.total_output_tokens,
            "avg_tokens_per_record": self.token_stats.avg_tokens_per_record,
            "max_tokens": self.token_stats.max_tokens,
            "min_tokens": self.token_stats.min_tokens,
            "token_buckets": self.token_stats.token_buckets,
            "records_tokenized": self.token_stats.records_tokenized,
        }

        report = DatasetReport(
            dataset_version="1.0.0",
            generated_at=datetime.utcnow().isoformat(),
            statistics=self.stats,
            token_stats=token_dict,
            split_details=split_details,
            shard_details=[s.__dict__ for s in all_shards],
            validation_results=[r.__dict__ for r in validation_results],
            config_used=self.config.__dict__,
        )

        reports_dir = os.path.join(self.config.output_dir, "reports")
        os.makedirs(reports_dir, exist_ok=True)
        report.save_markdown(os.path.join(reports_dir, "dataset_report.md"))
        report.save_json(os.path.join(reports_dir, "dataset_report.json"))
        print(f"Report saved to {reports_dir}/")

        manifest = build_production_manifest(
            stats=self.stats,
            token_stats=token_dict,
            split_details=split_details,
            shard_count=len(all_shards),
            config_used=self.config.__dict__,
        )
        manifests_dir = os.path.join(self.config.output_dir, "manifests")
        os.makedirs(manifests_dir, exist_ok=True)
        manifest.save(os.path.join(manifests_dir, "production_manifest.yaml"))
        manifest.save(os.path.join(manifests_dir, "production_manifest.json"))
        print(f"Manifest saved to {manifests_dir}/")

        return report
