import json
import os
import sys
import time
import hashlib
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from ..ir.models import Workflow, SFTRecord, SFTMetadata
from ..synthesis.engine import SynthesisEngine, SynthesisConfig
from ..instructions.generators import InstructionEngine
from ..instructions.base import TaskFamily
from ..curriculum.assigner import CurriculumAssigner, CurriculumConfig, CurriculumLevel
from ..quality.scorer import QualityScorer, QualityConfig, QualityScore
from ..balancer.engine import BalancerEngine, BalancerConfig, BalanceResult
from ..validators.base import WorkflowValidator


@dataclass
class PipelineConfig:
    """Configuration for the pipeline engine.

    Attributes:
        num_workflows: Number of workflows to generate.
        seed: Random seed for reproducibility.
        strategy: Generation strategy (balanced, etc.).
        domains: List of domain names to cover.
        sft_output: Path for the output SFT dataset.
        validate: Whether to validate workflows.
        repair: Whether to repair invalid workflows.
        deduplicate: Whether to deduplicate records.
        quality_threshold: Minimum quality score to accept.
        curriculum_enabled: Whether to assign curriculum levels.
        balance_enabled: Whether to balance the dataset.
        checkpoint_frequency: Records between checkpoint saves.
        checkpoint_dir: Directory for checkpoint files.
        resume: Whether to resume from checkpoint.
        balance_dimensions: Dimensions for dataset balancing.
        balance_target_per_class: Target records per class.
        task_families: Optional list of task family filters.
        parallel_workers: Number of parallel workers.
        log_interval: Workflows between progress logs.
        stream_batch_size: Records per streaming batch.
    """
    num_workflows: int = 1000
    seed: int = 42
    strategy: str = "balanced"
    domains: List[str] = field(default_factory=lambda: ["cloud_compute", "cloud_networking", "cloud_storage", "devops_pipeline", "security_operations", "monitoring_incident", "database", "kubernetes", "itsm_servicenow", "finops"])
    sft_output: str = "automation_sft.jsonl"
    validate: bool = True
    repair: bool = True
    deduplicate: bool = True
    quality_threshold: float = 0.3
    curriculum_enabled: bool = True
    balance_enabled: bool = True
    checkpoint_frequency: int = 1000
    checkpoint_dir: str = "checkpoints"
    resume: bool = False
    balance_dimensions: List[str] = field(default_factory=lambda: ["domain", "difficulty", "task_family"])
    balance_target_per_class: int = 0
    task_families: List[str] = field(default_factory=lambda: [])
    parallel_workers: int = 1
    log_interval: int = 100
    stream_batch_size: int = 50


@dataclass
class PipelineStats:
    """Statistics collected during pipeline execution.

    Attributes:
        total_workflows: Total workflows generated.
        total_records: Total SFT records produced.
        quality_passed: Records that passed quality scoring.
        quality_rejected: Records rejected by quality scoring.
        curriculum_by_level: Count of records per curriculum level.
        task_family_counts: Count of records per task family.
        domain_counts: Count of records per domain.
        difficulty_counts: Count of records per difficulty level.
        total_deduped: Number of duplicate records removed.
        elapsed_seconds: Total pipeline runtime in seconds.
        records_per_second: Throughput rate.
    """
    total_workflows: int = 0
    total_records: int = 0
    quality_passed: int = 0
    quality_rejected: int = 0
    curriculum_by_level: Dict[str, int] = field(default_factory=lambda: {"BEGINNER": 0, "INTERMEDIATE": 0, "ADVANCED": 0, "EXPERT": 0})
    task_family_counts: Dict[str, int] = field(default_factory=dict)
    domain_counts: Dict[str, int] = field(default_factory=dict)
    difficulty_counts: Dict[str, int] = field(default_factory=dict)
    total_deduped: int = 0
    elapsed_seconds: float = 0.0
    records_per_second: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert pipeline statistics to a dictionary.

        Returns:
            Dictionary of statistic name-value pairs.
        """
        return {
            "total_workflows": self.total_workflows,
            "total_records": self.total_records,
            "quality_passed": self.quality_passed,
            "quality_rejected": self.quality_rejected,
            "curriculum_by_level": self.curriculum_by_level,
            "task_family_counts": self.task_family_counts,
            "domain_counts": self.domain_counts,
            "difficulty_counts": self.difficulty_counts,
            "total_deduped": self.total_deduped,
            "elapsed_seconds": self.elapsed_seconds,
            "records_per_second": round(self.records_per_second, 2),
        }


class PipelineEngine:
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize the pipeline engine.

        Sets up synthesis, instruction generation, curriculum assignment,
        quality scoring, and workflow validation components.

        Args:
            config: Optional pipeline configuration; uses defaults if omitted.
        """
        self.config = config or PipelineConfig()
        self.rng = random.Random(config.seed)
        self.synthesis_engine = SynthesisEngine(self._make_synthesis_config())
        self.instruction_engine = InstructionEngine(seed=config.seed)
        self.curriculum = CurriculumAssigner()
        self.quality = QualityScorer(QualityConfig())
        self.validator = WorkflowValidator()
        self.stats = PipelineStats()
        self._seen_sigs: Set[str] = set()

    def _make_synthesis_config(self) -> SynthesisConfig:
        return SynthesisConfig(
            num_workflows=self.config.num_workflows,
            seed=self.config.seed,
            strategy=self.config.strategy,
            domains=self.config.domains,
            validate=self.config.validate,
            repair=self.config.repair,
            deduplicate=self.config.deduplicate,
            streaming=True,
        )

    def run(self) -> Iterator[List[SFTRecord]]:
        """Run the pipeline and yield batches of SFT records.

        Generates synthetic workflows, produces instruction records,
        filters by task family, scores quality, deduplicates, assigns
        curriculum levels, and yields batches for streaming output.

        Yields:
            Lists of SFTRecord instances in configurable batch sizes.
        """
        start = time.time()
        batch: List[SFTRecord] = []
        wf_count = 0
        record_count = 0
        task_filter = set(self.config.task_families) if self.config.task_families else None

        for workflow in self.synthesis_engine.generate():
            wf_count += 1
            wf_dict = workflow.to_dict()
            records_batch = list(self.instruction_engine.generate_all(workflow, wf_dict))
            self.stats.total_workflows = wf_count

            for record in records_batch:
                if task_filter and record.metadata.task_family not in task_filter:
                    continue

                score = self.quality.score_record(record)
                record.metadata.quality_score = score.overall
                sig = hashlib.sha256(f"{record.instruction}|{record.input}|{record.output}|{record.task}|{record.metadata.workflow_id}".encode()).hexdigest()[:16]
                if sig in self._seen_sigs:
                    self.stats.total_deduped += 1
                    continue
                self._seen_sigs.add(sig)

                if not self.quality.is_acceptable(score, self.config.quality_threshold):
                    self.stats.quality_rejected += 1
                    continue
                self.stats.quality_passed += 1

                if self.config.curriculum_enabled:
                    level = self.curriculum.assign_record(record)
                    record.metadata.curriculum_level = level.value
                    record.difficulty = level.value
                    self.stats.curriculum_by_level[level.value] = self.stats.curriculum_by_level.get(level.value, 0) + 1

                self.stats.task_family_counts[record.metadata.task_family] = self.stats.task_family_counts.get(record.metadata.task_family, 0) + 1
                self.stats.domain_counts[record.domain] = self.stats.domain_counts.get(record.domain, 0) + 1
                self.stats.difficulty_counts[record.difficulty] = self.stats.difficulty_counts.get(record.difficulty, 0) + 1
                record_count += 1
                batch.append(record)

                if len(batch) >= self.config.stream_batch_size:
                    self.stats.total_records = record_count
                    self.stats.elapsed_seconds = time.time() - start
                    self.stats.records_per_second = record_count / self.stats.elapsed_seconds if self.stats.elapsed_seconds > 0 else 0
                    yield batch
                    batch = []

                if wf_count % self.config.log_interval == 0:
                    self.stats.total_records = record_count
                    self.stats.elapsed_seconds = time.time() - start
                    self.stats.records_per_second = record_count / self.stats.elapsed_seconds if self.stats.elapsed_seconds > 0 else 0

        if batch:
            yield batch

        self.stats.total_records = record_count
        self.stats.elapsed_seconds = time.time() - start
        self.stats.records_per_second = record_count / self.stats.elapsed_seconds if self.stats.elapsed_seconds > 0 else 0

    def run_with_balancing(self) -> BalanceResult:
        """Run the pipeline and balance the resulting dataset.

        Collects all records from the pipeline run and applies balancing
        across configured dimensions if enabled.

        Returns:
            BalanceResult with balanced records and dimension counts.
        """
        all_records: List[SFTRecord] = []
        for batch in self.run():
            all_records.extend(batch)
        if self.config.balance_enabled and all_records:
            balancer = BalancerEngine(BalancerConfig(seed=self.config.seed))
            result = balancer.balance(all_records, self.config.balance_dimensions)
            return result
        return BalanceResult(records=all_records, original_counts={}, balanced_counts={})

    def run_pipeline(self, output_path: Optional[str] = None) -> PipelineStats:
        """Run the full pipeline and write results to disk.

        Executes record generation, writes to the output file in JSONL
        format, optionally writes balancing statistics, and returns
        aggregate pipeline statistics.

        Args:
            output_path: Path for the output file; uses config default if omitted.

        Returns:
            PipelineStats with final execution statistics.
        """
        path = output_path or self.config.sft_output
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        self.quality.reset()
        self._seen_sigs.clear()

        with open(path, 'w', encoding='utf-8') as f:
            for batch in self.run():
                for rec in batch:
                    f.write(json.dumps(rec.to_dict(), default=str) + '\n')

        if self.config.balance_enabled:
            self._write_stats(path)

        return self.stats

    def _write_stats(self, path: str):
        stats_path = path.replace('.jsonl', '_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(self.stats.to_dict(), f, indent=2)

    def get_stats(self) -> PipelineStats:
        """Get the current pipeline execution statistics.

        Returns:
            PipelineStats with accumulated execution data.
        """
        return self.stats
