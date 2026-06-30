import os
import sys
import time
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata, Workflow
from ..checkpoints.engine import CheckpointManager, CheckpointState, CheckpointStats
from ..storage.manager import DiskManager, StorageLimits
from ..repositories.fetcher import RepositoryFetcher, RepoSource, FetchResult
from ..ingest.scanner import RepositoryScanner
from ..ingest.detector import TechnologyDetector
from ..ingest.extractor import WorkflowExtractor
from ..ingest.doc_extractor import DocExtractor
from ..parsers import ParserRegistry
from ..instructions.generators import InstructionEngine, SFT_TASK_TEMPLATES
from ..quality.scorer import QualityScorer, QualityConfig
from ..curriculum.assigner import CurriculumAssigner, CurriculumLevel
from ..streaming.writer import StreamWriter, StreamStats
from ..streaming.worker import ParallelWorker, WorkerResult
from ..cleanup.cleanup import RepositoryCleanup
from ..cleanup.monitor import DiskMonitor, DiskStatus
from ..knowledge import KnowledgeExtractionEngine, KnowledgeExtractionResult
from .config import CorpusConfig


@dataclass
class CorpusProgress:
    """Tracks progress metrics during corpus pipeline execution.

    Attributes:
        repos_processed: Number of repositories successfully processed.
        repos_failed: Number of repositories that failed processing.
        repos_skipped: Number of repositories skipped.
        workflows_found: Total workflows discovered across all repos.
        records_generated: Total SFT records generated.
        records_written: Total records written to output.
        records_quality_rejected: Records that failed quality scoring.
        records_deduped: Records removed by deduplication.
        start_time: Unix timestamp when processing started.
        elapsed: Total elapsed time in seconds.
        records_per_second: Throughput rate of records written.
    """
    repos_processed: int = 0
    repos_failed: int = 0
    repos_skipped: int = 0
    workflows_found: int = 0
    records_generated: int = 0
    records_written: int = 0
    records_quality_rejected: int = 0
    records_deduped: int = 0
    start_time: float = 0.0
    elapsed: float = 0.0
    records_per_second: float = 0.0


class CorpusPipeline:
    def __init__(self, config: CorpusConfig):
        """Initialize the corpus pipeline with configuration.

        Sets up all components including disk management, repository fetching,
        scanning, technology detection, extraction, instruction generation,
        quality scoring, curriculum assignment, streaming output, cleanup,
        disk monitoring, checkpointing, and knowledge extraction.

        Args:
            config: Configuration object for corpus processing.
        """
        self.config = config
        self.progress = CorpusProgress()

        limits = StorageLimits(
            max_workspace_bytes=config.workspace.max_size_gb * 1024 ** 3,
            max_repo_bytes=config.workspace.max_repo_size_gb * 1024 ** 3,
            max_cache_bytes=config.workspace.max_cache_gb * 1024 ** 3,
            min_free_bytes=config.workspace.min_free_disk_gb * 1024 ** 3,
        )
        self.disk = DiskManager(
            workspace_path=config.workspace.path,
            limits=limits,
        )
        self.fetcher = RepositoryFetcher(
            workspace_path=config.workspace.path,
            max_size_bytes=config.workspace.max_repo_size_gb * 1024 ** 3,
            shallow_depth=config.processing.shallow_clone_depth,
            sparse_checkout=config.processing.sparse_checkout,
            branches=config.filters.branches,
            max_retries=config.processing.max_retries_per_repo,
            retry_delay=config.processing.retry_delay_seconds,
        )
        self.scanner = RepositoryScanner(
            exclude_patterns=config.filters.exclude_patterns,
            max_file_size_mb=config.filters.max_file_size_mb,
        )
        self.detector = TechnologyDetector(
            min_confidence=config.technologies.min_confidence,
            enabled_technologies=config.technologies.enabled,
        )
        self.extractor = WorkflowExtractor(
            max_workflows_per_repo=config.dataset.max_records_per_repo,
        )
        self.doc_extractor = DocExtractor(
            max_doc_pairs=config.dataset.max_records_per_repo // 2,
        )
        self.instruction_engine = InstructionEngine(seed=42)
        self.quality_scorer = QualityScorer(QualityConfig())
        self.curriculum_assigner = CurriculumAssigner()
        self.writer = StreamWriter(
            output_path=config.dataset.output,
            fmt=config.dataset.format,
            batch_size=100,
        )
        self.cleanup = RepositoryCleanup(
            workspace_path=config.workspace.path,
            cleanup_on_exit=config.workspace.cleanup_on_exit,
        )
        self.monitor = DiskMonitor(
            workspace_path=config.workspace.path,
            min_free_gb=config.workspace.min_free_disk_gb,
            pause_threshold_gb=config.workspace.min_free_disk_gb * 0.5,
        )
        self.checkpointer = CheckpointManager(
            path=config.checkpoint.path,
        )
        self._seen_signatures: Set[str] = set()
        self._lock = threading.Lock()
        self.knowledge_engine = KnowledgeExtractionEngine(
            max_apis=50, max_errors=100, max_sections=100, max_examples=50,
        )

    def run_from_list(self, list_path: str) -> CorpusProgress:
        """Run the pipeline using a file containing repository URLs.

        Loads the list of repository URLs from a file and processes them.

        Args:
            list_path: Path to a file with one repository URL per line.

        Returns:
            CorpusProgress with final processing statistics.
        """
        urls = self._load_repo_list(list_path)
        return self.run(urls)

    def run(self, repo_sources: List[str]) -> CorpusProgress:
        """Execute the corpus pipeline on the given repository sources.

        Processes each repository URL through the full pipeline: fetching,
        scanning, technology detection, workflow extraction, instruction
        generation, quality scoring, deduplication, and writing. Supports
        checkpointing and disk monitoring throughout.

        Args:
            repo_sources: List of repository URLs to process.

        Returns:
            CorpusProgress with final processing statistics.
        """
        self.progress.start_time = time.time()
        self.monitor.start()

        state = self.checkpointer.load()
        if state:
            self._seen_signatures = set(state.processed_hashes)
        else:
            state = CheckpointState()

        unprocessed = self.checkpointer.get_unprocessed(repo_sources)
        if not unprocessed:
            unprocessed = [u for u in repo_sources if not self.checkpointer.is_processed(u)]

        total = len(unprocessed)

        for idx, url in enumerate(unprocessed):
            self.monitor.wait_if_low()
            self._log_progress(idx, total)

            try:
                self._process_single_repo(url)
                self.checkpointer.mark_processed(url)
            except Exception as e:
                self.checkpointer.mark_failed(url, str(e))
                self.progress.repos_failed += 1

            if self.config.checkpoint.auto_save:
                if (idx + 1) % self.config.processing.checkpoint_interval == 0:
                    self._save_checkpoint()

        self.writer.flush()
        self._save_checkpoint()
        self.monitor.stop()
        self.cleanup.cleanup_all()

        self.progress.elapsed = time.time() - self.progress.start_time
        if self.progress.elapsed > 0:
            self.progress.records_per_second = self.progress.records_written / self.progress.elapsed

        return self.progress

    def _process_single_repo(self, url: str):
        result = self.fetcher.fetch(url)
        if not result or not result.success:
            self.progress.repos_skipped += 1
            return

        repo_path = result.repo_path
        self.cleanup.track(repo_path)

        try:
            scan_result = self.scanner.scan(repo_path)
            if scan_result.is_toy:
                self.progress.repos_skipped += 1
                return

            technologies = self.detector.detect(repo_path, scan_result.all_files)
            if not technologies:
                self.progress.repos_skipped += 1
                return

            self.progress.repos_processed += 1

            parse_results = list(self.extractor.extract(repo_path, scan_result.all_files, technologies))
            self.progress.workflows_found += len(parse_results)

            for parse_result in parse_results:
                try:
                    wf = parse_result.workflow
                    wf_id = str(uuid4())
                    wf_dict = wf.to_dict()
                    backend_code = {parse_result.technology: parse_result.raw_content}

                    records = list(self.instruction_engine.generate_for_family(
                        wf, next(iter(self.instruction_engine._build_generators())).task_family,
                        backend_code, None
                    ))

                    for record in records[:self.config.dataset.max_records_per_repo]:
                        difficulty_record = self._apply_quality_and_curriculum(record, wf)
                        if difficulty_record:
                            self.writer.write(difficulty_record)
                            self.progress.records_written += 1
                except Exception:
                    self.progress.records_quality_rejected += 1

            doc_pairs = self.doc_extractor.extract(repo_path, scan_result.all_files)
            doc_records = self.doc_extractor.generate_sft_records(
                doc_pairs, backend=next(iter(technologies.keys())) if technologies else ""
            )
            for doc_record in doc_records:
                self.writer.write(doc_record)
                self.progress.records_written += 1

            try:
                parse_results_list = list(parse_results)
                workflows_for_knowledge = [pr.workflow for pr in parse_results_list if hasattr(pr, 'workflow')]
                for ctx in self.knowledge_engine.extract_all(
                    repo_path, scan_result.all_files, technologies, workflows_for_knowledge
                ):
                    if isinstance(ctx, KnowledgeExtractionResult):
                        for record_attr, count_attr in [
                            ("api_records", "apis_found"),
                            ("pattern_records", "patterns_found"),
                            ("error_records", "errors_found"),
                            ("config_records", "configs_found"),
                            ("doc_records", "docs_found"),
                            ("example_records", "examples_found"),
                        ]:
                            setattr(self.progress, f"knowledge_{record_attr}",
                                    getattr(self.progress, f"knowledge_{record_attr}", 0) + getattr(ctx, record_attr, 0))
                    else:
                        self.writer.write(ctx)
                        self.progress.records_written += 1
            except Exception:
                self.progress.records_quality_rejected += 1

            self.progress.records_generated = self.progress.records_written

        except Exception:
            raise
        finally:
            self.cleanup.remove(repo_path)

    def _apply_quality_and_curriculum(self, record: SFTRecord, workflow: Workflow) -> Optional[SFTRecord]:
        score = self.quality_scorer.score_record(record)
        if not self.quality_scorer.is_acceptable(score, self.config.dataset.quality_threshold):
            self.progress.records_quality_rejected += 1
            return None
        record.metadata.quality_score = score.overall

        sig = f"{record.instruction[:100]}|{record.output[:100]}|{record.task}"
        with self._lock:
            if sig in self._seen_signatures:
                self.progress.records_deduped += 1
                return None
            self._seen_signatures.add(sig)

        level = self.curriculum_assigner.assign_record(record)
        record.metadata.curriculum_level = level.value
        record.difficulty = level.value

        return record

    def resume(self, repo_sources: List[str]) -> CorpusProgress:
        """Resume pipeline execution from a saved checkpoint.

        Loads the checkpoint state and processes only repositories that
        were not previously completed or failed.

        Args:
            repo_sources: Full list of repository URLs to process.

        Returns:
            CorpusProgress with updated processing statistics.
        """
        state = self.checkpointer.load()
        if state:
            unprocessed = [u for u in repo_sources if u not in state.processed_urls]
            print(f"Resuming from checkpoint: {len(state.processed_urls)} processed, "
                  f"{len(state.failed_urls)} failed, {len(unprocessed)} remaining")
            return self.run(unprocessed)
        else:
            print("No checkpoint found, starting fresh")
            return self.run(repo_sources)

    def _save_checkpoint(self):
        try:
            self.checkpointer.save()
        except Exception:
            pass

    def _log_progress(self, current: int, total: int):
        elapsed = time.time() - self.progress.start_time if self.progress.start_time else 0
        rate = self.progress.records_written / elapsed if elapsed > 0 else 0
        print(f"[{current}/{total}] repos | "
              f"processed: {self.progress.repos_processed} | "
              f"failed: {self.progress.repos_failed} | "
              f"skipped: {self.progress.repos_skipped} | "
              f"workflows: {self.progress.workflows_found} | "
              f"records: {self.progress.records_written} "
              f"({rate:.1f} rec/s)", flush=True)

    def _load_repo_list(self, path: str) -> List[str]:
        urls = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)
        return urls

    def generate_records_from_repo(self, url: str,
                                    source: RepoSource = RepoSource.GIT) -> Iterator[SFTRecord]:
        """Generate SFT records from a single repository.

        Fetches, scans, detects technologies, extracts workflows, and
        yields quality-scored and curriculum-assigned SFT records for
        the given repository.

        Args:
            url: Repository URL or path.
            source: Source type (git, local, zip).

        Yields:
            SFTRecord instances for each valid workflow found.
        """
        result = self.fetcher.fetch(url, source=source)
        if not result or not result.success:
            return
        repo_path = result.repo_path
        try:
            scan_result = self.scanner.scan(repo_path)
            if scan_result.is_toy:
                return
            technologies = self.detector.detect(repo_path, scan_result.all_files)
            parse_results = list(self.extractor.extract(repo_path, scan_result.all_files, technologies))
            for parse_result in parse_results:
                wf = parse_result.workflow
                wf_id = str(uuid4())
                wf_dict = wf.to_dict()
                for record in self.instruction_engine.generate_all(wf):
                    adjusted = self._apply_quality_and_curriculum(record, wf)
                    if adjusted:
                        yield adjusted
        finally:
            self.cleanup.remove(repo_path)
