from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CorpusWorkspace:
    """Configuration for corpus workspace storage.

    Attributes:
        path: Filesystem path to the workspace directory.
        max_size_gb: Maximum workspace size in gigabytes.
        max_repo_size_gb: Maximum size per individual repository.
        max_cache_gb: Maximum cache size in gigabytes.
        min_free_disk_gb: Minimum free disk space required.
        cleanup_on_exit: Whether to clean up workspace on pipeline exit.
    """
    path: str = "workspace/corpus"
    max_size_gb: int = 20
    max_repo_size_gb: int = 2
    max_cache_gb: int = 5
    min_free_disk_gb: int = 2
    cleanup_on_exit: bool = True


@dataclass
class CorpusProcessing:
    """Configuration for corpus processing behavior.

    Attributes:
        workers: Number of parallel worker threads.
        checkpoint_interval: Number of repos between checkpoints.
        max_retries_per_repo: Maximum fetch retry attempts per repo.
        retry_delay_seconds: Delay between retry attempts in seconds.
        shallow_clone_depth: Git shallow clone depth.
        sparse_checkout: Whether to use sparse git checkout.
    """
    workers: int = 4
    checkpoint_interval: int = 1
    max_retries_per_repo: int = 3
    retry_delay_seconds: float = 5.0
    shallow_clone_depth: int = 1
    sparse_checkout: bool = True


@dataclass
class CorpusFilters:
    """Configuration for repository filtering.

    Attributes:
        max_repos: Maximum number of repos to process (0 = unlimited).
        min_stars: Minimum GitHub stars required.
        licenses: Allowed repository licenses.
        exclude_licenses: Licenses to exclude.
        branches: Git branches to check out.
        max_file_size_mb: Maximum individual file size in MB.
        exclude_patterns: Glob patterns for files to exclude.
    """
    max_repos: int = 0
    min_stars: int = 0
    licenses: List[str] = field(default_factory=list)
    exclude_licenses: List[str] = field(default_factory=list)
    branches: List[str] = field(default_factory=lambda: ["main", "master"])
    max_file_size_mb: int = 10
    exclude_patterns: List[str] = field(default_factory=lambda: [
        ".git/", "__pycache__/", "node_modules/", "*.png", "*.jpg",
        "*.svg", "*.zip", "*.tar.gz", "*.mp4", "*.avi",
    ])


@dataclass
class CorpusTechnologies:
    """Configuration for technology detection.

    Attributes:
        enabled: List of enabled automation technology names.
        min_confidence: Minimum confidence threshold for detection.
    """
    enabled: List[str] = field(default_factory=lambda: [
        "cloudslang", "github_actions", "gitlab_ci", "azure_devops",
        "jenkins", "terraform", "ansible", "kubernetes", "docker_compose",
        "dockerfile", "temporal", "langgraph", "crewai", "camunda",
        "airflow", "prefect", "dagster", "uipath", "robocorp",
        "openai_agents", "stackstorm",
    ])
    min_confidence: float = 0.3


@dataclass
class CorpusDataset:
    """Configuration for dataset output.

    Attributes:
        format: Output format (jsonl, parquet, etc.).
        output: Path to the output dataset file.
        benchmark_output: Directory for benchmark outputs.
        generate_benchmarks: Whether to generate benchmark data.
        quality_threshold: Minimum quality score to accept records.
        max_records_per_repo: Maximum records per repository.
        task_families: Optional list of task families to filter by.
    """
    format: str = "jsonl"
    output: str = "datasets/corpus_sft.jsonl"
    benchmark_output: str = "benchmarks/corpus/"
    generate_benchmarks: bool = True
    quality_threshold: float = 0.3
    max_records_per_repo: int = 200
    task_families: List[str] = field(default_factory=list)


@dataclass
class CorpusCheckpoint:
    """Configuration for checkpoint persistence.

    Attributes:
        path: Filesystem path for checkpoint storage.
        auto_save: Whether to automatically save checkpoints.
        keep_last: Number of recent checkpoints to retain.
    """
    path: str = "checkpoints/corpus"
    auto_save: bool = True
    keep_last: int = 5


@dataclass
class CorpusLogging:
    """Configuration for pipeline logging.

    Attributes:
        level: Logging level (INFO, DEBUG, etc.).
        log_interval: Number of repos between progress log messages.
    """
    level: str = "INFO"
    log_interval: int = 10


@dataclass
class CorpusConfig:
    """Top-level configuration for the corpus pipeline.

    Groups all sub-configurations for workspace, processing, filters,
    technologies, dataset, checkpoint, and logging settings.

    Attributes:
        workspace: Workspace storage configuration.
        processing: Processing behavior configuration.
        filters: Repository and file filtering configuration.
        technologies: Technology detection configuration.
        dataset: Dataset output configuration.
        checkpoint: Checkpoint persistence configuration.
        logging: Logging configuration.
    """
    workspace: CorpusWorkspace = field(default_factory=CorpusWorkspace)
    processing: CorpusProcessing = field(default_factory=CorpusProcessing)
    filters: CorpusFilters = field(default_factory=CorpusFilters)
    technologies: CorpusTechnologies = field(default_factory=CorpusTechnologies)
    dataset: CorpusDataset = field(default_factory=CorpusDataset)
    checkpoint: CorpusCheckpoint = field(default_factory=CorpusCheckpoint)
    logging: CorpusLogging = field(default_factory=CorpusLogging)

    @classmethod
    def from_yaml(cls, path: str) -> "CorpusConfig":
        """Create a CorpusConfig from a YAML configuration file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A new CorpusConfig instance with values from the YAML file,
            or a default config if loading fails.
        """
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return cls._from_dict(data)
        except Exception:
            return cls()

    @classmethod
    def _from_dict(cls, data: dict) -> "CorpusConfig":
        cfg = cls()
        if not data:
            return cfg
        ws = data.get("workspace", {})
        cfg.workspace = CorpusWorkspace(
            path=ws.get("path", cfg.workspace.path),
            max_size_gb=ws.get("max_size_gb", cfg.workspace.max_size_gb),
            max_repo_size_gb=ws.get("max_repo_size_gb", cfg.workspace.max_repo_size_gb),
            max_cache_gb=ws.get("max_cache_gb", cfg.workspace.max_cache_gb),
            min_free_disk_gb=ws.get("min_free_disk_gb", cfg.workspace.min_free_disk_gb),
            cleanup_on_exit=ws.get("cleanup_on_exit", cfg.workspace.cleanup_on_exit),
        )
        proc = data.get("processing", {})
        cfg.processing = CorpusProcessing(
            workers=proc.get("workers", cfg.processing.workers),
            checkpoint_interval=proc.get("checkpoint_interval", cfg.processing.checkpoint_interval),
            max_retries_per_repo=proc.get("max_retries_per_repo", cfg.processing.max_retries_per_repo),
            retry_delay_seconds=proc.get("retry_delay_seconds", cfg.processing.retry_delay_seconds),
            shallow_clone_depth=proc.get("shallow_clone_depth", cfg.processing.shallow_clone_depth),
            sparse_checkout=proc.get("sparse_checkout", cfg.processing.sparse_checkout),
        )
        flt = data.get("filters", {})
        cfg.filters = CorpusFilters(
            max_repos=flt.get("max_repos", cfg.filters.max_repos),
            min_stars=flt.get("min_stars", cfg.filters.min_stars),
            licenses=flt.get("licenses", cfg.filters.licenses),
            exclude_licenses=flt.get("exclude_licenses", cfg.filters.exclude_licenses),
            branches=flt.get("branches", cfg.filters.branches),
            max_file_size_mb=flt.get("max_file_size_mb", cfg.filters.max_file_size_mb),
            exclude_patterns=flt.get("exclude_patterns", cfg.filters.exclude_patterns),
        )
        tech = data.get("technologies", {})
        cfg.technologies = CorpusTechnologies(
            enabled=tech.get("enabled", cfg.technologies.enabled),
            min_confidence=tech.get("min_confidence", cfg.technologies.min_confidence),
        )
        ds = data.get("dataset", {})
        cfg.dataset = CorpusDataset(
            format=ds.get("format", cfg.dataset.format),
            output=ds.get("output", cfg.dataset.output),
            benchmark_output=ds.get("benchmark_output", cfg.dataset.benchmark_output),
            generate_benchmarks=ds.get("generate_benchmarks", cfg.dataset.generate_benchmarks),
            quality_threshold=ds.get("quality_threshold", cfg.dataset.quality_threshold),
            max_records_per_repo=ds.get("max_records_per_repo", cfg.dataset.max_records_per_repo),
            task_families=ds.get("task_families", cfg.dataset.task_families),
        )
        cp = data.get("checkpoint", {})
        cfg.checkpoint = CorpusCheckpoint(
            path=cp.get("path", cfg.checkpoint.path),
            auto_save=cp.get("auto_save", cfg.checkpoint.auto_save),
            keep_last=cp.get("keep_last", cfg.checkpoint.keep_last),
        )
        lg = data.get("logging", {})
        cfg.logging = CorpusLogging(
            level=lg.get("level", cfg.logging.level),
            log_interval=lg.get("log_interval", cfg.logging.log_interval),
        )
        return cfg
