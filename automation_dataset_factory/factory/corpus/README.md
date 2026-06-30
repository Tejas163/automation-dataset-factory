# Corpus

End-to-end repository ingestion pipeline that scans, clones, detects technologies, extracts workflows, and generates knowledge representations. Orchestrates a pipeline of ingest components to build a structured corpus from public and private RPA repositories.

## Major Classes

- **CorpusPipeline**: Main orchestrator that coordinates RepositoryScanner, RepositoryFetcher, TechnologyDetector, WorkflowExtractor, DocExtractor, KnowledgeExtractionEngine, CheckpointManager, RepositoryCleanup, and DiskMonitor
- **CorpusConfig**: Configuration for repository scan/fetch, detection, extraction, knowledge extraction, checkpoints, cleanup, and parallel workers
- **CorpusStats**: Statistics dataclass for tracking pipeline progress

## Extension Points

- CorpusPipeline.steps are configurable — steps can be added, removed, or reordered
- TechnologyDetector and KnowledgeExtractionEngine can be extended for new detection and extraction capabilities

## Design Notes

- All repository processing is parallelized via ThreadPoolExecutor with configurable max_workers
- Checkpoint/resume is built in through CheckpointManager
- Repository cleanup and disk monitoring ensure fault-tolerant long-running execution
- Each step in the pipeline writes to a persistent knowledge store for downstream use
