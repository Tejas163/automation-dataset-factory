# Corpus Builder

## Overview

The V14 Streaming Corpus Builder ingests repositories from various sources, auto-detects automation technologies, extracts workflow definitions and knowledge, and produces SFT training records. It is designed for streaming operation at scale, with parallel workers, disk management, checkpointing, and production build capabilities.

## Architecture

```
Repository Sources (git URLs, local paths, ZIP files, list files)
    |
    v
RepositoryFetcher --- clone, copy, or extract repository
    |
    v
Scanner --- enumerate all files in the repository
    |
    v
Detector --- auto-detect automation technologies
    |
    v
Extractor --- extract workflow definitions from source files
    |
    v
Instruction Generator --- convert extracted workflows to SFT records
    |
    v
Quality Scorer --- filter records by quality threshold
    |
    v
Curriculum Assigner --- assign curriculum levels
    |
    v
Stream Writer --- write records to output (JSONL/Parquet/SQLite/DuckDB/Arrow)
```

## Repository Sources

The corpus builder supports four source types:

### Git Repositories

Clone repositories using HTTPS or SSH URLs:

```bash
adf ingest https://github.com/user/repo.git -o corpus_sft.jsonl
adf ingest git@github.com:user/repo.git -o corpus_sft.jsonl
```

Features:
- Shallow clones (depth=1 by default) for speed.
- Configurable max repository size (default 2 GB).
- Automatic cleanup after processing.

### Local Directories

Ingest repositories already on disk:

```bash
adf ingest /path/to/local/repo -o corpus_sft.jsonl
```

### ZIP Files

Ingest repositories packaged as ZIP archives:

```bash
adf ingest repo.zip -o corpus_sft.jsonl
```

### List Files

Batch process multiple repositories using a list file:

```bash
adf corpus repos.txt -o corpus_sft.jsonl
```

List file format (one source per line):

```
https://github.com/user/repo1.git
https://github.com/user/repo2.git
/path/to/local/repo
repo.zip
```

## RepositoryFetcher

Fetches repositories from configured sources:

```python
class RepositoryFetcher:
    def fetch(self, source: str, source_type: RepoSource,
              workspace: str, max_size_gb: float = 2.0,
              shallow: int = 1) -> str:
        # Returns path to fetched repository
```

Supported source types: `git`, `local`, `zip`, `list`.

## Scanner

Enumerates files in a repository directory, filtering by extension and ignoring common non-source directories.

```python
class Scanner:
    def scan(self, repo_path: str) -> List[str]:
        # Returns list of file paths
```

Default exclusion patterns: `.git/`, `__pycache__/`, `node_modules/`, `.venv/`, `venv/`, `dist/`, `build/`, `.tox/`, `.egg-info/`, `*.pyc`, `*.pyo`, `*.so`, `*.dll`, `*.dylib`, images, audio, video.

## Detector

Auto-detects automation technologies present in the repository by analyzing file contents and structure.

```python
class Detector:
    def detect(self, files: List[str], repo_path: str) -> Dict[str, float]:
        # Returns dict of technology -> confidence score
```

### Detection Rules

| Technology | Detection Pattern | Confidence |
|------------|------------------|------------|
| CloudSlang | `.sl` or `.sl.yaml` files with `namespace:` | 0.95 |
| UiPath | `.xaml` files with `<Activity` or `Sequence` | 0.95 |
| LangGraph | `.py` files with `StateGraph` or `StateMachine` | 0.90 |
| Camunda | `.bpmn` files with XML schema | 0.95 |
| Temporal | `.py` files with `@workflow.defn` or `@activity.defn` | 0.90 |
| CrewAI | `.py` files with `Agent(` and `Task(` | 0.85 |
| OpenAI Agents | `.py` files with `Agent` class imports | 0.85 |
| Ansible | `.yml`/`.yaml` with `hosts:` and `tasks:` | 0.90 |
| Airflow | `.py` with `DAG(` or `@dag` | 0.90 |
| Prefect | `.py` with `@flow` or `@task` | 0.85 |
| Dagster | `.py` with `@job` or `@op` | 0.85 |
| GitHub Actions | `.github/workflows/*.yml` | 0.95 |
| GitLab CI | `.gitlab-ci.yml` | 0.95 |
| Jenkins | `Jenkinsfile` | 0.95 |
| Docker | `Dockerfile` | 0.95 |
| Kubernetes | `*.yaml` with `apiVersion:` and `kind:` | 0.85 |
| Terraform | `.tf` files | 0.95 |
| Azure DevOps | `azure-pipelines.yml` | 0.95 |

## Workflow Extraction

The `Extractor` parses workflow files and converts them to IR Workflow objects:

```python
class Extractor:
    def extract_workflows(self, files: List[str],
                          repo_path: str,
                          technologies: Dict[str, float]) -> List[Workflow]:
        # Extracts workflow definitions from files
```

For each detected technology, the appropriate parser is selected. Parsers convert platform-specific formats to IR:

- **CloudSlang Parser**: Parses `.sl`/`.sl.yaml` YAML structures.
- **UiPath Parser**: Parses `.xaml` activity trees.
- **LangGraph Parser**: Parses Python StateGraph definitions.
- **Camunda Parser**: Parses `.bpmn` XML process definitions.
- **Temporal Parser**: Parses Python `@workflow.defn` functions.
- **CrewAI Parser**: Parses Python agent/crew definitions.
- **OpenAI Agents Parser**: Parses Python Agent/tool definitions.
- **Ansible Parser**: Parses YAML playbooks.
- **Airflow Parser**: Parses Python DAG definitions.
- **Prefect Parser**: Parses Python flow definitions.
- **Dagster Parser**: Parses Python job definitions.
- **GitHub Actions Parser**: Parses YAML workflow files.
- **GitLab CI Parser**: Parses `.gitlab-ci.yml`.
- **Jenkins Parser**: Parses Jenkinsfile Groovy.
- **Dockerfile Parser**: Parses Dockerfile instructions.
- **Docker Compose Parser**: Parses docker-compose YAML.
- **Kubernetes Parser**: Parses Kubernetes manifests.
- **Terraform Parser**: Parses `.tf` HCL files.
- **Azure DevOps Parser**: Parses YAML pipeline definitions.

## Knowledge Extraction Integration

After workflow extraction, the `KnowledgeExtractionEngine` (V15) extracts additional knowledge from repository files:

- API calls and SDK usage patterns.
- Error handling and repair strategies.
- Configuration artifacts.
- Documentation and code comments.
- Runnable examples.

This integration enriches the corpus with knowledge-derived SFT records alongside workflow-derived records.

## Parallel Processing with Workers

The corpus builder uses configurable parallel worker pools:

```bash
adf ingest sources... -w 8  # Use 8 parallel workers
```

### Worker Architecture

```
Main Process
    |
    +-- Worker 1: fetch -> scan -> detect -> extract -> write
    +-- Worker 2: fetch -> scan -> detect -> extract -> write
    +-- Worker 3: fetch -> scan -> detect -> extract -> write
    +-- ...
    |
    +-- Progress tracking
    +-- Disk monitoring
    +-- Checkpoint saving
```

Each worker processes one repository at a time. Workers are independent and do not share state, enabling linear scaling with worker count.

### Resource Limits

- **Max repository size**: Workers skip repos exceeding the configured maximum (default 2 GB).
- **Max workspace size**: Total workspace is limited (default 20 GB).
- **Max records per repo**: Prevents single repos from dominating (default 200).

## Streaming I/O

### Readers

Streaming readers consume records from various formats:

- `read_jsonl(path)`: Stream records from JSONL file.
- `peek_jsonl(path)`: Read first record without consuming stream.
- `count_jsonl(path)`: Count records in JSONL file.
- `stream_records(path)`: Generic streaming reader.

### Writers

Streaming writers produce records in various formats:

```python
class StreamWriter:
    def __init__(self, path: str, format: str = "jsonl"):
        # Open output stream

    def write(self, record: Dict[str, Any]):
        # Write single record (streaming)

    def write_batch(self, records: List[Dict[str, Any]]):
        # Write batch of records

    def close(self):
        # Flush and close
```

Supported formats:

| Format | Extension | Compression | Use Case |
|--------|-----------|-------------|----------|
| JSONL | .jsonl | None (or gzip) | Default, human-readable |
| Parquet | .parquet | Snappy | Columnar, fast queries |
| SQLite | .db | None | Single-file, indexed |
| DuckDB | .duckdb | None | Analytical queries |
| Arrow | .arrow | None | In-memory, zero-copy |

### Stats

```python
class WriterStats:
    records_written: int
    bytes_written: int
    records_per_second: float
    elapsed_seconds: float
```

## Disk Management

### Storage Limits

The `DiskManager` monitors and enforces workspace storage limits:

```python
class DiskManager:
    def __init__(self, workspace: str, max_size_gb: int = 20):
        self.workspace = workspace
        self.max_bytes = max_size_gb * 1024**3

    def check_available(self) -> float:
        """Returns available space in GB"""

    def is_over_limit(self) -> bool:
        """Returns True if workspace exceeds max size"""
```

### Cleanup

The `RepositoryCleanup` removes processed repositories from the workspace:

```bash
adf clean --workspace workspace/corpus
adf clean --workspace workspace/corpus --all  # Remove everything
```

### Monitoring

```bash
adf storage --workspace workspace/corpus --verbose
```

Output:
```
Workspace: workspace/corpus
Total size: 4.2 GB / 20 GB (21%)
Repositories: 24
Oldest: 2024-01-15
Largest: user/repo (850 MB)
```

## Checkpoint/Resume

Long-running corpus ingestion supports checkpointing for graceful interruption and resume.

### Checkpoint Contents

Each checkpoint captures:

- **Completed repositories**: List of successfully processed repos.
- **Current repository**: In-progress repo for resumable sources.
- **Total records**: Running count of records written.
- **Worker state**: Per-worker progress.
- **Configuration**: Pipeline config at start time.

### Checkpoint Operations

```bash
# Show checkpoint status
adf checkpoint show --checkpoint checkpoints/corpus

# View checkpoint history
adf checkpoint list

# Clear all checkpoints
adf checkpoint clear

# Prune old checkpoints (keep newest N)
adf checkpoint prune --keep 5

# Resume from checkpoint
adf resume sources... --checkpoint checkpoints/corpus
```

### Resume Behavior

When resuming:

1. Load latest checkpoint.
2. Skip repos marked as completed in the checkpoint.
3. For in-progress repos, re-process from beginning (idempotent).
4. Continue writing to the same output file (append mode).

## Production Build with Manifest Files (V16)

For production-scale builds, the V16 pipeline extends V14 with manifest-driven processing:

```bash
adf build-production manifest.yaml -o dataset/
```

### Manifest File

The manifest file specifies repository sources and per-repo configuration:

```yaml
# manifest.yaml
repositories:
  - url: https://github.com/user/cloud-automation.git
    source: git
    technologies:
      - cloudslang
      - ansible
    max_records: 500

  - url: /local/path/to/rpa-workflows
    source: local
    technologies:
      - uipath

output_dir: dataset
workspace: workspace/production
checkpoint_path: checkpoints/production
```

## Sharding, Splits, and Formats

After ingestion, the production pipeline provides:

### Sharding

Large datasets are split into shards of configurable size:

```bash
adf production-package intermediate.jsonl -o dataset/ --shard-size 10000
```

Output:
```
dataset/
  shard_00001.jsonl
  shard_00002.jsonl
  shard_00003.jsonl
  ...
```

### Train/Val/Test Splits

```bash
adf split intermediate.jsonl -o dataset/ \
  --train-ratio 0.8 --val-ratio 0.1 --seed 42
```

### Multi-Format Export

```bash
adf production-package intermediate.jsonl -o dataset/ \
  --formats jsonl parquet
```

## Configuration Reference

```yaml
# V14 Corpus Configuration
workspace: workspace/corpus           # Working directory
max_size_gb: 20                       # Max workspace size
max_repo_gb: 2.0                      # Max individual repo size
shallow_clone_depth: 1                # Git shallow clone depth
output_format: jsonl                  # Output format
quality_threshold: 0.3               # Minimum quality score
max_records_per_repo: 200             # Max records from single repo
checkpoint_enabled: true              # Enable checkpointing
checkpoint_path: checkpoints/corpus   # Checkpoint directory
checkpoint_frequency: 10              # Checkpoint every N repos
enabled_technologies: []              # Auto-detect all when empty
parallel_workers: 4                   # Number of workers
cleanup_after_processing: true        # Delete repos after processing

# Technology-specific settings
technologies:
  cloudslang:
    file_patterns: ["*.sl", "*.sl.yaml"]
  uipath:
    file_patterns: ["*.xaml"]
    workflow_tag: "Sequence"
  langgraph:
    file_patterns: ["*.py"]
    class_pattern: "StateGraph"
```
