# Architecture

## Overview

Automation Dataset Factory follows a compiler pipeline architecture. Raw task descriptions and automation intents are compiled through multiple stages to produce validated, platform-specific automation workflows. The architecture is designed for extensibility, streaming, and deterministic reproducibility.

## IR-First Design Philosophy

The Intermediate Representation (IR) is the central abstraction in the architecture. Every workflow, regardless of its eventual target platform, is first constructed as a canonical IR DAG. This design provides:

- **Platform independence**: Training data captures automation semantics, not platform syntax.
- **Cross-platform training**: A model trained on IR-based data can generate code for any supported backend.
- **Unified validation**: Validation rules operate on the IR once, benefiting all backends.
- **Simplified backend development**: New platforms only require IR-to-platform code generation, not full pipeline reimplementation.

The IR model consists of a `Workflow` containing a DAG of `Node` objects connected by `Edge` objects. Nodes represent actions (tasks, conditions, loops, etc.) and edges represent control flow (sequence, conditional branches, parallel fan-out, error handling, etc.).

## Pipeline Stages

The generation pipeline follows six stages:

```
Raw Task/Prompt
    |
    v
[1. Planning] -- Ontology-driven step decomposition
    |
    v
[2. IR Construction] -- Canonical Workflow DAG
    |
    v
[3. Semantic Graph] -- Role-based semantic enrichment
    |
    v
[4. Backend Generation] -- Platform-specific code generation
    |
    v
[5. Validation] -- Schema, graph, IR, and platform validation
    |
    v
[6. Repair] -- Automatic error correction for failed validations
    |
    v
[7. Export] -- JSONL, Parquet, CSV, SQLite, Arrow, DuckDB
```

### Stage 1: Planning

The `WorkflowPlanner` takes a task description and decomposes it into a sequence of steps using domain ontology. The planner supports multiple strategies:

- **template_only**: Uses predefined workflow templates from the template engine.
- **mutation_only**: Starts from random workflows and applies mutations.
- **planning_only**: Generates from scratch using ontology-driven planning.
- **balanced**: Mixes templates, mutations, and planning in configurable proportions.

### Stage 2: IR Construction

The IR is constructed as a `Workflow` object with:

- Nodes representing individual actions (33 node types).
- Edges representing control flow (14 edge types).
- Configuration objects for retry, timeout, loops, parallel execution, compensation, and human approval.
- Metadata including domain, difficulty, backend target, and dataset type.

### Stage 3: Semantic Graph

The semantic graph layer enriches the IR with:

- Role-based semantic analysis for each node.
- Data flow analysis between nodes.
- Dependency graph construction.
- Pattern detection and annotation.

### Stage 4: Backend Generation

Backend generators convert the IR into platform-specific code. Each backend implements the `BackendPlugin` abstract class with:

- `generate(workflow) -> str`: Convert IR to platform code.
- `validate(workflow) -> List[ValidationResult]`: Platform-specific validation.

### Stage 5: Validation

Multiple validation layers check correctness:

- **Schema validation**: IR structure matches the JSON schema.
- **Graph validation**: DAG is connected, acyclic (except explicit loops), and has valid start/end nodes.
- **IR validation**: Node types, edge types, and configurations are valid.
- **Platform validation**: Backend-specific rules (e.g., UiPath activity compatibility).

### Stage 6: Repair

When validation fails, the repair stage attempts automatic fixes:

- Missing or disconnected nodes are reconnected.
- Invalid configurations are corrected to defaults.
- Unreachable code paths are removed.

### Stage 7: Export

The final stage exports workflows in multiple formats:

- JSONL (line-delimited JSON, default).
- Parquet (columnar, compressed).
- CSV (flat table format).
- SQLite (single-file database).
- Arrow (in-memory columnar format).
- DuckDB (embedded analytical database).

## Module Map

The factory consists of 47 modules under `automation_dataset_factory/factory/`:

### Core Data Model

| Module | Path | Description |
|--------|------|-------------|
| ir | `factory/ir/` | Intermediate Representation: `Workflow`, `Node`, `Edge`, `NodeType`, `EdgeType`, schema, visitor, walker, transformer |
| semantic | `factory/semantic/` | Semantic role analysis and pattern detection on IR graphs |

### Generation Engine

| Module | Path | Description |
|--------|------|-------------|
| planning | `factory/planning/` | Ontology-driven workflow planning with multiple strategies |
| templates | `factory/templates/` | Workflow template engine with 10+ predefined templates |
| mutation | `factory/mutation/` | 10+ mutation types for data diversity (add, remove, transform, combine, etc.) |
| synthesis | `factory/synthesis/` | Orchestration engine combining planning, templates, and mutations |
| graph | `factory/graph/` | DAG construction, traversal, and manipulation utilities |

### Ontology & Knowledge

| Module | Path | Description |
|--------|------|-------------|
| ontology | `factory/ontology/` | YAML-based domain ontology loader and manager |
| knowledge | `factory/knowledge/` | V15 knowledge extraction from code repositories |
| llm | `factory/llm/` | LLM client for generation and paraphrasing |
| instructions | `factory/instructions/` | Instruction generation for SFT records |

### Validation

| Module | Path | Description |
|--------|------|-------------|
| validators | `factory/validators/` | Schema, graph, IR, and platform validators |

### Pipeline

| Module | Path | Description |
|--------|------|-------------|
| pipeline | `factory/pipeline/` | V13 production pipeline engine connecting all stages |
| corpus | `factory/corpus/` | V14 streaming corpus builder pipeline configuration |
| production | `factory/production/` | V16 manifest-driven production dataset builder |
| datasets | `factory/datasets/` | V21 enterprise dataset builders (SFT, DPO, ORPO, KTO, GRPO, RLVR, EVAL) |

### Streaming & I/O

| Module | Path | Description |
|--------|------|-------------|
| streaming | `factory/streaming/` | Streaming readers, writers, and parallel workers |
| exporters | `factory/exporters/` | Multi-format exporters (JSONL, Parquet, CSV, SQLite) |
| storage | `factory/storage/` | Disk management, storage limits, and monitoring |
| checkpoints | `factory/checkpoints/` | Checkpoint manager for interrupted operation resume |
| cleanup | `factory/cleanup/` | Repository cleanup and temporary file management |

### Quality & Curriculum

| Module | Path | Description |
|--------|------|-------------|
| quality | `factory/quality/` | Quality scoring and filtering for SFT records |
| curriculum | `factory/curriculum/` | Curriculum level assignment (BEGINNER to EXPERT) |
| balancer | `factory/balancer/` | Class balancing across domain, difficulty, and task family |
| benchmarks | `factory/benchmarks/` | Held-out benchmark dataset generation |
| metrics | `factory/metrics/` | Workflow quality and complexity metrics collection |

### Repository Ingestion

| Module | Path | Description |
|--------|------|-------------|
| ingest | `factory/ingest/` | Repository scanning, technology detection, workflow extraction |
| repositories | `factory/repositories/` | Repository fetching (git, local, zip, list) |

### Execution & Replay

| Module | Path | Description |
|--------|------|-------------|
| execution | `factory/execution/` | Workflow execution engine for validation |
| replay | `factory/replay/` | Deterministic replay for debugging and analysis |

### Parsers (Code Analysis)

| Module | Path | Description |
|--------|------|-------------|
| parsers | `factory/parsers/` | 18 parsers for different automation technologies (CloudSlang, UiPath, LangGraph, Camunda, Temporal, CrewAI, OpenAI Agents, Ansible, Airflow, Prefect, Dagster, GitHub Actions, GitLab CI, Jenkins, Docker, Docker Compose, Kubernetes, Terraform, Azure DevOps, StackStorm, Robocorp) |

### Visualization

| Module | Path | Description |
|--------|------|-------------|
| visualization | `factory/visualization/` | Mermaid, GraphViz, and text-based workflow renderers |

### Plugin System

| Module | Path | Description |
|--------|------|-------------|
| plugins | `factory/plugins/` | Plugin manager and backend plugins |
| plugins/backends | `factory/plugins/backends/` | Individual backend implementations (cloudslang, uipath, langgraph, camunda, temporal, crewai, openai_agents) |

### Training

| Module | Path | Description |
|--------|------|-------------|
| training | `factory/training/` | Training data preparation (tokenizer, packer, curriculum, dataset builder, mixture, sampling, sequence builder, exporter, statistics, validation, configs) |
| trainer | `factory/trainer/` | Training orchestrator, Unsloth trainer, LoRA merger, GGUF exporter, inference engine, model card generator, quantization, evaluation, benchmarking, curriculum runner, checkpointing, model zoo, configs |

### Evaluation & Flywheel

| Module | Path | Description |
|--------|------|-------------|
| evaluation | `factory/evaluation/` | V19 model evaluation across backends |
| metrics_v19 | `factory/metrics_v19/` | V19 evaluation metrics collector |
| error_analysis | `factory/error_analysis/` | Error pattern analysis on evaluation results |
| hard_examples | `factory/hard_examples/` | Hard example mining from evaluation failures |
| regeneration | `factory/regeneration/` | Targeted data regeneration based on error analysis |
| flywheel | `factory/flywheel/` | Automated evaluation-to-regeneration flywheel pipeline |

### Experiment Tracking

| Module | Path | Description |
|--------|------|-------------|
| experiments | `factory/experiments/` | Experiment database, run management, artifact tracking, comparison, configuration |
| leaderboard | `factory/leaderboard/` | Model leaderboard with 13 ranking categories |
| reports | `factory/reports/` | Report generation (experiment, training, evaluation) |

### CLI

| Module | Path | Description |
|--------|------|-------------|
| cli | `factory/cli/` | Command-line interface with all commands, configuration management |

## Streaming Architecture

All data pipelines in the framework use streaming rather than batch processing. This design ensures:

- **Constant memory usage**: Datasets of any size can be processed on consumer hardware.
- **Early results**: The first records are available before generation completes.
- **Progress tracking**: Real-time visibility into pipeline progress.
- **Graceful interruption**: Checkpoints enable resume without data loss.

The streaming architecture uses Python generators throughout:

```python
# All generation pipelines yield records incrementally
def generate(self, count=10000) -> Iterator[Workflow]:
    for i in range(count):
        workflow = self._create_workflow(i)
        yield workflow  # Available immediately

# Downstream consumers process records as they arrive
for workflow in engine.generate():
    record = instruction_engine.convert(workflow)
    writer.write(record)
```

## Plugin System Design

The plugin system enables extending the framework with new backend platforms without modifying core code.

### Architecture

```
BackendPlugin (abstract base class)
    |
    +-- CloudSlangBackend
    +-- UiPathBackend
    +-- LangGraphBackend
    +-- CamundaBackend
    +-- TemporalBackend
    +-- CrewAIBackend
    +-- OpenAIAgentsBackend
```

### Plugin Interface

Each backend plugin must implement:

- `name` property: Unique plugin identifier.
- `generate(workflow) -> str`: Convert IR workflow to platform-specific code.
- `validate(workflow) -> List[ValidationResult]`: Platform-specific validation rules.

### Registration

Plugins are auto-discovered from the `plugins/backends/` directory. Manual registration is also supported:

```python
from factory.plugins.manager import PluginManager
pm = PluginManager()
backend = pm.get_backend("cloudslang")
code = backend.generate(workflow)
```

## Configuration Management

Configuration follows a layered approach:

1. **Default values**: Every component has sensible defaults for all parameters.
2. **CLI arguments**: Command-line arguments override defaults at runtime.
3. **Configuration files**: YAML/JSON config files can specify complex configurations.
4. **Programmatic API**: Python constructors accept configuration dataclasses.

```python
# Via CLI
adf generate -n 10000 --strategy balanced --domains cloud devops

# Via config file (YAML)
# config.yaml
num_workflows: 10000
strategy: balanced
domains: [cloud, devops]
```

## Data Flow

```
Repository Sources (git, local, zip)
    |
    v
RepositoryFetcher
    |
    v
Scanner ----> Detector ----> Extractor ----> Instruction Generator
    |                                         |
    v                                         v
Technology Detection                  Quality Scorer
    |
    v
Curriculum Assigner
    |
    v
Stream Writer (JSONL/Parquet/SQLite)
    |
    v
Production Pipeline (V16)
    |-- Manifest-driven scheduling
    |-- Sharding (train/val/test splits)
    |-- Deduplication
    |-- Multi-format export
    |-- Verification and reporting
    |
    v
Training Pipeline (V18)
    |-- Dataset preparation
    |-- Curriculum learning
    |-- LoRA/QLoRA fine-tuning
    |-- Evaluation and benchmarking
    |-- GGUF export
    |
    v
Evaluation Flywheel (V19)
    |-- Model evaluation
    |-- Error analysis
    |-- Hard example mining
    |-- Data regeneration
    |-- Retraining loop
```
