# Changelog

All notable changes to the Automation Dataset Factory are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-06-30

First public release. Consolidates ten research iterations (V12–V21 internal
versioning) into a single stable, documented, and production-ready framework.

### Added

- **Public documentation suite** — 14 comprehensive docs covering architecture,
  dataset pipeline, training pipeline, knowledge extraction, corpus builder,
  backend plugins, CLI reference, FAQ, troubleshooting, performance,
  developer guide, and research foundation. (21,000+ lines)
- **MkDocs material site** — Fully themed documentation website with API
  reference, dark/light mode, search, and responsive layout.
- **8 Mermaid architecture diagrams** — overall architecture, workflow
  generation, knowledge extraction, training pipeline, plugin architecture,
  evaluation pipeline, corpus ingestion, dataset lifecycle.
- **8 SVG rendered diagrams** — Vector visualizations with embedded Mermaid
  source for all architecture diagrams.
- **6 example walkthroughs** — Generation, training, knowledge extraction,
  corpus building, CLI usage, and Python API examples.
- **49 folder-level READMEs** — Purpose, class overview, extension points,
  and design notes for every package directory.
- **8 GitHub community standards** — Issue templates (bug, feature, question),
  pull request template, code of conduct, contributing guide, security
  policy, discussion template.
- **Google-style docstrings** — Full API documentation across all public
  classes and functions (~120+ files).
- **MODEL_CARD.md** — Comprehensive model card with motivation, domains,
  backends, training methods, datasets, benchmarks, ethics, and citation.
- **CHANGELOG.md** — This file.
- **MIGRATION_GUIDE.md** — Migration paths from internal/research versions.

### Changed

- **pyproject.toml** — Enhanced metadata (classifiers, keywords, URLs),
  added `[docs]` and `[all]` optional-dependencies sections.
- **CLI help text** — All 36+ subparsers updated with descriptive help,
  description, and epilog strings. No flags, arguments, or logic modified.
- **README.md** — Complete rewrite with 15 sections: motivation, features,
  architecture diagram, supported platforms/datasets/pipelines tables,
  installation, quick start, CLI reference, roadmap, benchmarks, repo
  structure tree, contribution guide, license.
- **Version numbering** — Transitioned from internal V12–V21 research
  versioning to semantic versioning. V21.0.0 internal becomes 1.0.0 public.

### Fixed

- No functional bugs fixed. This release is documentation, presentation,
  and configuration only. All existing V12–V21 generation, training, and
  pipeline logic is unchanged.

---

## [21.0.0] — 2026-06-XX

Internal research release. Enterprise LLM dataset builders for 7 training
paradigms with streaming, checkpoint/resume, quality filtering, curriculum
learning, deduplication, and class balancing.

### Added

- **V21 Enterprise Dataset Builders** — Specialized builders for SFT, DPO,
  ORPO, KTO, GRPO, RLVR, and Evaluation datasets. Each supports streaming
  output, quality threshold filtering, curriculum learning, deduplication,
  cross-domain/task balancing, and checkpoint/resume.
- **V21 SFT Builder** — Converts workflow IR into instruction-input-output
  tuples. Configurable instruction templates, output formats, and field
  mappings.
- **V21 DPO Builder** — Produces preferred/rejected completion pairs from
  workflow IR with configurable rejection strategies (mutation-based,
  validation-failure-based, complexity-gap-based).
- **V21 ORPO Builder** — Preference pairs with odds-ratio scaling for
  combined SFT + preference alignment.
- **V21 KTO Builder** — Human-aware preference optimization records with
  per-example quality signals.
- **V21 GRPO Builder** — Grouped reward datasets with configurable group
  size and reward function types.
- **V21 RLVR Builder** — Reasoning trace verification records with stepwise
  correctness annotations.
- **V21 Evaluation Builder** — Held-out benchmark datasets stratified by
  domain, difficulty, and backend.

---

## [20.0.0] — 2026-06-XX

Internal research release. Experiment tracking, model zoo, leaderboard, and
comparison reporting infrastructure.

### Added

- **V20 Experiment Tracking** — SQLite-backed experiment database. Create
  experiments with metadata, log training runs with hyperparameters, record
  metrics and loss curves, store checkpoints and artifacts.
- **Model Zoo** — Register trained models with metadata (base model,
  architecture, training config, metrics). Query, filter, and archive models.
- **Leaderboard** — Automatic multi-metric ranking across 13 categories
  (accuracy by backend, instruction following, diversity, etc.). Export to
  markdown, HTML, JSON, CSV.
- **Run Comparison** — Side-by-side comparison of experiment runs across
  metrics, loss curves, and evaluation results.
- **Dataset Registry** — Register datasets in an index with provenance
  tracking (generation config, pipeline version, source repos).
- **Archive/Restore** — Archive completed experiments and restore them for
  later analysis.

---

## [19.0.0] — 2026-05-XX

Internal research release. Automated evaluation flywheel — closed-loop
improvement from evaluation to targeted regeneration.

### Added

- **V19 Automated Evaluation Flywheel** — End-to-end automated improvement
  pipeline: evaluate model across all backends, analyze error patterns, mine
  hard examples, regenerate targeted training data, retrain, repeat.
- **Model Evaluation** — Evaluate trained models on benchmark datasets
  across all 7 backends. Metrics: exact match, semantic similarity, syntax
  validity, validation pass rate.
- **Error Analysis** — Categorize evaluation failures by type (missing
  parameters, structural errors, syntax errors, domain errors). Severity
  scoring per error category.
- **Hard Example Mining** — Extract most informative failure cases based on
  error severity, frequency, and curriculum level mismatch.
- **Targeted Regeneration** — Generate additional training data that
  specifically addresses identified model weaknesses. Parameterized by
  error type, domain, and difficulty.
- **Flywheel Orchestrator** — Fully automated multi-iteration loop.
  Convergence in 3--5 iterations. Power-law improvement:
  `improv(n) = initial \* n^(-0.5)`.
- **V19 Metrics Suite** — Backend accuracy, instruction following,
  generation diversity (n-gram, structure, pattern, template overlap).

---

## [18.0.0] — 2026-05-XX

Internal research release. Production training orchestrator with LoRA/QLoRA,
curriculum learning, GGUF export, and hardware profiles.

### Added

- **V18 Training Orchestrator** — End-to-end training pipeline from dataset
  to deployed model. Coordinates loading, validation, curriculum planning,
  training, evaluation, benchmarking, LoRA merge, GGUF export, and model
  card generation.
- **Curriculum Learning** — Four-stage training (BEGINNER, INTERMEDIATE,
  ADVANCED, EXPERT) with per-stage learning rate scheduling.
- **LoRA/QLoRA Fine-Tuning** — Configurable LoRA rank (1--64), target
  modules, 4-bit quantization (NF4, FP4) via bitsandbytes.
- **Unsloth Integration** — Accelerated kernel optimizations (2x faster
  training, 50% less memory). Optimized for Qwen2.5, Llama3, Mistral, Phi,
  Gemma architectures.
- **GGUF Export** — Export trained models to GGUF format (Q4_K_M, Q5_K_M,
  Q6_K, Q8_0) for local inference with llama.cpp.
- **Hardware Profiles** — Preset configurations for Colab (T4), RTX 3060,
  RTX 3090, RTX 4090, A100 80GB, H100 80GB. Auto-configures batch size,
  gradient accumulation, and sequence length.
- **Model Card Generation** — Automatic generation of model metadata and
  documentation.
- **Supported Architectures** — Qwen2.5 (0.5B--72B), Qwen3 (4B--235B),
  Llama3 (1B--8B), Mistral (7B, Mixtral), Phi (3.8B, 14B), Gemma (2B, 7B).

---

## [17.0.0] — 2026-04-XX

Internal research release. Multi-format dataset packaging and HuggingFace
integration.

### Added

- **V17 Dataset Formats & Packaging** — Export infrastructure for 6 output
  formats: JSONL, Parquet, CSV, SQLite, DuckDB, Apache Arrow.
- **Sharding** — Configurable shard sizes for large datasets. Automatic
  shard balancing across output files.
- **Compression** — Parquet with Snappy/Zstd compression. Gzip support for
  JSONL.
- **HuggingFace Integration** — `datasets.load_dataset()` compatibility.
  Dataset publishing to HuggingFace Hub.
- **Format Conversion** — Convert between any supported formats without
  data loss. Schema validation on conversion.
- **Packaging CLI** — `adf package` for multi-format, multi-shard dataset
  packaging with comprehensive manifest.

---

## [16.0.0] — 2026-04-XX

Internal research release. Production dataset builder with manifests,
tokenization, splits, and verification.

### Added

- **V16 Production Dataset Builder** — Manifest-driven production builds.
  Process multiple repositories with per-repo configuration from a single
  YAML manifest file.
- **Sharded Output** — Dataset sharding with configurable record counts per
  shard. Parallel shard writing.
- **Train/Validation/Test Splits** — Configurable split ratios with
  stratified sampling across domains and difficulty levels.
- **Tokenization** — Token counting and statistics for training planning.
  Supports multiple tokenizer backends.
- **Verification** — Post-build verification of all output shards. Checks
  record counts, schema compliance, and data integrity.
- **Production Reports** — Comprehensive build reports with per-source
  statistics, quality distributions, and token counts.
- **Resume Support** — Interrupted production builds resume from checkpoint
  without data loss.

---

## [15.0.0] — 2026-03-XX

Internal research release. Enterprise knowledge extraction from code
repositories.

### Added

- **V15 Knowledge Extraction Engine** — Extract structured knowledge from
  code repositories for SFT training. Six extraction types.
- **API Extraction** — Extract API calls, SDK usage patterns, REST endpoint
  definitions, and client library invocations. Generates API usage SFT
  records.
- **Pattern Extraction** — Identify automation patterns from workflow files
  and scripts. Generates pattern SFT records with structural annotations.
- **Error Extraction** — Extract error handlers, exception blocks, repair
  logic, and retry strategies. Generates error handling SFT records.
- **Config Extraction** — Parse YAML, JSON, TOML, INI, and env files.
  Generates configuration SFT records.
- **Documentation Extraction** — Extract knowledge from README files, inline
  docs, code comments, and example sections.
- **Example Extraction** — Extract runnable tests, scripts, and code
  snippets. Generates example SFT records.
- **Entity Linker** — Cross-reference entities across extraction types.
  Links API calls to error handlers, patterns to configurations, etc.
- **Ontology Builder** — Build enterprise ontologies from extracted
  knowledge. Domain-specific entity hierarchies and relationship graphs.
- **Reasoning Engine** — Generate multi-step reasoning traces from
  knowledge graphs.

---

## [14.0.0] — 2026-03-XX

Internal research release. Streaming corpus builder for repository
ingestion.

### Added

- **V14 Streaming Corpus Builder** — Ingest repositories from git URLs,
  local paths, and ZIP files. Stream to SFT training records.
- **Repository Fetcher** — Clone git repositories (shallow/full), copy local
  directories, extract ZIP archives. Configurable max size (default 2 GB).
- **Scanner** — Recursive file enumeration with configurable exclusion
  patterns. Handles large repositories efficiently.
- **Technology Detector** — Auto-detect automation technologies from file
  contents and structure. 18 detection rules covering CloudSlang, UiPath,
  LangGraph, Camunda, Temporal, CrewAI, OpenAI Agents, Ansible, Airflow,
  Prefect, Dagster, GitHub Actions, GitLab CI, Jenkins, Docker, Kubernetes,
  Terraform, Azure DevOps.
- **Workflow Extractor** — 19 platform-specific parsers for extracting
  workflow definitions from detected technologies.
- **Parallel Workers** — Configurable parallel worker pool (default 4).
  Near-linear scaling to 16 workers.
- **Checkpoint/Resume** — Save and restore corpus ingestion state. Resume
  interrupted operations without data loss.
- **Disk Management** — Automatic cleanup of fetched repositories after
  processing. Storage usage monitoring and statistics.
- **List File Processing** — Batch process hundreds of repositories from a
  single list file.

---

## [13.0.0] — 2026-02-XX

Internal research release. Production pipeline with SFT conversion, quality
scoring, curriculum assignment, deduplication, and balancing.

### Added

- **V13 Production Pipeline** — Convert raw workflow IR into instruction
  fine-tuning records with multi-stage quality enhancement.
- **SFT Record Conversion** — Transform IR workflows into instruction-input-
  output tuples. Configurable instruction templates for different task
  types.
- **Quality Scoring** — Multi-dimensional quality scoring (completeness,
  complexity, diversity, validity). Configurable threshold filtering.
- **Curriculum Assignment** — Automatic difficulty level tagging based on IR
  structural properties: node count, edge count, depth, cyclomatic
  complexity, parallel branches, error handling nodes.
- **Deduplication** — Three-level deduplication: signature-based (hash of
  node types + edges + parameters), semantic (graph isomorphism), content
  (instruction-output hash).
- **Class Balancing** — Balance datasets across domains, difficulty levels,
  and task types. Configurable target counts per class.
- **Command Chaining** — `adf curriculum`, `adf quality`, `adf deduplicate`,
  `adf balance` commands for pipeline composition.

---

## [12.0.0] — 2026-02-XX

Internal research release. Core generation engine — the foundation.

### Added

- **V12 Core Generation Engine** — Synthetic workflow generation at
  500+ workflows/second. Ontology-driven planning with template, mutation,
  and planning generation strategies.
- **Intermediate Representation (IR)** — Canonical DAG-based workflow model
  with 33 node types (control flow, actions, events, structuring, human
  interaction, custom) and 14 edge types (sequence, conditional, parallel,
  exceptional, signal, event).
- **Ontology-Driven Planning** — YAML-based domain ontology with actions,
  entities, and relationships. Decomposes task descriptions into ordered
  step sequences.
- **Template Engine** — 10+ predefined workflow templates (provisioning,
  incident response, data processing, approval, monitoring, deployment,
  security remediation, compliance checking, backup/recovery, notification).
- **Mutation Engine** — 10+ mutation types across 5 categories: structural
  (ADD/REMOVE/REPLACE/REORDER), control flow (condition/loop/parallel/retry),
  error handling (try/catch, compensation), composition (merge, subflow),
  parameters (modify/add/remove).
- **Semantic Graph** — Role-based semantic analysis and pattern detection on
  IR DAGs.
- **Backend Plugins** — Plugin architecture with 7 backends. Abstract
  `BackendPlugin` class with `generate()` and `validate()` methods.
- **CloudSlang Backend** — YAML flow generation with flow/sublow
  definitions, inputs, outputs, and task steps.
- **UiPath Backend** — XAML workflow generation with sequences, flow
  charts, state machines, and activities.
- **LangGraph Backend** — Typed state graph generation with nodes, edges,
  and conditional routing functions.
- **Camunda BPMN Backend** — BPMN 2.0 XML generation with processes, tasks,
  gateways, and sequence flows.
- **Temporal Backend** — Python workflow generation with activities,
  workflows, and worker registration.
- **CrewAI Backend** — Multi-agent crew definition generation with agents,
  tasks, and crew configurations.
- **OpenAI Agents SDK Backend** — Agent/tool definition generation with
  handoffs and guardrails.
- **Four-Layer Validation** — Schema validation (JSON Schema), graph
  validation (reachability, cycle detection), IR validation (parameter
  bounds, edge types), backend-specific validation.
- **Repair Engine** — Automatic error correction for common validation
  failures: missing parameters, invalid edge types, type mismatches,
  structural violations.
- **Streaming Exporters** — JSONL, Parquet, CSV, SQLite, DuckDB, Apache
  Arrow streaming writers with configurable batch sizes.
- **Complexity Scoring** — 7-weight composite metric: cyclomatic complexity
  (0.25), error handling (0.15), node count (0.15), edge count (0.15),
  depth (0.10), parallel branches (0.10), config richness (0.10).
- **Seeded Randomness** — Full deterministic reproducibility via seeded RNG.
  All operations checkpointable and resumable.
- **CLI** — `adf generate`, `adf validate`, `adf export`, `adf stats`,
  `adf preview`, `adf visualize` commands.

---

## [0.1.0] — 2026-01-XX

### Added

- Project initialization. Research proof-of-concept for synthetic workflow
  generation.
- Basic YAML ontology loader.
- Simple linear workflow template generator.
- CloudSlang YAML output prototype.

---

## Version Scheme Note

Internal research versions V12 through V21 evolved the codebase from a
proof-of-concept to a production-grade framework. Version 1.0.0 marks the
first public release, consolidating all internal iterations under semantic
versioning. See `docs/VersionHistory.md` for the detailed evolution from
V12 to V21.
