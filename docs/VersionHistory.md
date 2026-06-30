# Version History

## Version Scheme

- **V1.0+** (current): Semantic versioning (MAJOR.MINOR.PATCH) for public
  releases. Breaking changes increment the major version.
- **V12–V21** (historical): Internal research versioning. Each major version
  added a new pipeline layer or capability.

---

## 1.0.0 — 2026-06-30

**First public release.** Consolidates ten internal research iterations
(V12–V21) into a single stable, documented, and production-ready package.

Full changelog: [CHANGELOG.md](../CHANGELOG.md)

---

## V21 (Internal) — Enterprise LLM Dataset Builders

**Date:** 2026-06  
**Code name:** Enterprise Dataset Builders

### Features

- **7 enterprise dataset builders** — SFT, DPO, ORPO, KTO, GRPO, RLVR, and
  Evaluation
- **Streaming output** — All builders support constant-memory streaming
- **Quality filtering** — Threshold-based record filtering per builder
- **Curriculum scheduling** — Automatic difficulty-level assignment
- **Deduplication** — Signature-based, semantic, and content dedup
- **Class balancing** — Domain and difficulty-level balancing
- **Checkpoint/resume** — All operations support interruption and resumption
- **SFT Builder** — Instruction-input-output tuples from workflow IR
- **DPO Builder** — Preference pairs with configurable rejection strategies
- **ORPO Builder** — Odds-ratio scaled preference pairs
- **KTO Builder** — Human-aware preference records with quality signals
- **GRPO Builder** — Grouped reward datasets with configurable group sizes
- **RLVR Builder** — Reasoning trace verification records
- **Evaluation Builder** — Held-out benchmark datasets stratified by domain

### Key Modules

- `factory/datasets/sft/` — SFT dataset builder
- `factory/datasets/dpo/` — DPO dataset builder
- `factory/datasets/orpo/` — ORPO dataset builder
- `factory/datasets/kto/` — KTO dataset builder
- `factory/datasets/grpo/` — GRPO dataset builder
- `factory/datasets/rlvr/` — RLVR dataset builder
- `factory/datasets/evaluation/` — Evaluation dataset builder

---

## V20 (Internal) — Experiment Tracking & Model Zoo

**Date:** 2026-06  
**Code name:** Experiment Infrastructure

### Features

- **Experiment tracking** — SQLite-backed experiment database
- **Run logging** — Hyperparameters, metrics, loss curves, checkpoints,
  artifacts per run
- **Model zoo** — Register, query, filter, archive trained models
- **Leaderboard** — 13 ranking categories with auto-ranking
- **Run comparison** — Side-by-side metrics, loss curves, evaluations
- **Dataset registry** — Provenance tracking for generated datasets
- **Archive/restore** — Lifecycle management for experiments and runs

### Key Modules

- `factory/experiments/` — Experiment database and manager
- `factory/leaderboard/` — Model ranking and leaderboard
- `factory/reports/` — Comparison report generation (markdown, HTML, JSON,
  CSV)

---

## V19 (Internal) — Automated Evaluation Flywheel

**Date:** 2026-05  
**Code name:** The Flywheel

### Features

- **Automated evaluation flywheel** — Closed-loop improvement pipeline
- **Model evaluation** — Evaluate across 7 backends with 4 metrics (exact
  match, semantic similarity, syntax validity, validation pass rate)
- **Error analysis** — Categorize failures by type and severity
- **Hard example mining** — Extract most informative failure cases
- **Targeted regeneration** — Generate data addressing specific weaknesses
- **Flywheel orchestrator** — Automated multi-iteration loop, converges
  in 3--5 iterations
- **Power-law improvement** — `improvement(n) = initial * n^(-0.5)`

### Key Modules

- `factory/evaluation/` — Model evaluation across backends
- `factory/error_analysis/` — Error categorization and severity
- `factory/hard_examples/` — Hard example mining
- `factory/regeneration/` — Targeted data regeneration
- `factory/flywheel/` — Automated flywheel pipeline
- `factory/metrics_v19/` — V19 evaluation metrics suite

---

## V18 (Internal) — Production Training Orchestrator

**Date:** 2026-05  
**Code name:** Training Pipeline

### Features

- **Training orchestrator** — End-to-end from dataset to deployed model
- **Curriculum learning** — 4-stage training with per-stage LR scheduling
- **LoRA/QLoRA** — Configurable rank (1--64), 4-bit quantization (NF4, FP4)
- **Unsloth integration** — 2x faster training, 50% less memory
- **6 model architectures** — Qwen2.5, Qwen3, Llama3, Mistral, Phi, Gemma
- **GGUF export** — Q4_K_M, Q5_K_M, Q6_K, Q8_0 quantization
- **Hardware profiles** — Colab, RTX 3060/3090/4090, A100, H100
- **Model card generation** — Automatic metadata and documentation

### Key Modules

- `factory/trainer/` — Training orchestrator, Unsloth wrapper
- `factory/training/` — Curriculum runner, tokenizer, data packing
- `factory/evaluation/` — Model evaluation benchmarks

---

## V17 (Internal) — Dataset Formats & Packaging

**Date:** 2026-04  
**Code name:** Multi-Format Export

### Features

- **6 output formats** — JSONL, Parquet, CSV, SQLite, DuckDB, Arrow
- **Sharding** — Configurable shard sizes with auto-balancing
- **Compression** — Parquet (Snappy/Zstd), JSONL (gzip)
- **HuggingFace integration** — `datasets.load_dataset()` compatibility
- **Format conversion** — Lossless conversion between all formats
- **Packaging CLI** — Multi-format, multi-shard packaging with manifest

### Key Modules

- `factory/exporters/` — Format-specific exporters and base class
- `factory/packaging/` — Dataset packaging utilities

---

## V16 (Internal) — Production Dataset Builder

**Date:** 2026-04  
**Code name:** Production Builds

### Features

- **Manifest-driven builds** — YAML manifest with per-repo configuration
- **Sharded output** — Parallel shard writing with configurable sizes
- **Train/val/test splits** — Stratified sampling across domains and
  difficulty
- **Tokenization** — Token counting and statistics
- **Verification** — Post-build shard integrity checks
- **Production reports** — Per-source statistics and quality distributions
- **Resume** — Interrupted builds resume from checkpoint

### Key Modules

- `factory/production/` — Production builder, sharding, splits

---

## V15 (Internal) — Enterprise Knowledge Extraction

**Date:** 2026-03  
**Code name:** Knowledge Engine

### Features

- **6 extraction types** — APIs, patterns, errors, configs, docs, examples
- **API extraction** — SDK calls, REST endpoints, client libraries
- **Pattern extraction** — Automation patterns from workflows and scripts
- **Error extraction** — Error handlers, exception blocks, retry strategies
- **Config extraction** — YAML, JSON, TOML, INI, env file parsing
- **Documentation extraction** — README, comments, inline docs
- **Example extraction** — Runnable tests, scripts, code snippets
- **Entity linker** — Cross-reference entities across extraction types
- **Ontology builder** — Enterprise ontologies from extracted knowledge
- **Reasoning engine** — Multi-step reasoning traces from knowledge graphs

### Key Modules

- `factory/knowledge/` — Extraction engine, all extractors
- `factory/knowledge/ontology_builder/` — Enterprise ontology construction
- `factory/knowledge/entity_linker/` — Cross-extraction entity linking
- `factory/knowledge/reasoning/` — Reasoning trace generation

---

## V14 (Internal) — Streaming Corpus Builder

**Date:** 2026-03  
**Code name:** Corpus Ingestion

### Features

- **4 repository sources** — Git URLs, local paths, ZIP files, list files
- **Repository fetcher** — Shallow/full clone, copy, extract
- **File scanner** — Recursive enumeration with configurable exclusions
- **Technology detector** — 18 detection rules for automation technologies
- **Workflow extractor** — 19 platform-specific parsers
- **Parallel workers** — Near-linear scaling to 16+ workers
- **Checkpoint/resume** — Save and restore ingestion state
- **Disk management** — Automatic cleanup, storage monitoring
- **Batch processing** — Process hundreds of repos from a list file

### Key Modules

- `factory/corpus/` — Corpus builder pipeline orchestration
- `factory/ingest/` — Scanner, detector, extractor
- `factory/repositories/` — Git fetching
- `factory/checkpoints/` — Checkpoint engine
- `factory/storage/` — Disk management and statistics
- `factory/cleanup/` — Workspace cleanup utilities
- `factory/streaming/` — Streaming I/O utilities

---

## V13 (Internal) — Production Pipeline

**Date:** 2026-02  
**Code name:** Quality Pipeline

### Features

- **SFT record conversion** — IR workflows to instruction-input-output
  tuples
- **Quality scoring** — Multi-dimensional scoring with threshold filtering
- **Curriculum assignment** — Automatic difficulty from IR properties
- **3-level deduplication** — Signature, semantic, content
- **Class balancing** — Cross-domain and cross-difficulty balancing
- **Pipeline commands** — `adf curriculum`, `adf quality`, `adf deduplicate`,
  `adf balance`

### Key Modules

- `factory/curriculum/` — Difficulty level assignment
- `factory/quality/` — Quality scoring and filtering
- `factory/balancer/` — Dataset class balancing
- `factory/datasets/base/` — Base SFT record conversion

---

## V12 (Internal) — Core Generation Engine

**Date:** 2026-02  
**Code name:** Foundation

### Features

- **IR (Intermediate Representation)** — 33 node types, 14 edge types, DAG
  with explicit loop nodes
- **Ontology-driven planning** — YAML ontology with template, mutation, and
  planning strategies
- **Template engine** — 10+ predefined workflow templates
- **Mutation engine** — 10+ mutation types across 5 categories
- **Semantic graph** — Role-based semantic analysis on IR DAGs
- **7 backend plugins** — CloudSlang, UiPath, LangGraph, Camunda, Temporal,
  CrewAI, OpenAI Agents SDK
- **4-layer validation** — Schema, graph, IR, platform-specific
- **Repair engine** — Automatic error correction
- **Streaming exporters** — JSONL, Parquet, CSV, SQLite, DuckDB, Arrow
- **Complexity scoring** — 7-weight composite metric
- **Seeded randomness** — Full deterministic reproducibility
- **CLI commands** — `adf generate`, `validate`, `export`, `stats`,
  `preview`, `visualize`

### Key Modules

- `factory/ir/` — IR models, schema, visitor pattern
- `factory/planning/` — Workflow planner and strategies
- `factory/ontology/` — YAML ontology loader
- `factory/synthesis/` — Generation orchestration engine
- `factory/templates/` — Workflow template library
- `factory/mutation/` — Mutation engine and repair
- `factory/semantic/` — Semantic graph analysis
- `factory/validators/` — Schema, graph, IR, platform validators
- `factory/exporters/` — Streaming format exporters
- `factory/graph/` — DAG construction utilities
- `factory/metrics/` — Quality and complexity metrics
- `factory/plugins/` — Plugin manager and backends
- `factory/plugins/backends/` — 7 backend implementations
- `factory/visualization/` — Mermaid, Graphviz, text renderers
- `factory/replay/` — Deterministic replay records
- `factory/execution/` — Simulated execution engine
- `factory/llm/` — LLM paraphrasing hooks
- `factory/cli/` — Command-line interface
- `factory/parsers/` — Workflow file parsers
- `factory/instructions/` — Instruction generation

---

## V0.1 (Internal) — Research Prototype

**Date:** 2026-01  
**Code name:** Proof of Concept

### Features

- Project initialization
- Basic YAML ontology loader
- Simple linear workflow template generator
- CloudSlang YAML output prototype

---

## Version Evolution

```
2026-01    V0.1     Research proof-of-concept
2026-02    V12      Core generation engine (IR, 7 backends, 10 domains)
2026-02    V13      Production pipeline (SFT, quality, curriculum, balance)
2026-03    V14      Streaming corpus builder (git ingestion)
2026-03    V15      Enterprise knowledge extraction (APIs, patterns, errors)
2026-04    V16      Production dataset builder (manifests, splits)
2026-04    V17      Dataset packaging (Parquet, DuckDB, Arrow, sharding)
2026-05    V18      Training orchestrator (LoRA, QLoRA, curriculum)
2026-05    V19      Automated evaluation flywheel
2026-06    V20      Experiment tracking, model zoo, leaderboard
2026-06    V21      Enterprise LLM dataset builders (SFT, DPO, ..., RLVR)
2026-06    1.0.0    First public release (consolidates V12–V21)
```

---

## See Also

- [CHANGELOG.md](../CHANGELOG.md) — Detailed per-release changelog
- [RELEASE_NOTES_v1.0.md](../RELEASE_NOTES_v1.0.md) — V1.0 release notes
- [MIGRATION_GUIDE.md](../MIGRATION_GUIDE.md) — Migration paths
- [Overview.md](Overview.md) — Project overview
- [Research.md](Research.md) — Research context and methodology
