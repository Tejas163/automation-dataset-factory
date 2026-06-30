# Automation Dataset Factory Overview

## What is Automation Dataset Factory?

Automation Dataset Factory is a production-grade synthetic dataset generation framework designed for training Small Language Models (SLMs) on enterprise automation tasks. It produces high-quality, diverse, and validated training data for supervised fine-tuning (SFT), preference optimization (DPO, ORPO, KTO), reinforcement learning (GRPO, RLVR), and evaluation benchmarks.

The framework treats dataset generation as a compiler pipeline: raw plans are compiled through planning, intermediate representation (IR) construction, semantic graph analysis, backend code generation, validation, and repair stages. This IR-first architecture ensures clean separation between the automation domain logic and platform-specific output formats, enabling a single generation pipeline to target seven different backend platforms.

## Problem Statement

Training small language models for enterprise automation faces a critical bottleneck: high-quality training data. Real enterprise automation workflows are:

- **Expensive to collect**: Manual curation of thousands of labeled automation workflows requires domain experts.
- **Proprietary** : Most enterprise automation workflows are private and cannot be used for model training.
- **Narrow in coverage** : Even when available, real workflows cover limited domains, patterns, and platforms.
- **Imbalanced** : Real-world data is heavily skewed toward common patterns, leaving edge cases and rare scenarios underrepresented.

Existing synthetic data approaches fall short because they:

- Generate directly to a specific platform without abstraction, making cross-platform training impossible.
- Lack validation, producing workflows that violate platform constraints.
- Do not scale to the millions of examples needed for effective SLM training.
- Cannot target specific curriculum levels or difficulty distributions.

Automation Dataset Factory solves these problems through a compiler pipeline that generates validated, diverse, curriculum-tagged synthetic workflows at scale.

## Solution Architecture Overview

The framework is organized across multiple versioned layers that build on each other:

```
V12 Synthetic Data Generator     -- Core generation engine
V13 Production Pipeline           -- SFT conversion, quality, curriculum, dedup
V14 Streaming Corpus Builder      -- Repository ingestion and workflow extraction
V15 Enterprise Knowledge Extraction -- Knowledge extraction from code repositories
V16 Production Dataset Builder    -- Manifest-driven production builds
V17 Dataset Formats & Packaging   -- Export and packaging infrastructure
V18 Training Orchestrator         -- Model training with curriculum learning
V19 Automated Evaluation Flywheel -- Evaluation-driven data improvement
V20 Experiment Tracking           -- Runs, artifacts, model zoo, leaderboard
V21 Enterprise Dataset Builders   -- SFT, DPO, ORPO, KTO, GRPO, RLVR, Evaluation
```

Each layer is independently usable while integrating with adjacent layers through well-defined interfaces and streaming data pipelines.

## Key Design Principles

### IR-First Architecture

Every workflow passes through a canonical Intermediate Representation (IR) before backend code generation. The IR is a DAG-based model with 33 node types, 14 edge types, and full support for loops, conditions, parallel execution, error handling, compensation, and human approval. This guarantees that training data is platform-agnostic at the semantic level while producing platform-specific code for training.

### Streaming by Default

All generators, pipelines, and builders use streaming I/O to maintain constant memory usage regardless of dataset size. The framework can generate datasets with millions of records on consumer hardware.

### Plugin Architecture

Backends are plugins that implement the `BackendPlugin` abstract class. Adding a new automation platform requires only a backend generator, platform-specific validator, and template directory. No core framework changes are needed.

### Compiler Pipeline Generation

Generation follows staged compilation: Planning decomposes tasks into steps, the IR constructs a DAG representation, semantic analysis enriches the graph, the backend generator produces platform code, validators check constraints, and the repair stage fixes common issues.

### Deterministic with Controlled Randomness

All generation uses seeded random number generators. Combined with checkpointing, this guarantees reproducible results and the ability to resume interrupted operations.

### Curriculum-Aware

Every generated record is assigned a curriculum level (BEGINNER, INTERMEDIATE, ADVANCED, EXPERT) based on structural complexity, enabling staged training from simple to complex examples.

### Multiple Dataset Types

The framework generates data for 21 dataset types including workflow generation, planning, execution, repair, debugging, transformation, optimization, validation, graph prediction, IR prediction, intent classification, tool selection, error recovery, trace prediction, failure analysis, root cause analysis, state prediction, action prediction, constraint solving, multi-agent planning, and code generation.

## System Requirements

- **Python**: 3.11 or higher
- **Operating System**: Linux, macOS, Windows (WSL2 recommended for production workloads)
- **RAM**: 8 GB minimum, 32 GB recommended for large datasets
- **Storage**: SSD recommended, 50 GB+ for large-scale generation
- **GPU** (for training): NVIDIA GPU with 8 GB+ VRAM (RTX 3060 minimum, A100 recommended)

### Optional Dependencies

- `jsonschema` -- IR schema validation
- `duckdb` -- High-performance analytics on generated datasets
- `datasets` -- HuggingFace datasets integration
- `unsloth` -- Optimized LoRA/QLoRA fine-tuning
- `torch` -- Model training and inference

## Quick Comparison with Alternatives

| Aspect | Automation Dataset Factory | General Synthetic Data Tools | Manual Curation |
|--------|--------------------------|-----------------------------|-----------------|
| Target Domain | Enterprise automation | General purpose | Any (slow) |
| Cross-Platform | 7 backends from single IR | None | Manual per platform |
| Validation | Schema + graph + platform | None | Manual |
| Scale | Millions of records | Varies | Hundreds |
| Curriculum | Built-in levels | None | Manual |
| Streaming | Yes | Rare | N/A |
| Checkpoint/Resume | Full support | Rare | N/A |
| Preference Data | DPO, ORPO, KTO, GRPO, RLVR | Basic | Manual |
| Knowledge Extraction | From repositories | None | N/A |
| Training Pipeline | V18 orchestrator included | Separate tools | N/A |
| Experiment Tracking | V20 database + zoo + leaderboard | Separate tools | N/A |

## Getting Started

```bash
pip install automation-dataset-factory

# Generate 10K workflows
adf generate -n 10000 -o my_dataset.jsonl

# Build SFT dataset
adf build-sft -i my_dataset.jsonl -o sft.jsonl

# Ingest a repository
adf ingest https://github.com/user/repo.git -o corpus_sft.jsonl
```

## Detailed Problem Analysis

### The Data Bottleneck in Enterprise Automation SLMs

Small Language Models (SLMs) offer significant advantages over large models for enterprise automation: lower latency, reduced cost, privacy-preserving deployment, and the ability to run on edge hardware. However, training effective SLMs requires high-quality, domain-specific training data at scale. This creates a fundamental tension:

- SLMs need large volumes of training data to compensate for their smaller parameter counts.
- Enterprise automation data is scarce, expensive, and fragmented across platforms.
- Manual data curation cannot scale beyond a few thousand examples.
- Generic synthetic data lacks the structure and validation needed for automation tasks.

### Why Existing Solutions Fall Short

**General synthetic data libraries** (e.g., synthetic-data-generators, faker) produce unstructured text or tabular data. They cannot generate structured workflow DAGs with platform-specific code.

**Prompt-based generation** (e.g., Self-Instruct, Evol-Instruct) uses LLMs to generate training data. While effective for general NLP tasks, this approach has limitations for automation:

- LLMs produce varying quality and cannot guarantee valid platform code.
- Prompt-based generation is slow and expensive at scale.
- There is no mechanism for curriculum assignment or difficulty control.
- Cross-platform generation requires separate prompts for each platform.
- Validation is manual or non-existent.

**Platform-specific generators** exist for individual automation platforms (e.g., CloudSlang test generators, UiPath workflow builders), but they are tightly coupled to a single platform and cannot produce the cross-platform training data needed for general automation SLMs.

### The Compiler Pipeline Solution

The Automation Dataset Factory takes inspiration from compiler design. Just as a compiler translates high-level source code into platform-specific machine code through multiple intermediate stages, the factory translates high-level task descriptions into platform-specific automation code through:

1. **Planning**: Semantic decomposition of tasks into steps.
2. **IR Construction**: Building a canonical, platform-agnostic representation.
3. **Semantic Analysis**: Enriching the IR with role-based annotations.
4. **Code Generation**: Translating IR to platform-specific code.
5. **Validation**: Multi-layer correctness checking.
6. **Repair**: Automatic error correction.
7. **Export**: Multi-format output.

This architecture ensures that training data captures automation semantics in a platform-independent way, while the generated code is valid for the target platform. Models trained on IR-derived data can generate code for any supported backend.

## Version Architecture

The framework uses a versioned architecture where each version adds capabilities:

### V12: Core Generation Engine

The foundation. Generates synthetic workflows as IR DAGs using ontology-driven planning, templates, and mutations. Outputs raw workflow files in multiple formats.

### V13: Production Pipeline

Converts raw workflows into SFT records with instructions, inputs, and outputs. Adds quality scoring, curriculum level assignment, class balancing, and deduplication.

### V14: Streaming Corpus Builder

Ingests real repositories from git, local paths, and ZIP files. Auto-detects automation technologies, extracts workflows, and generates SFT records. Designed for streaming at scale with parallel workers.

### V15: Enterprise Knowledge Extraction

Extracts structured knowledge from code repositories: API calls, automation patterns, error handling strategies, configuration artifacts, documentation, and runnable examples. Cross-references entities and builds enterprise ontologies.

### V16: Production Dataset Builder

Manifest-driven production builds for large-scale dataset creation. Supports sharding, train/val/test splits, multi-format export, verification, and comprehensive reporting.

### V17: Dataset Formats and Packaging

Export infrastructure supporting JSONL, Parquet, CSV, SQLite, Arrow, and DuckDB formats. Handles sharding, compression, and HuggingFace dataset integration.

### V18: Training Orchestrator

End-to-end training pipeline: dataset loading, curriculum planning, LoRA/QLoRA fine-tuning via Unsloth, evaluation, benchmarking, LoRA merging, GGUF export, and model card generation.

### V19: Automated Evaluation Flywheel

Closes the loop between evaluation and improvement. Evaluates models, analyzes errors, mines hard examples, generates targeted training data, and retrains. Repeats until convergence.

### V20: Experiment Tracking

SQLite-backed experiment database for tracking training runs, hyperparameters, metrics, loss curves, checkpoints, and artifacts. Includes model zoo, leaderboard with 13 ranking categories, and run comparison.

### V21: Enterprise Dataset Builders

Specialized builders for SFT, DPO, ORPO, KTO, GRPO, RLVR, and Evaluation datasets. Each builder supports streaming, quality filtering, curriculum scheduling, deduplication, class balancing, and checkpoint/resume.

## Use Cases

### Training Domain-Specific SLMs

Generate millions of automation workflow examples for fine-tuning SLMs on enterprise automation tasks. The curriculum-aware pipeline produces data organized from simple to complex, enabling staged training.

### Cross-Platform Model Training

Train a single model on IR-derived data and generate code for all 7 supported backends. The IR-first architecture ensures platform-agnostic semantic understanding.

### Automated Dataset Curation

Ingest existing automation repositories, extract knowledge, and generate training data without manual labeling. The streaming pipeline handles thousands of repositories at scale.

### Continuous Model Improvement

Deploy the evaluation flywheel to automatically identify model weaknesses, generate targeted training data, and retrain. The system operates without human intervention.

### Production Dataset Pipelines

Build production-scale training datasets from manifest files with guaranteed reproducibility. The checkpoint system ensures no data loss during long-running builds.

## Known Limitations

- **Natural language understanding**: The framework generates synthetic data from structured planning, not from free-form natural language prompts. For NLU-to-automation tasks, an additional NLU layer is needed upstream.
- **Platform coverage**: Currently supports 7 major automation platforms. Community contributions are needed for additional platforms.
- **Execution environment**: Generated workflows are syntactically validated but not executed in real automation environments. Runtime behavior may differ from expectations.
- **Ontology scope**: Domain coverage depends on the ontology. Niche or emerging automation domains may need ontology extensions.

## Roadmap

- **V22**: Multi-agent workflow generation with agent role definitions, inter-agent communication, and team-level validation.
- **V23**: Reinforcement learning from execution feedback, where generated workflows are executed in sandbox environments for runtime validation.
- **V24**: Active learning for targeted data generation based on model uncertainty.
- **V25**: Federated generation across multiple compute nodes for petabyte-scale datasets.

## Project Status

The framework is at version 21.0.0 and is production-stable. All layers from V12 through V21 are fully implemented and tested.
