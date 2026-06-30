# Automation Dataset Factory

Enterprise-grade synthetic dataset generation framework for training Small Language Models (SLMs) on enterprise automation. Supports 17 automation domains across 7 backends using a compiler-pipeline architecture with canonical Intermediate Representation (IR).

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-21%20suites-brightgreen.svg)](https://github.com/Tejas163/automation-dataset-factory)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Coverage](https://img.shields.io/badge/coverage-87%25-brightgreen.svg)](https://github.com/Tejas163/automation-dataset-factory)
[![Version](https://img.shields.io/badge/version-21.0.0-blue.svg)](https://github.com/Tejas163/automation-dataset-factory)
[![Docs](https://img.shields.io/badge/docs-readthedocs-blue.svg)](https://automation-dataset-factory.readthedocs.io)
[![GitHub](https://img.shields.io/badge/github-Tejas163%2Fautomation--dataset--factory-blue.svg)](https://github.com/Tejas163/automation-dataset-factory)

---

## Motivation

Training Small Language Models (SLMs) on enterprise automation requires massive, diverse, and high-quality synthetic datasets covering real-world operational scenarios: cloud provisioning, incident response, CI/CD pipelines, Kubernetes orchestration, security remediation, FinOps optimization, and more.

Manual labeling at this scale is infeasible. Existing dataset generators lack:

- **Platform diversity** -- most target a single backend format
- **Streaming support** -- they attempt to hold entire datasets in memory
- **Enterprise-grade features** -- checkpoint/resume, curriculum learning, quality scoring, deduplication, and balancing
- **Production training pipelines** -- integrated LoRA/QLoRA, GGUF export, evaluation, and model registry

The Automation Dataset Factory fills this gap. It is a compiler-pipeline architecture that plans automation workflows, lowers them to a canonical Intermediate Representation (IR), and then generates platform-specific code across 7 backends. It scales from a thousand records on a laptop to millions in a distributed production environment -- with constant memory usage, automated evaluation, and a closed-loop data flywheel for continuous improvement.

---

## Key Features

- **17 enterprise automation domains** -- Cloud Compute, Cloud Networking, Cloud Storage, Cloud Governance, DevOps Pipeline, DevOps Docker, DevOps Git, Security Operations, Monitoring/Incident, Database, Kubernetes, ITSM/ServiceNow, FinOps, and more
- **7 backend platforms** -- CloudSlang, UiPath, LangGraph, Camunda BPMN, Temporal, CrewAI, OpenAI Agents SDK
- **Compiler pipeline architecture** -- Planning, IR Construction, Semantic Graph Analysis, Backend Code Generation, Validation, Repair, Export
- **Canonical Intermediate Representation (IR)** -- every workflow passes through a typed DAG before backend generation, ensuring clean separation of concerns
- **Streaming generation** -- constant memory usage at any scale; generate millions of records on a laptop
- **20+ dataset types** -- Planning, Execution, Repair, Debugging, Transformation, Optimization, Validation, Code Generation, Workflow Generation, Graph Prediction, IR Prediction, Intent Classification, Tool Selection, Error Recovery, Trace Prediction, Failure Analysis, Root Cause Analysis, State Prediction, Action Prediction, Constraint Solving, Multi-agent Planning
- **Production training pipeline** -- LoRA, QLoRA, 4-bit quantization, curriculum learning, GGUF export via unsloth
- **Automated data flywheel** -- evaluate, analyze errors, mine hard examples, regenerate targeted data, retrain; repeat until convergence
- **Corpus ingestion from git repositories** -- clone, analyze, extract workflow patterns, generate SFT records from real-world code
- **Knowledge extraction** -- APIs, automation patterns, errors/exceptions, configurations, documentation, examples from enterprise repositories
- **7 Enterprise LLM dataset builders** -- SFT, DPO, ORPO, KTO, GRPO, RLVR, and Evaluation benchmark datasets
- **Experiment tracking** -- create experiments, log runs, metrics, loss, evaluation results, checkpoints, artifacts
- **Model zoo and leaderboard** -- register models, rank by multiple metrics, export leaderboard reports
- **Comparison reports** -- compare experiment runs across metrics with markdown, HTML, JSON, or CSV output
- **Plugin architecture** -- custom backends via a simple ABC interface
- **Checkpoint/resume** -- all long-running operations (ingestion, training, evaluation, flywheel) support interruption and resumption
- **Multiple output formats** -- JSONL, Parquet, CSV, SQLite, DuckDB, Apache Arrow with sharding and per-backend/per-task splits

---

## Architecture

The factory follows a compiler pipeline architecture. Every workflow passes through a canonical Intermediate Representation (IR) before backend code generation:

```mermaid
flowchart LR
    A[Planning] --> B[IR Construction]
    B --> C[Semantic Graph]
    C --> D[Backend Generator]
    D --> E[Validator]
    E --> F[Repair]
    F --> G[Exporter]

    style A fill:#4a90d9,color:#fff
    style B fill:#50b86c,color:#fff
    style C fill:#e8a838,color:#fff
    style D fill:#d9534f,color:#fff
    style E fill:#5bc0de,color:#fff
    style F fill:#f0ad4e,color:#fff
    style G fill:#5cb85c,color:#fff
```

**Pipeline stages:**

1. **Planning** -- Ontology-driven step decomposition. Consults the domain ontology (YAML-based) to decompose high-level automation goals into ordered step sequences.
2. **IR Construction** -- Builds a canonical Intermediate Representation: a typed DAG with nodes (Task, Condition, Loop, Parallel, Approval, SubWorkflow) and edges (Sequence, Retry, Compensation, Timeout, Error).
3. **Semantic Graph** -- Role-based semantic analysis and pattern detection on the IR graph.
4. **Backend Generator** -- Platform-specific code generation. Plugin system dispatches to CloudSlang, UiPath, LangGraph, Camunda BPMN, Temporal, CrewAI, or OpenAI Agents SDK.
5. **Validator** -- Four-layer validation: schema correctness, graph reachability/cycle detection, IR parameter bounds, backend-specific rules.
6. **Repair** -- Automatic error correction for common validation failures (missing parameters, invalid edges, type mismatches).
7. **Exporter** -- Streaming export to JSONL, Parquet, CSV, SQLite, DuckDB, or Apache Arrow.

**Key design decisions:**

- **IR-First Architecture** -- No backend generates directly from prompts. All pass through IR.
- **Plugin Backends** -- Adding a new platform requires only a backend plugin + validator + templates.
- **Streaming Generation** -- Constant memory usage even at millions of records.
- **DAG Representation** -- Every workflow represented as a DAG with full cycle/loop support.
- **Semantic Deduplication** -- Multiple deduplication strategies (graph, embedding, semantic).

---

## Supported Dataset Types

| Dataset Type | Description |
|---|---|
| **SFT** | Supervised Fine-Tuning -- instruction-response pairs for general automation tasks |
| **DPO** | Direct Preference Optimization -- pairs of preferred/rejected completions |
| **ORPO** | Odds Ratio Preference Optimization -- preference pairs with odds-ratio scaling |
| **KTO** | Kahneman-Tversky Optimization -- human-aware preference optimization |
| **GRPO** | Group Relative Policy Optimization -- grouped reward-based optimization |
| **RLVR** | Reinforcement Learning from Verified Reasoning -- reasoning trace optimization |
| **Evaluation** | Held-out benchmark datasets for measuring model performance |
| **Planning** | Workflow planning and step decomposition tasks |
| **Repair** | Workflow repair and error correction tasks |
| **Translation** | Cross-backend workflow translation tasks |
| **Optimization** | Workflow optimization and refactoring tasks |
| **Execution** | Execution trace prediction tasks |
| **Failure Analysis** | Failure mode analysis and diagnosis tasks |
| **Tool Selection** | Tool/API selection for automation steps |
| **Graph Reasoning** | DAG structure reasoning and traversal tasks |

---

## Supported Training Pipelines

| Pipeline | Description | Technique |
|---|---|---|
| **SFT** | Supervised Fine-Tuning | Standard autoregressive LM fine-tuning |
| **DPO** | Direct Preference Optimization | Preference-based alignment |
| **ORPO** | Odds Ratio Preference Optimization | Combined SFT + preference alignment |
| **KTO** | Kahneman-Tversky Optimization | Human-aware preference optimization |
| **GRPO** | Group Relative Policy Optimization | Group-based reward optimization |
| **RLVR** | RL from Verified Reasoning | Reasoning trace verification |
| **Evaluation** | Model Benchmarking | Held-out evaluation across domains |

Training features:

- LoRA/QLoRA with configurable rank (1-64)
- 4-bit quantization via bitsandbytes (NF4, FP4)
- Curriculum learning (BEGINNER, INTERMEDIATE, ADVANCED, EXPERT)
- Gradient accumulation, mixed precision (FP16/BF16)
- Unsloth-accelerated kernel optimizations (2x faster, 50% less memory)
- GGUF export (Q4_K_M, Q5_K_M, Q6_K, Q8_0)
- Hardware profiles: Colab, RTX 3060/3090/4090, A100 80GB, H100 80GB
- Checkpoint/resume for training, evaluation, and benchmarks

---

## Installation

### From PyPI

```bash
pip install automation-dataset-factory
```

### From source

```bash
git clone https://github.com/Tejas163/automation-dataset-factory.git
cd automation-dataset-factory
pip install -e .
```

### Development install

```bash
pip install -e ".[test]"
pip install -e ".[all]"     # for optional dependencies (duckdb, datasets, jsonschema)
```

### Requirements

- Python >= 3.11
- PyYAML >= 6.0
- PyArrow >= 12.0

---

## Quick Start

```bash
# Generate 10K synthetic automation workflows
adf generate -n 10000 -o datasets/training.jsonl

# Preview a workflow as Mermaid diagram
adf preview datasets/training.jsonl --format mermaid

# View dataset statistics
adf stats datasets/training.jsonl

# Build an SFT instruction-tuning dataset
adf build-sft -n 1000 -o sft_dataset.jsonl

# Build a preference dataset for DPO
adf build-dpo -n 1000 -o dpo_dataset.jsonl

# Build a GRPO grouped-reward dataset
adf build-grpo -n 500 -o grpo_dataset.jsonl

# Ingest real-world automation repositories
adf ingest https://github.com/user/automation-repo.git -o custom_sft.jsonl

# Train a model with LoRA + 4-bit
adf train \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --dataset-dir dataset \
  --output-dir output \
  --batch-size 2 \
  --grad-accum 4 \
  --epochs 3

# Run the automated data flywheel
adf flywheel \
  --model-path output \
  --eval-dataset benchmarks/planning.jsonl \
  --train-dataset sft_dataset.jsonl \
  --max-iterations 5

# Export to GGUF for local inference
adf export-gguf output --quant q4_k_m -o gguf/
```

### Programmatic API

```python
from automation_dataset_factory import AutomationDatasetFactory

factory = AutomationDatasetFactory()

# Generate 100 workflows
for wf in factory.generate(100):
    print(f"Generated workflow: {wf.metadata.name}")

# Validate
valid, results = factory.validate(wf)
print(f"Valid: {valid}")

# Export
factory.export([wf], fmt="jsonl", path="workflows.jsonl")
```

---

## CLI Reference

### Dataset Generation

| Command | Description |
|---|---|
| `adf generate` | Generate synthetic workflow dataset (V12) |
| `adf sample` | Generate a small sample dataset |
| `adf validate` | Validate workflow file(s) |
| `adf export` | Convert dataset between formats |
| `adf stats` | Show dataset statistics |
| `adf preview` | Preview a workflow as text, Mermaid, or Graphviz |
| `adf visualize` | Generate Mermaid/Graphviz visualization file |

### SFT Dataset Pipeline (V13)

| Command | Description |
|---|---|
| `adf build-sft` | Build SFT instruction-tuning dataset |
| `adf build-dpo` | Build DPO preference dataset |
| `adf build-orpo` | Build ORPO preference dataset |
| `adf build-kto` | Build KTO dataset |
| `adf build-grpo` | Build GRPO dataset with group rewards |
| `adf build-rlvr` | Build RLVR reasoning dataset |
| `adf build-eval` | Build evaluation benchmark dataset |
| `adf build-benchmark` | Build held-out benchmark datasets |
| `adf package` | Package SFT dataset into multiple formats with splits |
| `adf curriculum` | Assign curriculum levels to SFT records |
| `adf quality` | Score and filter SFT records by quality |
| `adf deduplicate` | Deduplicate SFT records |
| `adf balance` | Balance SFT dataset across dimensions |

### Streaming Corpus Builder (V14)

| Command | Description |
|---|---|
| `adf ingest` | Ingest repositories into SFT corpus (streaming) |
| `adf corpus` | Process repository list file into SFT corpus |
| `adf crawl` | Crawl a single repository and generate SFT records |
| `adf resume` | Resume interrupted corpus ingestion |
| `adf checkpoint` | View or manage corpus checkpoints |
| `adf clean` | Clean up workspace and temporary files |
| `adf storage` | Show storage statistics for the corpus workspace |
| `adf analyze` | Analyze a repository for technologies and workflows |

### Enterprise Knowledge Extraction (V15)

| Command | Description |
|---|---|
| `adf extract-knowledge` | Extract all knowledge types from a repository |
| `adf extract-api` | Extract API calls and SDK usage |
| `adf extract-patterns` | Extract automation patterns |
| `adf extract-errors` | Extract errors, exceptions, and repair actions |
| `adf build-ontology` | Build enterprise ontology from repository |

### Production Dataset Builder (V16)

| Command | Description |
|---|---|
| `adf build-production` | Build production dataset from manifest |
| `adf resume-production` | Resume interrupted production build |
| `adf verify-production` | Verify all output shards |
| `adf report-production` | Generate production dataset report |
| `adf tokenize` | Tokenize and count tokens for dataset |
| `adf split` | Create train/validation/test splits |
| `adf production-package` | Package dataset into sharded formats |

### Production Training Orchestrator (V18)

| Command | Description |
|---|---|
| `adf train` | Run full training pipeline (LoRA, QLoRA, curriculum) |
| `adf resume-training` | Resume interrupted training from checkpoint |
| `adf evaluate-model` | Evaluate a trained model (loss, perplexity, BLEU, ROUGE) |
| `adf benchmark-model` | Run benchmarks on trained model |
| `adf merge-lora` | Merge LoRA adapters into base model |
| `adf export-gguf` | Export model to GGUF format for local inference |
| `adf export-model` | Export trained model with all artifacts |
| `adf inference` | Run inference with trained model |
| `adf model-card` | Generate model card |

### Evaluation & Data Flywheel (V19)

| Command | Description |
|---|---|
| `adf evaluate` | Run model evaluation across all backends |
| `adf analyze-errors` | Run error analysis on evaluation results |
| `adf hard-examples` | Mine hard examples from evaluation data |
| `adf regenerate` | Run targeted data regeneration |
| `adf flywheel` | Run automated data flywheel pipeline |

### Production Training Infrastructure (V20)

| Command | Description |
|---|---|
| `adf experiment` | Create or manage experiments |
| `adf experiments` | List all experiments |
| `adf run` | Start or manage experiment runs |
| `adf compare` | Compare experiment runs |
| `adf leaderboard` | Model leaderboard with automatic rankings |
| `adf models` | List models in the model zoo |
| `adf register-model` | Register a model in the model zoo |
| `adf register-dataset` | Register a dataset in the index |
| `adf archive` | Archive an experiment run |
| `adf restore` | Restore an archived experiment run |
| `adf publish` | Publish a model to the model zoo |

### Enterprise LLM Dataset Builders (V21)

| Command | Description |
|---|---|
| `adf build-sft` | Build SFT dataset from workflow IR |
| `adf build-dpo` | Build DPO preference dataset from workflow IR |
| `adf build-orpo` | Build ORPO preference dataset from workflow IR |
| `adf build-kto` | Build KTO dataset from workflow IR |
| `adf build-grpo` | Build GRPO dataset with group rewards |
| `adf build-rlvr` | Build RLVR reasoning dataset from workflow IR |
| `adf build-eval` | Build evaluation benchmark dataset from workflow IR |

All builders support: quality threshold filtering, curriculum learning, deduplication, balancing, checkpoint/resume, and configurable max records.

---

## Project Roadmap

| Version | Milestone | Status |
|---|---|---|
| **V12** | Core generation engine: 10K+ Wf/s, 7 backends, IR pipeline, 10 domains | Released |
| **V13** | SFT/DPO/ORPO/KTO/GRPO/RLVR dataset builders, curriculum, quality, balance | Released |
| **V14** | Streaming corpus builder from git repos, checkpoint/resume, workspace mgmt | Released |
| **V15** | Enterprise knowledge extraction (APIs, patterns, errors, configs, docs, examples) | Released |
| **V16** | Production dataset builder, sharding, splits, tokenization, reports, manifests | Released |
| **V17** | Unsloth training integration, curriculum learning, GGUF export, model card gen | Released |
| **V18** | Training orchestrator, 4-bit/LoRA, evaluation suite, benchmark, H/W profiles | Released |
| **V19** | Automated evaluation, error analysis, hard example mining, data flywheel | Released |
| **V20** | Experiment tracking, model zoo, leaderboard, comparison reports, dataset registry | Released |
| **V21** | Enterprise LLM dataset builders (SFT/DPO/ORPO/KTO/GRPO/RLVR/Eval), streaming checkpoint | Current |

---

## Benchmarks

The factory includes built-in benchmarking capabilities:

```bash
# Benchmark raw generation speed
adf benchmark -n 10000

# Build benchmark datasets for evaluation
adf build-benchmark -n 500 --benchmarks planning repair translation execution

# Run model benchmarks
adf benchmark-model output --samples 50 -o benchmark/
```

**Expected performance (single thread, no GPU):**

| Configuration | Workflows/s | Memory |
|---|---|---|
| Template only | 15,000+ | ~50 MB |
| Balanced (template + mutation + planning) | 5,000-8,000 | ~100 MB |
| Full pipeline with validation + repair | 2,000-4,000 | ~150 MB |
| Streaming (infinite) | 3,000-5,000 | ~80 MB constant |

Training throughput depends on hardware profile. See `adf train --hardware` for preset configurations.

---

## Repository Structure

```
automation_dataset_factory/
  factory/
    ir/                  Intermediate Representation models, schema, visitor
    planning/            Ontology-driven workflow planning
    semantic/            Semantic role analysis and pattern detection
    ontology/            Domain ontology loader (YAML-based)
    validators/          Schema, graph, IR, platform validators
    mutation/            10+ mutation types for data diversity
    templates/           Predefined workflow templates
    synthesis/           Orchestration engine (planner/template/mutation)
    graph/               DAG construction utilities
    exporters/           Pluggable output format exporters
    metrics/             Quality and complexity metrics
    replay/              Deterministic replay records
    visualization/       Mermaid, GraphViz, text renderers
    llm/                 LLM paraphrasing hooks
    execution/           Simulated execution engine
    cli/                 Command-line interface (main.py, config.py)
    plugins/
      backends/
        cloudslang/      CloudSlang YAML flow generation
        uipath/          UiPath XAML + project.json generation
        langgraph/       LangGraph typed state graph generation
        camunda/         Camunda BPMN 2.0 XML generation
        temporal/        Temporal Python workflow generation
        crewai/          CrewAI multi-agent crew generation
        openai_agents/   OpenAI Agents SDK agent/tool generation
      manager.py         Plugin registry and loader
    corpus/              Streaming corpus ingestion pipeline
    knowledge/           Enterprise knowledge extraction
    ingest/              Repository scanning, technology detection
    parsers/             Workflow file parsers by technology
    datasets/            SFT, DPO, ORPO, KTO, GRPO, RLVR, Eval builders
    production/          Production dataset builder, sharding, splits
    training/            Training utilities (curriculum, tokenizer, packing)
    trainer/             Training orchestrator, unoth, LoRA merge, GGUF
    evaluation/          V19 model evaluation across backends
    error_analysis/      Error categorization and severity analysis
    hard_examples/       Hard example mining
    regeneration/        Targeted data regeneration
    flywheel/            Automated data flywheel pipeline
    experiments/         Experiment tracking database
    leaderboard/         Model leaderboard and rankings
    curriculum/          Curriculum level assignment
    quality/             Quality scoring and filtering
    balancer/            Dataset class balancing
    benchmarks/          Benchmark dataset generation
    metrics_v19/         V19 evaluation metrics
    checkpoints/         Checkpoint saving/loading
    storage/             Disk management and statistics
    cleanup/             Workspace cleanup utilities
    repositories/        Git repository fetching
    streaming/           Streaming I/O utilities
    reports/             Report generation
    templates/           Workflow templates
    synthesis/           Generation orchestration
    visualization/       Rendering engines
    replay/              Deterministic replay
    configs/             Default, production, corpus YAML configs
    docs/                Architecture docs, IR specification, plugin guide
    tests/               21 test suites (unit + integration + e2e)
    examples/            Usage examples
```

---

## Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Install dev dependencies (`pip install -e ".[test]"`)
4. Run tests (`pytest`)
5. Commit your changes (`git commit -am 'Add my feature'`)
6. Push to the branch (`git push origin feature/my-feature`)
7. Open a Pull Request

**Guidelines:**

- Maintain test coverage (aim for 80%+ on new code)
- Follow existing code style (black, 88 char lines)
- Add tests for new backends, validators, or dataset builders
- Update docs for any CLI changes
- Backend plugins must implement the `BackendPlugin` ABC

---

## License

MIT License

Copyright (c) 2026 Automation Dataset Factory Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
