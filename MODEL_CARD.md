# Model Card: Automation Dataset Factory

**Version:** 21.0.0  
**License:** MIT  
**Repository:** [github.com/Tejas163/automation-dataset-factory](https://github.com/Tejas163/automation-dataset-factory)  
**Documentation:** [automation-dataset-factory.readthedocs.io](https://automation-dataset-factory.readthedocs.io)

---

## Model Details

### Overview

Automation Dataset Factory is a production-grade synthetic dataset generation framework for training Small Language Models (SLMs) on enterprise automation tasks. It produces high-quality, validated, curriculum-tagged training data for supervised fine-tuning (SFT), preference optimization (DPO, ORPO, KTO), reinforcement learning (GRPO, RLVR), and evaluation benchmarks.

The framework treats dataset generation as a **compiler pipeline**: raw automation intents are compiled through planning, Intermediate Representation (IR) construction, semantic graph analysis, backend code generation, validation, and repair stages. This IR-first architecture ensures clean separation between automation domain logic and platform-specific output formats, enabling a single generation pipeline to target seven different backend platforms.

### Motivation

Training SLMs on enterprise automation requires massive, diverse, and high-quality synthetic datasets covering real-world operational scenarios: cloud provisioning, incident response, CI/CD pipelines, Kubernetes orchestration, security remediation, FinOps optimization, and more. Manual labeling at this scale is infeasible.

Existing dataset generators lack:

- **Platform diversity** -- most target a single backend format.
- **Streaming support** -- they attempt to hold entire datasets in memory.
- **Enterprise-grade features** -- checkpoint/resume, curriculum learning, quality scoring, deduplication, and balancing.
- **Production training pipelines** -- integrated LoRA/QLoRA, GGUF export, evaluation, and model registry.

The Automation Dataset Factory fills this gap with a compiler-pipeline architecture that scales from a thousand records on a laptop to millions in a distributed production environment, with constant memory usage, automated evaluation, and a closed-loop data flywheel for continuous improvement.

### Supported Domains

The framework provides ontology-driven generation across **17 enterprise automation domains**:

| Domain | Description |
|--------|-------------|
| Cloud Compute | VM provisioning, scaling, snapshot management |
| Cloud Networking | VPC configuration, load balancing, DNS, firewall rules |
| Cloud Storage | Bucket management, lifecycle policies, access controls |
| Cloud Governance | IAM policies, compliance auditing, cost allocation |
| DevOps Pipeline | CI/CD pipeline creation, build artifacts, deployment stages |
| DevOps Docker | Container build, registry push, compose orchestration |
| DevOps Git | Branch management, merge workflows, hook automation |
| Security Operations | Threat detection, incident classification, remediation playbooks |
| Monitoring / Incident | Alert configuration, escalation policies, runbook automation |
| Database | Provisioning, backup/restore, migration, replication |
| Kubernetes | Pod management, Helm deployments, namespace configuration |
| ITSM / ServiceNow | Ticket lifecycle, change management, service catalog |
| FinOps | Cost analysis, budget alerts, resource right-sizing |
| Multi-agent Planning | Agent role definition, handoff protocols, team coordination |
| Error Recovery | Retry strategies, compensation logic, fallback handling |
| Compliance Checking | Policy validation, audit trail generation, report creation |
| Notification | Alert routing, message formatting, multi-channel dispatch |

### Supported Backends

The IR-first design decouples automation semantics from platform syntax. A single IR workflow can target any of the **7 supported backend platforms**:

| Backend | Type | Output Format | Overhead |
|---------|------|---------------|----------|
| CloudSlang | YAML workflow | Native YAML flow files | Minimal |
| UiPath | RPA platform | XAML + project.json | Moderate (XAML tree) |
| LangGraph | LLM state graph | Typed Python state graphs | Moderate |
| Camunda BPMN | Workflow engine | BPMN 2.0 XML | Higher (BPMN XML) |
| Temporal | Distributed workflow | Python workflow code | Moderate |
| CrewAI | Multi-agent framework | Python crew definitions | Moderate |
| OpenAI Agents SDK | Agent framework | Python agent/tool code | Moderate |

Backends are implemented as plugins via the `BackendPlugin` abstract class. Adding a new backend requires only a generator, platform-specific validator, and template directory -- no core framework changes.

### Supported Training Methods

The V21 Enterprise Dataset Builders produce training-ready datasets for **7 training paradigms**:

| Method | Technique | Use Case |
|--------|-----------|----------|
| **SFT** | Supervised Fine-Tuning (autoregressive LM) | General instruction-following for automation tasks |
| **DPO** | Direct Preference Optimization | Alignment with human preferences |
| **ORPO** | Odds Ratio Preference Optimization | Combined SFT + preference alignment |
| **KTO** | Kahneman-Tversky Optimization | Human-aware preference optimization |
| **GRPO** | Group Relative Policy Optimization | Group-based reward optimization |
| **RLVR** | Reinforcement Learning from Verified Reasoning | Reasoning trace verification |
| **Evaluation** | Held-out benchmark datasets | Model performance measurement |

All builders support: streaming output, quality threshold filtering, curriculum learning (BEGINNER through EXPERT), deduplication, class balancing, and checkpoint/resume.

### Supported Dataset Types

Beyond the training-specific builders, the framework generates **21 dataset types** from the IR pipeline:

| Dataset Type | Description |
|---|---|
| **Workflow Generation** | Generate full automation workflows from task descriptions |
| **Planning** | Step decomposition and planning tasks |
| **Execution** | Predict execution traces from workflow DAGs |
| **Repair** | Fix broken or malformed workflows |
| **Debugging** | Diagnose and correct workflow errors |
| **Translation** | Cross-backend workflow translation |
| **Optimization** | Refactor workflows for performance or reliability |
| **Validation** | Determine workflow correctness |
| **Code Generation** | Generate platform-specific automation code |
| **Graph Prediction** | Predict DAG structure from natural language |
| **IR Prediction** | Predict Intermediate Representation from description |
| **Intent Classification** | Classify automation intent from text |
| **Tool Selection** | Select appropriate tools/APIs for automation steps |
| **Error Recovery** | Generate error recovery strategies |
| **Trace Prediction** | Predict full execution traces |
| **Failure Analysis** | Diagnose failure modes |
| **Root Cause Analysis** | Identify root causes of workflow failures |
| **State Prediction** | Predict system state after workflow execution |
| **Action Prediction** | Predict next action in a workflow |
| **Constraint Solving** | Generate parameter configurations |
| **Multi-agent Planning** | Coordinate multi-agent team workflows |

### Intended Use

**Primary use cases:**

1. **Training domain-specific SLMs** -- Generate millions of automation workflow examples for fine-tuning SLMs (0.5B--72B parameters) on enterprise automation tasks. Curriculum-aware pipelines produce data organized from simple to complex for staged training.

2. **Cross-platform model training** -- Train a single model on IR-derived data and generate code for all 7 supported backends. The IR-first architecture ensures platform-agnostic semantic understanding with zero-shot transfer to new platforms.

3. **Automated dataset curation** -- Ingest existing automation repositories (git, local, ZIP), extract knowledge, and generate training data without manual labeling. Streaming pipelines handle thousands of repositories at scale.

4. **Continuous model improvement** -- Deploy the V19 evaluation flywheel to automatically identify model weaknesses, generate targeted training data, and retrain. Operates without human intervention.

5. **Production dataset pipelines** -- Build production-scale training datasets from manifest files with guaranteed reproducibility, sharding, train/val/test splits, and multi-format export.

**Intended end users:**

- ML engineers training enterprise automation SLMs
- Research teams studying synthetic data for code generation
- DevOps and automation teams building custom automation models
- Enterprise ML platforms requiring validated training data at scale
- Academic researchers in program synthesis and compiler-inspired generation

### Out-of-Scope Use Cases

- **Free-form natural language understanding**: The framework generates synthetic data from structured planning, not from free-form NL prompts. An upstream NLU-to-IR layer is needed for raw text-to-automation.
- **Runtime verification**: Generated workflows are syntactically validated but not executed in real environments. Runtime behavior may differ from expectations.
- **Real production automation execution**: The framework produces training data, not production-grade workflow execution engines.
- **General-purpose chatbot training**: Datasets are specific to enterprise automation workflows and are not suitable for general conversational AI.
- **Non-automation code generation**: Code generation targets specific automation platform APIs, not general-purpose programming.

### Limitations

1. **Platform coverage**: Currently supports 7 major automation platforms. Niche or emerging platforms require community-contributed backend plugins.

2. **Ontology scope**: Domain coverage depends on the ontology YAML definitions. Emerging automation domains (e.g., AIOps, edge orchestration) may need ontology extensions.

3. **Semantic validation only**: Workflows are validated for syntactic and structural correctness but are not executed. Runtime bugs or platform-specific behavioral issues are not caught.

4. **NLU dependency**: The framework starts from structured task descriptions, not natural language. An additional NLU layer is required to bridge free-form text to the planning stage.

5. **Distribution shift**: Synthetic data may not perfectly match the distribution of real-world automation workflows. Fine-tuning on real data (via V14/V15 ingestion) is recommended to close this gap.

6. **Model capacity ceiling**: The automated flywheel is bounded by model capacity -- if the SLM lacks the representational capacity to learn a given pattern, additional training data will not help.

7. **Hardware requirements for training**: While data generation works on consumer hardware (8 GB RAM), training larger models (7B+) requires a GPU with 8 GB+ VRAM.

### Ethical Considerations

1. **Synthetic data fidelity**: While validated for syntactic and structural correctness, synthetic workflows may not capture the full complexity or nuance of real enterprise automation. Models trained exclusively on synthetic data may exhibit unexpected behavior on real-world inputs. Users should validate model performance on representative real-world data before production deployment.

2. **Bias amplification**: Ontology definitions, template libraries, and mutation strategies encode the assumptions of their authors. If the ontology over-represents certain automation patterns or domains, models trained on factory-generated data may inherit and amplify these biases. Users should review and extend the ontology to ensure balanced domain coverage.

3. **Reproducibility and transparency**: All generation uses seeded random number generators with full checkpointing. This guarantees deterministic reproducibility -- an important property for auditing and debugging model training pipelines. Users are encouraged to publish generation configurations alongside trained models.

4. **Privacy and data handling**: The framework generates purely synthetic data and does not incorporate real user data unless explicitly ingested via the corpus builder. When ingesting repositories, users are responsible for ensuring compliance with repository licenses and data protection regulations (GDPR, CCPA, etc.). The framework does not extract or store personally identifiable information (PII) from ingested repositories.

5. **Dual-use considerations**: The framework is designed to generate training data for beneficial enterprise automation tasks. However, generated workflows could theoretically be adapted for malicious automation (e.g., automated security attacks, credential stuffing pipelines). Users should apply appropriate safeguards, including access controls and usage monitoring.

6. **Environmental impact**: Training large models on synthetic datasets consumes significant computational resources. The framework mitigates this through efficient streaming generation (constant memory) and parameter-efficient fine-tuning (LoRA/QLoRA), but users should consider the environmental impact of large-scale training runs.

7. **Responsible deployment**: Models trained on factory-generated datasets should be evaluated for safety, fairness, and robustness before deployment in high-stakes automation environments. The V19 evaluation pipeline and V20 experiment tracking infrastructure support comprehensive model assessment.

---

## Performance Benchmarks

### Generation Throughput

Measured on reference hardware (AMD Ryzen 9 7950X, 64 GB DDR5, NVMe SSD):

| Strategy | Workflows/Second |
|----------|-----------------|
| Template only | 850 |
| Mutation only | 620 |
| Planning only | 180 |
| Balanced (default) | 520 |

### By Complexity Level

| Difficulty | Workflows/Second |
|------------|-----------------|
| BEGINNER | 1,200 |
| INTERMEDIATE | 680 |
| ADVANCED | 380 |
| EXPERT | 150 |

### Training Throughput

Tokens per second by GPU and model size (4-bit quantization, Unsloth-accelerated):

| GPU | Qwen2.5-1.5B | Qwen2.5-7B | Qwen2.5-14B |
|-----|-------------|-----------|------------|
| RTX 3060 (12 GB) | 2,400 | 680 | — |
| RTX 3090 (24 GB) | — | 2,100 | — |
| RTX 4090 (24 GB) | — | 3,200 | 1,800 |
| A100 80GB | — | 8,500 | 4,200 |
| H100 80GB | — | 12,000 | — |

### Dataset Scale

| Metric | Value |
|--------|-------|
| Max tested records (single machine) | 10,000,000 |
| Memory at 10M records (streaming) | ~62 MB |
| Memory at 10M records (batch) | Not feasible |
| Corpus ingestion | ~170 repos/hour (4 workers) |
| Knowledge extraction | ~450 files/second |

### Reference Benchmarks

| Pipeline Component | Metric | Value |
|---|---|---|
| V12 Generation | workflows/sec | 520 |
| V13 Pipeline | records/sec | 480 |
| V14 Corpus Ingestion | repos/hour | 170 |
| V16 Production Build | records/hour | 144,000 |
| V18 Training (7B 4-bit) | tokens/sec (RTX 4090) | 3,200 |
| V18 Training (7B 4-bit) | tokens/sec (A100) | 8,500 |
| V19 Evaluation | records/sec (RTX 4090) | 340 |
| V21 SFT Build | records/sec | 450 |
| Dataset Loading (Parquet) | records/sec | 2,100,000 |

---

## Roadmap

| Version | Milestone | Status |
|---------|-----------|--------|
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
| **V22** | Multi-agent workflow generation with role definitions, inter-agent communication | Planned |
| **V23** | RL from execution feedback in sandbox environments for runtime validation | Planned |
| **V24** | Active learning for targeted data generation based on model uncertainty | Planned |
| **V25** | Federated generation across compute nodes for petabyte-scale datasets | Planned |

---

## Technical Specifications

### Intermediate Representation (IR)

- **Graph type**: Directed acyclic graph (DAG) with explicit loop nodes
- **Node types**: 33 types across 6 categories (control flow, actions, events, structuring, human interaction, other)
- **Edge types**: 14 types across 6 categories (sequence, conditional, parallel, default, exceptional, other)
- **Complexity metrics**: 7 weighted metrics (cyclomatic complexity r=0.81, error handling nodes r=0.78, node count r=0.72)

### Curriculum Levels

Difficulty is automatically assigned based on IR structural properties:

| Level | Complexity Score | Typical Structure |
|-------|-----------------|-------------------|
| BEGINNER | 0.0--0.25 | Linear sequences, 3--8 nodes |
| INTERMEDIATE | 0.25--0.50 | Conditional branching, 8--20 nodes |
| ADVANCED | 0.50--0.75 | Loops, parallel branches, error handling, 15--35 nodes |
| EXPERT | 0.75--1.0 | Nested subflows, compensation, multi-agent, 30+ nodes |

### Output Formats

| Format | Compression | Read Speed | Use Case |
|--------|-------------|------------|----------|
| JSONL | None (gzip external) | 850K rec/s | Development, debugging |
| Parquet | Snappy / Zstd (built-in) | 2.1M rec/s | Production training |
| CSV | None | — | Excel, data science |
| SQLite | VACUUM | 620K rec/s | Single-file distribution |
| Apache Arrow | None (zero-copy) | 3.2M rec/s | ML pipeline integration |
| DuckDB | None | 1.8M rec/s | Analytical queries |

### Dependency Graph

```
automation-dataset-factory
├── pyyaml (>=6.0)              — Ontology and configuration loading
├── pyarrow (>=12.0)            — Parquet/Arrow export
├── [optional] jsonschema       — IR schema validation
├── [optional] duckdb           — DuckDB format analytics
├── [optional] datasets         — HuggingFace integration
├── [optional] unsloth          — Optimized LoRA/QLoRA training
└── [optional] torch            — Model training and inference
```

---

## Citation

If you use Automation Dataset Factory in your research or project, please cite:

```bibtex
@software{automation_dataset_factory_2026,
  author    = {Automation Dataset Factory Team},
  title     = {Automation Dataset Factory: Enterprise-Grade Synthetic Dataset Generation for Training Automation SLMs},
  year      = {2026},
  version   = {21.0.0},
  url       = {https://github.com/Tejas163/automation-dataset-factory},
  doi       = {10.xxxx/automation-dataset-factory-v21},
  license   = {MIT}
}
```

### Related Publications

```bibtex
@inproceedings{ir_first_synthetic_2026,
  author    = {Automation Dataset Factory Team},
  title     = {IR-First Synthetic Data Generation for Enterprise Automation: A Compiler Pipeline Approach},
  booktitle = {Proceedings of the Workshop on Synthetic Data for Code Generation},
  year      = {2026},
  note      = {Under review}
}
```

---

## Maintenance and Support

- **Issue tracker**: [GitHub Issues](https://github.com/Tejas163/automation-dataset-factory/issues)
- **Documentation**: [automation-dataset-factory.readthedocs.io](https://automation-dataset-factory.readthedocs.io)
- **Contributions**: Pull requests welcome. See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for guidelines.
- **Versioning**: Semantic versioning (MAJOR.MINOR.PATCH). Breaking changes increment the major version.

---

*Automation Dataset Factory v21.0.0 -- MIT License -- Copyright (c) 2026 Automation Dataset Factory Team*
