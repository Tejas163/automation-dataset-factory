# Automation Dataset Factory v1.0.0 — Release Notes

**Release date:** 2026-06-30  
**Repository:** [github.com/Tejas163/automation-dataset-factory](https://github.com/Tejas163/automation-dataset-factory)  
**Documentation:** [automation-dataset-factory.readthedocs.io](https://automation-dataset-factory.readthedocs.io)  
**License:** MIT

---

## What's New

We are proud to announce the **first public release** of the Automation
Dataset Factory — a production-grade synthetic dataset generation framework
for training Small Language Models (SLMs) on enterprise automation.

This release consolidates ten internal research iterations (V12–V21) into a
single stable, documented, and production-ready package. What was once an
internal research codebase is now a polished open-source framework with
comprehensive documentation, diagrams, examples, API reference, community
standards, and a full developer experience.

### Highlights

- **17 enterprise automation domains** — Cloud, DevOps, Security,
  Kubernetes, Database, ITSM, FinOps, and more
- **7 backend platforms** — CloudSlang, UiPath, LangGraph, Camunda BPMN,
  Temporal, CrewAI, OpenAI Agents SDK — all from a single IR pipeline
- **7 training paradigms** — SFT, DPO, ORPO, KTO, GRPO, RLVR, Evaluation
- **21 dataset types** — Workflow generation, planning, execution, repair,
  debugging, translation, optimization, validation, graph prediction, IR
  prediction, intent classification, tool selection, error recovery, trace
  prediction, failure analysis, root cause analysis, state prediction, action
  prediction, constraint solving, multi-agent planning, code generation
- **Streaming generation** — Constant memory usage at any scale. Generate
  millions of records on a laptop (62 MB at 10M records)
- **Compiler pipeline architecture** — Planning, IR construction, semantic
  graph, backend generation, validation, repair, export
- **Automatic curriculum learning** — 4 difficulty levels (BEGINNER through
  EXPERT) derived from IR structural properties
- **Production training pipeline** — LoRA/QLoRA, Unsloth acceleration,
  GGUF export, hardware profiles for Colab through H100
- **Automated data flywheel** — Evaluate, analyze errors, mine hard
  examples, regenerate, retrain — converge in 3--5 iterations
- **Corpus ingestion** — Ingest git repositories, auto-detect 18 automation
  technologies, extract workflows and knowledge
- **Enterprise knowledge extraction** — APIs, patterns, errors,
  configurations, documentation, examples from code repositories
- **Experiment tracking** — SQLite-backed runs, model zoo, leaderboard,
  comparison reports
- **Plugin architecture** — Add new backends with just a generator +
  validator + templates

### What's Included in This Release

| Asset | Count | Description |
|-------|-------|-------------|
| Python source files | ~470 | Core framework across 47 packages |
| Documentation pages | 14 | 21,000+ lines of structured docs |
| Architecture diagrams | 8 | Mermaid + SVG rendered |
| Example walkthroughs | 6 | End-to-end usage from generation to deployment |
| Folder READMEs | 49 | Per-package documentation |
| Community standards | 8 | Issue/PR templates, contributing guide, etc. |
| Google-style docstrings | ~120 files | Full API documentation |
| Test suites | 21 | Unit, integration, and end-to-end |
| Supported model architectures | 6 families | Qwen2.5/3, Llama3, Mistral, Phi, Gemma |
| Supported output formats | 6 | JSONL, Parquet, CSV, SQLite, DuckDB, Arrow |

### Quick Start

```bash
pip install automation-dataset-factory

# Generate 10K workflows in ~20 seconds
adf generate -n 10000 -o my_dataset.jsonl

# Build an SFT dataset
adf build-sft -i my_dataset.jsonl -o sft.jsonl

# Train a model
adf train \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --dataset-dir my_dataset \
  --output-dir output \
  --epochs 3
```

### Performance Snapshot

| Operation | Throughput | Hardware |
|-----------|------------|----------|
| Workflow generation (balanced) | 520 wf/s | Ryzen 9 7950X |
| Dataset loading (Parquet) | 2.1M rec/s | NVMe SSD |
| Training (7B, 4-bit) | 3,200 tok/s | RTX 4090 |
| Training (7B, 4-bit) | 8,500 tok/s | A100 80GB |
| Corpus ingestion | 170 repos/hr | 4 workers |
| Streaming memory (10M records) | ~62 MB | Any |

### Acknowledgments

Built on the shoulders of open-source:

- **Unsloth** — Accelerated LoRA/QLoRA training kernels
- **bitsandbytes** — 4-bit quantization
- **HuggingFace Transformers & Datasets** — Model loading and dataset
  ecosystem
- **PyArrow** — High-performance columnar data
- **PyYAML** — Ontology and configuration

---

## Known Limitations

1. **Platform coverage** — 7 backends supported. Niche platforms need
   community contributions.
2. **No runtime execution** — Workflows are syntactically validated but not
   executed in real automation environments.
3. **NLU dependency** — Requires structured task descriptions, not free-form
   natural language. An upstream NLU-to-IR layer is needed for raw text.
4. **Ontology scope** — Domain coverage depends on YAML ontology. Emerging
   domains (AIOps, edge orchestration) may need extensions.
5. **GPU required for training** — Data generation works on CPU (8 GB RAM
   minimum), but training 7B+ models requires a GPU with 8 GB+ VRAM.
6. **Distribution shift** — Synthetic data may not match real-world
   distributions. Ingestion of real repositories (V14/V15) recommended.

See [docs/Overview.md](docs/Overview.md) and [MODEL_CARD.md](MODEL_CARD.md)
for complete details.

---

## Future Roadmap

| Version | Focus | Target |
|---------|-------|--------|
| **1.1.0** | Bug fixes, performance optimizations, additional tests | Q3 2026 |
| **1.2.0** | Multi-agent workflow generation (V22) | Q3 2026 |
| **1.3.0** | RL from execution feedback in sandbox environments (V23) | Q4 2026 |
| **2.0.0** | Active learning for targeted regeneration (V24) | Q1 2027 |
| **2.1.0** | Federated generation across compute nodes (V25) | Q2 2027 |

---

## Migration from Internal Versions

If you were using any internal V12–V21 research code, see
[MIGRATION_GUIDE.md](MIGRATION_GUIDE.md) for upgrade paths.

For fresh installations, no migration is needed — simply install and start.

---

## Contributing

We welcome contributions! See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for
guidelines.

Key contribution areas:
- New backend plugins for additional automation platforms
- Domain ontology extensions
- Additional mutation types
- Performance optimizations
- Test coverage improvements
- Documentation enhancements

---

## Links

- **GitHub**: [github.com/Tejas163/automation-dataset-factory](https://github.com/Tejas163/automation-dataset-factory)
- **Docs**: [automation-dataset-factory.readthedocs.io](https://automation-dataset-factory.readthedocs.io)
- **Issues**: [github.com/Tejas163/automation-dataset-factory/issues](https://github.com/Tejas163/automation-dataset-factory/issues)
- **PyPI**: [pypi.org/project/automation-dataset-factory](https://pypi.org/project/automation-dataset-factory)

---

*Automation Dataset Factory v1.0.0 — MIT License — Copyright (c) 2026 Automation Dataset Factory Team*
