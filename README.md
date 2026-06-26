# Automation Dataset Factory V12

Production-grade synthetic dataset generation framework for training Small Language Models on enterprise automation.

Supports **17 enterprise automation domains** across **7 backends** using a compiler-pipeline architecture with canonical Intermediate Representation.

## Architecture

```
Planning → IR → Semantic Graph → Backend Generator → Validator → Repair → Exporter
```

Every workflow passes through the IR before backend generation, ensuring clean separation of concerns.

## Supported Backends

- **CloudSlang** — Full YAML flow generation
- **UiPath** — XAML + project.json generation
- **LangGraph** — Typed state graphs with checkpointing
- **Camunda BPMN** — BPMN 2.0 XML generation
- **Temporal** — Python workflow definitions
- **CrewAI** — Multi-agent crew definitions
- **OpenAI Agents SDK** — Agent/tool definitions

## Quick Start

```bash
pip install -e ".[test]"

# Generate 10K workflows
adf generate -n 10000 -o datasets/training.jsonl

# Generate with specific strategy
adf generate -n 1000 --strategy balanced -o datasets/balanced.jsonl

# Generate 1M workflows (production)
adf generate -n 1000000 -o datasets/production.jsonl -f parquet

# Preview a workflow
adf preview datasets/training.jsonl --format mermaid

# Get dataset statistics
adf stats datasets/training.jsonl

# Benchmark generation speed
adf benchmark -n 5000
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `generate` | Generate synthetic workflow dataset |
| `validate` | Validate workflow files |
| `export` | Convert between formats |
| `stats` | Dataset statistics |
| `preview` | Preview workflow structure |
| `visualize` | Generate Mermaid/Graphviz output |
| `benchmark` | Benchmark generation speed |
| `replay` | Replay engine operations |
| `sample` | Generate sample dataset |

## Dataset Formats

- JSONL (streaming)
- Parquet (columnar)
- CSV (tabular)
- SQLite (relational)

## Dataset Types

Produces 20+ dataset types: Planning, Execution, Repair, Debugging, Transformation, Optimization, Validation, Code Generation, Workflow Generation, Graph Prediction, IR Prediction, Intent Classification, Tool Selection, Error Recovery, Trace Prediction, Failure Analysis, Root Cause Analysis, State Prediction, Action Prediction, Constraint Solving, Multi-agent Planning

## Enterprise Domains

Cloud (AWS, Azure, GCP), DevOps, Kubernetes, Docker, FinOps, Incident Management, Monitoring, Security, Compliance, ITSM, ServiceNow, SAP, Database, Backup, Disaster Recovery, CI/CD, Networking, VMWare, Storage, Identity, Healthcare, Finance, Insurance, Manufacturing, Retail, HR, Legal, Government, RPA, Infrastructure

## License

MIT
