# Automation Dataset Factory V12 Architecture

## Pipeline Design

The factory follows a compiler pipeline architecture:

```
Raw Prompt/Plan
    ↓
[Planning Module] — Ontology-driven step decomposition
    ↓
[IR Construction] — Canonical Intermediate Representation (Workflow DAG)
    ↓
[Semantic Graph] — Role-based semantic analysis
    ↓
[Backend Generator] — Platform-specific code generation (CloudSlang, UiPath, etc.)
    ↓
[Validator] — Schema, graph, IR, and platform validation
    ↓
[Repair] — Automatic error correction
    ↓
[Exporter] — JSONL, Parquet, CSV, SQLite
```

## Key Design Decisions

1. **IR-First Architecture**: No backend generates directly from prompts. All pass through IR.
2. **Plugin Backends**: Adding a new platform requires only backend.py + validator.py + templates/
3. **Streaming Generation**: Constant memory usage even at millions of records
4. **DAG Representation**: Every workflow represented as a DAG with full cycle/loop support
5. **Semantic Deduplication**: Multiple deduplication strategies (graph, embedding, semantic)

## Module Map

```
automation_dataset_factory/
  factory/
    ir/          — Intermediate Representation models, schema, visitor
    planning/    — Ontology-driven workflow planning
    semantic/    — Semantic role analysis and pattern detection
    ontology/    — Domain ontology loader (YAML-based)
    validators/  — Schema, graph, IR, platform validators
    mutation/    — 10+ mutation types for data diversity
    templates/   — 10 predefined workflow templates
    synthesis/   — Orchestration engine (planner/template/mutation)
    graph/       — DAG construction utilities
    exporters/   — JSONL, Parquet, CSV, SQLite
    metrics/     — Quality and complexity metrics
    replay/      — Deterministic replay records
    visualization/ — Mermaid, GraphViz, text renderers
    llm/         — LLM paraphrasing hooks
    execution/   — Simulated execution engine
    cli/         — Command-line interface
    plugins/     — Backend plugin system
```

## Plugin System

Each backend must implement:

```python
class BackendPlugin(ABC):
    def generate(self, workflow: Workflow) -> str: ...
    def validate(self, workflow: Workflow) -> List[ValidationResult]: ...
```

## Validation Pipeline

1. Schema Validation — structural correctness
2. Graph Validation — reachability, cycle detection
3. IR Validation — parameter types, retry/timeout bounds
4. Backend Validation — platform-specific rules

## Mutation Types

- Parameter Mutation — value perturbation
- Control Flow Mutation — retry, timeout, condition, loop, compensation
- Graph Mutation — parallel branches, human approval, node splitting
- Domain Mutation — domain-specific transformations
- Semantic Mutation — role-based transformations
