# Factory Package

Core package containing all modules for the automation dataset generation pipeline. Provides the IR model definitions, synthesis engine, planning, mutation, validation, export, and end-to-end pipeline orchestration. This is the central library upon which all dataset generation workflows are built.

## Major Packages

- **ir/**: Intermediate Representation models and schema
- **synthesis/**: Workflow generation orchestration
- **planning/**: Ontology-driven workflow planning
- **mutation/**: Workflow mutation engine
- **templates/**: Workflow template management
- **validators/**: Multi-layer workflow validation
- **exporters/**: Multi-format dataset export
- **plugins/**: Backend plugin system
- **pipeline/**: V13 generation pipeline
- **corpus/**: Repository ingestion pipeline
- **production/**: V16 production dataset pipeline
- **datasets/**: V21 enterprise dataset builders
- **trainer/**: Model training orchestration
- **cli/**: Command-line interface
- **metrics/**: Workflow metrics collection
- **metrics_v19/**: V19 training/evaluation/benchmark metrics

## Design Notes

- All modules import from ir.models as the canonical data representation
- Long-running components support checkpoint/resume via checkpoints module
- Streaming is the default for all data pipelines to handle large-scale generation
- The synthesis engine composes templates, mutation, and planning in a single configurable pipeline
