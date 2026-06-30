# Automation Dataset Factory

Top-level package for the RPA Language Model dataset generation pipeline. Orchestrates the complete workflow from repository ingestion through synthetic workflow generation, instruction construction, quality scoring, curriculum assignment, dataset balancing, and multi-format export. Designed to produce high-quality SFT datasets for training language models on enterprise automation tasks across 20+ backend technologies.

## Major Packages

- **factory/ir**: Intermediate Representation models (Workflow, Node, Edge, SFTRecord)
- **factory/synthesis**: SynthesisEngine — orchestrates workflow generation via templates, mutation, and planning
- **factory/planning**: WorkflowPlanner — ontology-driven workflow plan generation
- **factory/ontology**: OntologyLoader — YAML-based domain ontology loading and querying
- **factory/mutation**: MutationEngine — 10+ mutation types for workflow diversification
- **factory/templates**: TemplateEngine — workflow template management and instantiation
- **factory/validators**: WorkflowValidator — schema, graph, IR, and backend validation
- **factory/exporters**: JSONL, Parquet, CSV, SQLite, DuckDB, Arrow, HuggingFace exporters
- **factory/plugins**: PluginManager, BackendPlugin system for extensible backend support
- **factory/cli**: CLI entry point and FactoryConfig
- **factory/corpus**: CorpusPipeline — end-to-end repository ingestion pipeline
- **factory/pipeline**: PipelineEngine — V13 generation-to-SFT pipeline
- **factory/production**: ProductionPipeline — V16 production dataset builder
- **factory/datasets**: V21 Enterprise Dataset Builders (SFT, DPO, ORPO, KTO, GRPO, RLVR, Evaluation)
- **factory/trainer**: TrainingOrchestrator — Unsloth-based training with curriculum, evaluation, and export
- **factory/leaderboard**: ModelLeaderboard — model ranking and comparison
- **factory/experiments**: ExperimentManager — experiment tracking and run management

## Extension Points

- Add new backends by implementing BackendPlugin in factory/plugins/backends/
- Add new parsers by extending BaseParser in factory/parsers/
- Add new task families by adding to TaskFamily and SFT_TASK_TEMPLATES
- Add new mutation types by subclassing in factory/mutation/engine.py
- Register custom validators via WorkflowValidator.register()

## Design Notes

- All workflow data uses a canonical Intermediate Representation (IR) before backend-specific translation
- Pipeline is streaming-first — designed for large-scale generation without loading everything in memory
- Checkpoint/resume is built into every long-running component (corpus, production, trainer)
- Quality scoring, curriculum assignment, and balancing are applied as composable filters
- Plugin architecture enables backend-agnostic core with technology-specific code generation
