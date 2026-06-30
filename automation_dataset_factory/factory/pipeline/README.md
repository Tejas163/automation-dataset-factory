# Pipeline

V13 end-to-end generation pipeline that orchestrates the complete dataset construction workflow. Coordinates synthesis engine, instruction generation, curriculum assignment, quality scoring, and balancing into a single configurable pipeline with checkpoint/resume support.

## Major Classes

- **PipelineEngine**: Main orchestrator that runs the pipeline stages: synthesize, instruct, score, curriculum, balance, export
- **PipelineConfig**: Configuration for all pipeline stages including synthesis, generation, validation, export, streaming, checkpoints, curriculum, quality, and balancing
- **PipelineStats**: Dataclass holding per-stage statistics (total, pass, fail, skip counts, timing)

## Extension Points

- Pipeline stages can be added, removed, or reordered in PipelineEngine.steps
- Each stage is independently configurable via PipelineConfig sub-configs
- Custom stage implementations can be integrated by extending the stage dispatch

## Design Notes

- Pipeline is streaming-first: records flow through stages without full materialization
- Checkpoint/resume is built into every stage through CheckpointManager
- Quality scoring, curriculum assignment, and balancing are applied as composable filters
- Final export supports multiple formats with configurable field selection
