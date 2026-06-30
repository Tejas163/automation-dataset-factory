# Production

V16 production dataset builder pipeline for large-scale, fault-tolerant dataset generation. Orchestrates 11 sub-modules in a configurable sequence with streaming, checkpointing, and comprehensive error handling for production environments.

## Major Classes

- **ProductionPipeline**: Main orchestrator that coordinates Generator, Ingester, Tagger, Filter, Mutator, Scorer, Curriculator, Balancer, Builder, Exporter, and Reporter stages
- **ProductionConfig**: Configuration for all 11 sub-modules, number of workflows, batch size, backend, output format/path, streaming buffer, checkpoint settings, and logging
- **ProductionStats**: Statistics dataclass tracking generated, filtered, mutated, scored, built, and exported counts

## Extension Points

- Individual stages can be replaced with custom implementations in ProductionPipeline.stages
- ProductionConfig supports per-stage configuration for granular control
- New stages can be added by extending the stage execution logic in ProductionPipeline.run()

## Design Notes

- Streaming-first: workflows flow through stages without full in-memory collection
- Checkpoint/resume is built in via CheckpointManager for fault tolerance
- Each stage logs its own statistics for comprehensive production monitoring
- Designed for running at scale (100K+ workflows) without exhausting memory
