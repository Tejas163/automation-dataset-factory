# Experiments

Experiment tracking and management system for dataset generation and model training runs. Provides a structured database-backed framework for logging configurations, metrics, artifacts, and comparisons across experimental runs.

## Major Classes

- **ExperimentManager**: Main orchestrator that creates, logs, and compares experiments with SQLite-backed persistent storage
- **ExperimentConfig**: Configuration for experiment name, description, hyperparameters, tags, and tracking settings
- **ExperimentRun**: Dataclass representing a single run with run_id, config snapshot, metrics, artifacts, status, start/end time
- **ExperimentComparator**: Utility for comparing multiple runs across metrics and generating comparison reports
- **ExperimentNotFoundError**: Custom exception for missing experiment lookups

## Extension Points

- Custom artifact types can be added to ExperimentManager._save_artifact
- Alternative storage backends can be implemented by subclassing ExperimentManager

## Design Notes

- All run data is persisted in a SQLite database with automatic schema creation
- Supports run comparison across arbitrary metric sets
- Configurations are stored as JSON snapshots for reproducibility
- Runs can be tagged and filtered for organized experiment management
