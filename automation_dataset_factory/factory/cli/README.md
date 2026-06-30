# CLI

Command-line interface for the Automation Dataset Factory. Provides the main entry point for running dataset generation pipelines with configurable parameters loaded from YAML or JSON configuration files.

## Major Classes

- **FactoryConfig**: Dataclass holding all pipeline configuration parameters including num_workflows, batch_size, seed, strategy, domains, validation flags, output format/path, streaming, checkpoints, LLM paraphrasing, curriculum mode, backend, and logging settings
- **main.py**: CLI entry point that loads configuration, initializes PipelineEngine, and executes the full generation pipeline

## Extension Points

- New CLI commands can be added alongside the existing pipeline runner
- FactoryConfig supports .yaml, .yml, and .json config file loading

## Design Notes

- Configuration is decoupled from pipeline logic via the FactoryConfig dataclass
- Defaults are set for all parameters, allowing minimal configuration for standard use cases
- Delegates to PipelineEngine for all generation and export logic
