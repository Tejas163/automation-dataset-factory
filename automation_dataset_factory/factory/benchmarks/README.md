# Benchmarks

Benchmark dataset generation for evaluating model performance across workflow-related tasks. Produces standardized evaluation sets for planning, repair, translation, optimization, execution prediction, failure analysis, tool selection, and graph reasoning capabilities.

## Major Classes

- **BenchmarkConfig**: Configuration for number of workflows, domains, held-out domains, output directory, and instructions per workflow
- **BenchmarkSet**: Dataclass holding benchmark name, records, description, and metrics
- **BenchmarkGenerator**: Generates 8 benchmark types (planning, repair, translation, optimization, execution prediction, failure analysis, tool selection, graph reasoning) using SynthesisEngine and InstructionEngine
- **BenchmarkGenerator.generate_all()**: Produces all benchmark sets in a single call

## Extension Points

- Add new benchmark types by implementing methods following the generate_*_benchmark pattern
- Custom evaluation logic can be added by extending BenchmarkGenerator

## Design Notes

- Uses held-out domains to test generalization to unseen domains
- Each benchmark uses a different random seed for reproducibility
- Benchmarks are exported as JSONL files for downstream evaluation
