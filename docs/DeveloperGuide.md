# Developer Guide

## Setting Up the Development Environment

### Prerequisites

- Python 3.11 or higher
- Git
- A CUDA-capable GPU (optional, for training development)

### Setup Steps

```bash
# 1. Clone the repository
git clone https://github.com/Tejas163/automation-dataset-factory.git
cd automation-dataset-factory

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install in development mode
pip install -e ".[test,all]"

# 4. Verify installation
adf --help
python -m pytest tests/ -x -q

# 5. (Optional) Install pre-commit hooks
pip install pre-commit
pre-commit install
```

### Development Dependencies

```bash
# Install additional development tools
pip install pytest pytest-cov pytest-benchmark mypy black ruff
pip install ipython jupyter  # For exploration and notebooks
```

## Repository Structure Deep Dive

```
automation-dataset-factory/
|
+-- automation_dataset_factory/
|   +-- __init__.py                    # Package metadata
|   +-- factory/
|       +-- __init__.py                # Factory module exports
|       +-- cli/                       # Command-line interface
|       |   +-- main.py                # Argument parser + command handlers
|       |   +-- config.py              # Configuration management
|       +-- ir/                        # Intermediate Representation
|       |   +-- models.py              # Workflow, Node, Edge, enums
|       |   +-- schema.py              # JSON schema + validation
|       |   +-- visitor.py             # IR visitor pattern
|       +-- planning/                  # Workflow planning
|       |   +-- planner.py             # Ontology-based planner
|       +-- templates/                 # Workflow templates
|       |   +-- engine.py              # Template loading and instantiation
|       +-- mutation/                  # Mutation engine
|       |   +-- engine.py              # 10+ mutation types
|       +-- synthesis/                 # Generation orchestrator
|       |   +-- engine.py              # SynthesisEngine class
|       +-- parsers/                   # Technology parsers (18 parsers)
|       |   +-- base.py               # Parser base class
|       |   +-- cloudslang.py          # CloudSlang parser
|       |   +-- uipath.py              # UiPath XAML parser
|       |   +-- langgraph.py           # LangGraph parser
|       |   +-- ...
|       +-- plugins/                   # Plugin system
|       |   +-- manager.py             # PluginManager
|       |   +-- backends/              # Backend plugins
|       |       +-- cloudslang/        # CloudSlang backend
|       |       +-- uipath/            # UiPath backend
|       |       +-- ...
|       +-- pipeline/                  # V13 pipeline
|       |   +-- engine.py              # PipelineEngine
|       +-- corpus/                    # V14 corpus builder
|       |   +-- pipeline.py            # CorpusPipeline
|       |   +-- config.py              # CorpusConfig
|       +-- knowledge/                 # V15 knowledge extraction
|       |   +-- __init__.py            # KnowledgeExtractionEngine
|       |   +-- api_extractor.py       # API call extraction
|       |   +-- pattern_extractor.py   # Pattern extraction
|       |   +-- error_extractor.py     # Error handling extraction
|       |   +-- config_extractor.py    # Configuration extraction
|       |   +-- docs_extractor.py      # Documentation extraction
|       |   +-- examples_extractor.py  # Example extraction
|       |   +-- ontology_builder.py    # Ontology construction
|       |   +-- entity_linker.py       # Cross-referencing
|       |   +-- reasoning.py           # Reasoning traces
|       +-- production/                # V16 production builder
|       |   +-- runner.py              # ProductionPipeline
|       |   +-- manifest.py            # Manifest loading
|       |   +-- scheduler.py           # Production scheduling
|       |   +-- sharding.py            # Shard creation
|       |   +-- splits.py              # Train/val/test splits
|       |   +-- deduplicator.py        # Record deduplication
|       |   +-- validator.py           # Shard validation
|       |   +-- tokenizer.py           # Token counting
|       |   +-- statistics.py          # Dataset statistics
|       |   +-- reports.py             # Production reports
|       |   +-- packaging.py           # Multi-format packaging
|       +-- datasets/                  # V21 dataset builders
|       |   +-- base.py                # DatasetBuilder base class
|       |   +-- schemas.py             # Record schemas
|       |   +-- streaming.py           # Streaming I/O
|       |   +-- quality.py             # Quality filtering
|       |   +-- curriculum.py          # Curriculum scheduling
|       |   +-- dedup.py               # Deduplication
|       |   +-- balancing.py           # Class balancing
|       |   +-- checkpoint.py          # Checkpoint/resume
|       |   +-- plugins.py             # Dataset plugin system
|       +-- trainer/                   # V18 training orchestrator
|       |   +-- orchestrator.py        # TrainingOrchestrator
|       |   +-- unsloth_trainer.py     # Unsloth wrapping
|       |   +-- curriculum_runner.py   # Curriculum stages
|       |   +-- evaluation.py          # Model evaluation
|       |   +-- benchmark.py           # Benchmark suite
|       |   +-- inference.py           # Inference engine
|       |   +-- checkpoint.py          # Training checkpoint
|       |   +-- merger.py              # LoRA merging
|       |   +-- gguf.py                # GGUF export
|       |   +-- quantization.py        # Quantization
|       |   +-- model_card.py          # Model card generation
|       |   +-- exporter.py            # Model export
|       |   +-- configs.py             # Hardware profiles
|       |   +-- model_zoo.py           # Model registry
|       +-- flywheel/                  # V19 flywheel
|       |   +-- pipeline.py            # Flywheel pipeline
|       +-- experiments/               # V20 experiment tracking
|       |   +-- database.py            # SQLite database
|       |   +-- manager.py             # ExperimentManager
|       |   +-- run.py                 # Run management
|       |   +-- artifact.py            # Artifact tracking
|       |   +-- comparison.py          # Run comparison
|       |   +-- config.py              # Experiment configs
|       +-- leaderboard/               # Model leaderboard
|       |   +-- board.py               # Leaderboard management
|       |   +-- rankings.py            # Ranking categories
|       +-- reports/                   # Report generation
|       |   +-- generator.py           # Report builder
|       +-- streaming/                 # Streaming I/O
|       |   +-- worker.py              # Parallel workers
|       |   +-- writer.py              # Stream writers
|       +-- quality/                   # Quality scoring
|       |   +-- scorer.py              # QualityScorer
|       +-- curriculum/                # Curriculum assignment
|       |   +-- assigner.py            # CurriculumAssigner
|       +-- balancer/                  # Class balancing
|       |   +-- engine.py              # BalancerEngine
|       +-- benchmarks/                # Benchmark datasets
|       |   +-- datasets.py            # BenchmarkGenerator
|       +-- validators/                # Validation
|       |   +-- base.py                # WorkflowValidator
|       +-- ontology/                  # Ontology loading
|       |   +-- loader.py              # OntologyLoader
|       +-- execution/                 # Workflow execution
|       |   +-- engine.py              # ExecutionEngine
|       +-- replay/                    # Deterministic replay
|       |   +-- engine.py              # ReplayEngine
|       +-- ingest/                    # Repository ingestion
|       |   +-- scanner.py             # File scanning
|       |   +-- detector.py            # Technology detection
|       |   +-- extractor.py           # Workflow extraction
|       |   +-- doc_extractor.py       # Doc extraction
|       +-- repositories/              # Repository fetching
|       |   +-- fetcher.py             # RepositoryFetcher
|       +-- cleanup/                   # Workspace cleanup
|       |   +-- cleanup.py             # RepositoryCleanup
|       |   +-- monitor.py             # Disk monitoring
|       +-- storage/                   # Disk management
|       |   +-- manager.py             # DiskManager
|       +-- training/                  # Training utilities
|       |   +-- dataset_builder.py     # Training dataset prep
|       |   +-- tokenizer.py           # Tokenizer wrapper
|       |   +-- curriculum.py          # Curriculum planner
|       |   +-- sequence_builder.py    # Sequence construction
|       |   +-- packing.py             # Sequence packing
|       |   +-- mixture.py             # Dataset mixture
|       |   +-- sampling.py            # Data sampling
|       |   +-- exporter.py            # Training data export
|       |   +-- statistics.py          # Training statistics
|       |   +-- validation.py          # Training validation
|       |   +-- configs.py             # Training configs
|       +-- evaluation/                # V19 evaluation
|       |   +-- evaluator.py           # ModelEvaluator
|       |   +-- registry.py            # Metric registry
|       +-- metrics/                   # V12 metrics
|       |   +-- collector.py           # MetricsCollector
|       +-- metrics_v19/               # V19 metrics
|       |   +-- collector.py           # V19 MetricsCollector
|       +-- error_analysis/            # Error analysis
|       |   +-- analyzer.py            # ErrorAnalyzer
|       +-- hard_examples/             # Hard example mining
|       |   +-- miner.py               # HardExampleMiner
|       +-- regeneration/              # Data regeneration
|       |   +-- engine.py              # RegenerationEngine
|       +-- visualization/             # Workflow visualization
|       |   +-- renderer.py            # WorkflowRenderer
|       +-- llm/                       # LLM client
|       |   +-- client.py              # LLMClient
|       +-- semantic/                  # Semantic analysis
|       +-- graph/                     # DAG utilities
|       +-- instructions/              # Instruction generation
|       |   +-- base.py                # TaskFamily definitions
|       |   +-- generators.py          # InstructionEngine
|       +-- exporters/                 # Format exporters
|       |   +-- base.py                # Exporter base
+-- tests/
|   +-- __init__.py
|   +-- test_ir.py                     # IR model tests
|   +-- test_mutation.py               # Mutation tests
|   +-- test_synthesis.py              # Synthesis tests
|   +-- test_backends.py               # Backend plugin tests
|   +-- test_validators.py             # Validator tests
|   +-- test_ontology.py               # Ontology tests
|   +-- test_integration.py            # Integration tests
|   +-- test_v13_pipeline.py           # V13 pipeline tests
|   +-- test_v14_corpus.py             # V14 corpus tests
|   +-- test_v15_knowledge.py          # V15 knowledge tests
|   +-- test_v16_production.py         # V16 production tests
|   +-- test_v17_training.py           # V17 training tests
|   +-- test_v18_trainer.py            # V18 trainer tests
|   +-- test_v19_flywheel.py           # V19 flywheel tests
|   +-- test_v20_experiments.py        # V20 experiment tests
|   +-- test_v21_datasets.py           # V21 dataset tests
|   +-- test_v21_e2e.py                # V21 end-to-end tests
+-- configs/                           # Default configuration files
+-- docs/                              # Documentation
+-- examples/                          # Example scripts
+-- pyproject.toml                     # Project metadata
+-- README.md                          # Project overview
```

## Coding Standards and Conventions

### Python Style

The project follows PEP 8 with the following additional conventions:

- **Line length**: 100 characters maximum.
- **Indentation**: 4 spaces (no tabs).
- **Imports**: Grouped as standard library, third-party, local. Alphabetical within groups.
- **Type hints**: Required for all function signatures. Use `Optional`, `List`, `Dict` from `typing`.
- **Docstrings**: Google style for public APIs. One-line docstrings for simple methods.
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_CASE` for constants.
- **String quotes**: Double quotes for strings by convention.

```python
from typing import Any, Dict, List, Optional


class ExampleClass:
    """Brief description of the class.

    More detailed description with usage examples.
    """

    def example_method(self, param1: str, param2: Optional[int] = None) -> Dict[str, Any]:
        """Brief description of the method.

        Args:
            param1: Description of param1.
            param2: Description of param2 (default: None).

        Returns:
            Description of return value.

        Raises:
            ValueError: If param1 is empty.
        """
        if not param1:
            raise ValueError("param1 must not be empty")
        return {"param1": param1, "param2": param2}
```

### Code Conventions

- **Dataclasses** over dictionaries for structured data. Use `field(default_factory=...)` for mutable defaults.
- **Enums** over string constants for fixed sets of values.
- **Generators** over lists for large collections. Always prefer streaming.
- **Configuration dataclasses** with sensible defaults for each component.
- **Abstract base classes** for extensible components (plugins, parsers, backends).
- **Context managers** for resource management (files, connections, GPU memory).

## Testing Guide

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_ir.py -v

# Run tests matching a pattern
pytest tests/ -k "test_generate"

# Run with coverage
pytest tests/ --cov=automation_dataset_factory --cov-report=html

# Fast tests (skip slow integration tests)
pytest tests/ -m "not slow"

# Benchmark tests
pytest tests/ --benchmark-only
```

### Writing Tests

Tests follow these conventions:

- **One test file per module**: `test_<module>.py` in the `tests/` directory.
- **Test class per component**: `Test<ComponentName>` for related tests.
- **Test function per behavior**: `test_<method>_<scenario>` naming.
- **Arrange-Act-Assert**: Clear separation of setup, execution, and verification.

```python
import pytest
from automation_dataset_factory.factory.ir.models import Workflow, Node, Edge, NodeType, EdgeType


class TestWorkflow:
    def test_add_node_adds_to_dict(self):
        workflow = Workflow()
        node = Node(name="test_node", node_type=NodeType.TASK)
        node_id = workflow.add_node(node)
        assert node_id in workflow.nodes
        assert workflow.nodes[node_id] is node

    def test_topological_sort_simple_sequence(self):
        workflow = Workflow()
        n1 = Node(name="start", node_type=NodeType.START)
        n2 = Node(name="task", node_type=NodeType.TASK)
        n3 = Node(name="end", node_type=NodeType.END)

        workflow.add_node(n1)
        workflow.add_node(n2)
        workflow.add_node(n3)
        workflow.add_edge(Edge(source_id=n1.id, target_id=n2.id))
        workflow.add_edge(Edge(source_id=n2.id, target_id=n3.id))
        workflow.start_node_id = n1.id

        order = workflow.topological_sort()
        assert order.index(n2.id) > order.index(n1.id)
        assert order.index(n3.id) > order.index(n2.id)

    @pytest.mark.slow
    def test_large_workflow_performance(self):
        workflow = Workflow()
        for i in range(1000):
            workflow.add_node(Node(name=f"node_{i}", node_type=NodeType.TASK))
        # ... benchmark topological sort
```

### Test Fixtures

Common fixtures in `tests/conftest.py`:

```python
import pytest
from automation_dataset_factory.factory.ir.models import Workflow, Node, Edge, NodeType, EdgeType


@pytest.fixture
def simple_workflow():
    workflow = Workflow()
    workflow.metadata.name = "test_workflow"
    workflow.metadata.backend = "cloudslang"
    start = Node(name="start", node_type=NodeType.START)
    task = Node(name="task", node_type=NodeType.TASK)
    end = Node(name="end", node_type=NodeType.END)
    workflow.add_node(start)
    workflow.add_node(task)
    workflow.add_node(end)
    workflow.add_edge(Edge(source_id=start.id, target_id=task.id))
    workflow.add_edge(Edge(source_id=task.id, target_id=end.id))
    workflow.start_node_id = start.id
    return workflow


@pytest.fixture
def synthesis_config():
    from automation_dataset_factory.factory.synthesis.engine import SynthesisConfig
    return SynthesisConfig(
        num_workflows=10,
        seed=42,
        validate=False,
        repair=False,
        deduplicate=False,
    )
```

### Test Organization

| Test File | Tests |
|-----------|-------|
| test_ir.py | IR model construction, serialization, graph operations |
| test_mutation.py | Mutation engine, mutation types, workflow modification |
| test_synthesis.py | Synthesis engine, strategy selection, generation pipeline |
| test_backends.py | Backend plugin interface, code generation, validation |
| test_validators.py | Schema validation, graph validation, platform validation |
| test_ontology.py | Ontology loading, domain queries, action resolution |
| test_integration.py | End-to-end pipeline, multi-stage generation |
| test_v13_pipeline.py | SFT conversion, curriculum assignment, quality scoring, balancing |
| test_v14_corpus.py | Repository ingestion, technology detection, streaming I/O |
| test_v15_knowledge.py | Knowledge extraction, entity linking, ontology building |
| test_v16_production.py | Manifest processing, sharding, splitting, packaging |
| test_v18_trainer.py | Training orchestrator, Unsloth wrapping, curriculum runner |
| test_v19_flywheel.py | Evaluation, error analysis, hard example mining, regeneration |
| test_v20_experiments.py | Experiment database, run management, comparison |
| test_v21_datasets.py | Dataset builders (SFT, DPO, ORPO, KTO, GRPO, RLVR, EVAL) |
| test_v21_e2e.py | End-to-end V21 pipeline from generation to export |

## Adding a New Dataset Builder (V21 Pattern)

Dataset builders in V21 follow a common pattern with shared infrastructure. To add a new builder:

### 1. Define the Record Schema

In `factory/datasets/schemas.py`:

```python
@dataclass
class CustomRecord:
    id: str = field(default_factory=lambda: str(uuid4()))
    task: str = ""
    # ... custom fields
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### 2. Create the Builder

In `factory/datasets/custom_builder.py`:

```python
from .base import DatasetBuilder, BuilderConfig
from .schemas import CustomRecord


class CustomDatasetBuilder(DatasetBuilder):
    def __init__(self, config: BuilderConfig):
        super().__init__(config)
        self.record_type = CustomRecord

    def convert_workflow(self, workflow) -> Optional[CustomRecord]:
        # Convert IR workflow to custom record
        pass
```

### 3. Register the CLI Command

In `factory/cli/main.py`:

```python
def _add_build_parser(name, help_text, record_type):
    # ... standard arguments
    return bp

_add_build_parser("build-custom", "Build custom dataset", "CUSTOM")
```

## Adding a New Training Backend

To support a new model architecture or training library:

### 1. Create the Trainer Wrapper

In `factory/trainer/`:

```python
from .base import BaseTrainer


class CustomTrainer(BaseTrainer):
    def train(self, model, dataset, config):
        # Custom training loop
        pass

    def save_checkpoint(self, path):
        pass

    def load_checkpoint(self, path):
        pass
```

### 2. Register in the Orchestrator

In `factory/trainer/orchestrator.py`:

```python
TRAINER_REGISTRY = {
    "unsloth": UnslothTrainer,
    "custom": CustomTrainer,
    # Add new trainer here
}
```

## Adding a New Evaluation Metric

### 1. Create the Metric

In `factory/evaluation/registry.py`:

```python
@dataclass
class CustomMetric:
    name: str = "custom_metric"

    def compute(self, generated: str, expected: str) -> float:
        # Compute metric score
        pass
```

### 2. Register the Metric

```python
from .registry import MetricRegistry
MetricRegistry.register("custom_metric", CustomMetric)
```

## Adding a New Extraction Type

### 1. Create the Extractor

In `factory/knowledge/`:

```python
from ..ir.models import SFTRecord


class CustomExtractor:
    def extract_from_repository(self, files, repo_path):
        # Extract custom knowledge
        pass

    def generate_sft_records(self, extracted_data, technology):
        for item in extracted_data:
            yield SFTRecord(
                task=f"Custom: {item.name}",
                instruction="...",
                output="...",
                metadata={"knowledge_type": "custom"}
            )
```

### 2. Register in KnowledgeExtractionEngine

In `factory/knowledge/__init__.py`:

```python
class KnowledgeExtractionEngine:
    def __init__(self):
        self.custom_extractor = CustomExtractor()
        # Add to extract_all method
```

## Adding a New Plugin

See the [BackendPlugins](BackendPlugins.md) documentation for detailed instructions.

## Extending the IR with New Node Types

### 1. Add the Enum Value

In `factory/ir/models.py`:

```python
class NodeType(Enum):
    TASK = auto()
    CONDITION = auto()
    # ...
    CUSTOM_NODE = auto()  # Add new type
```

### 2. Add Fields to Node

If the new node type requires additional fields:

```python
@dataclass
class Node:
    # ... existing fields
    custom_field: str = ""  # New field for CUSTOM_NODE
```

### 3. Update the Schema

In `factory/ir/schema.py`:

```python
"node_type": {"type": "string", "enum": ["TASK", "CONDITION", ..., "CUSTOM_NODE"]}
```

### 4. Update All Backend Plugins

Each backend plugin must handle the new node type in its `generate()` method.

## API Documentation Conventions

Public API functions and classes use Google-style docstrings:

```python
def public_function(param1: str, param2: int = 0) -> bool:
    """Brief summary.

    Extended description with details about behavior, edge cases, and usage.

    Args:
        param1: Description of the first parameter. Include type
            expectations and constraints.
        param2: Description of the second parameter with default value.

    Returns:
        Description of the return value.

    Raises:
        ValueError: Description of when this exception is raised.
        TypeError: Description of when this exception is raised.

    Examples:
        >>> public_function("test", 42)
        True
    """
```

## Pull Request Workflow

1. **Create a branch**: `git checkout -b feature/my-feature`.
2. **Make changes**: Follow coding standards and include tests.
3. **Run tests**: `pytest tests/` must pass.
4. **Format code**: `ruff check . && ruff format .`.
5. **Type check**: `mypy automation_dataset_factory/`.
6. **Commit**: Use conventional commit messages:
   - `feat: add support for new backend`
   - `fix: correct edge case in workflow validation`
   - `docs: update CLI reference`
   - `refactor: simplify streaming writer`
   - `test: add V21 builder tests`
   - `perf: optimize graph traversal`
7. **Push**: `git push -u origin feature/my-feature`.
8. **Create PR**: Target the `main` branch.
9. **Address review feedback**: Make requested changes and push updates.
10. **Merge**: Squash merge with a clean commit message.

## Release Process

1. **Version bump**: Update version in `pyproject.toml`.
2. **Changelog**: Update `CHANGELOG.md` with new version and changes.
3. **Tag**: `git tag v21.1.0 && git push --tags`.
4. **Build**: `python -m build`.
5. **Test**: `pytest tests/` and manual integration testing.
6. **Publish**: `twine upload dist/*`.
7. **Release notes**: Draft GitHub release with changelog.
