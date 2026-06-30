# Contributing to Automation Dataset Factory

Thank you for your interest in contributing to Automation Dataset Factory! This document provides guidelines and workflows for contributors.

## Getting Started

1. **Fork** the repository on GitHub.
2. **Clone** your fork:
   ```bash
   git clone https://github.com/your-username/automation-dataset-factory.git
   cd automation-dataset-factory
   ```
3. **Set up your development environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   source .venv/bin/activate # macOS/Linux
   pip install -e ".[test,all]"
   ```
4. **Run the tests** to verify everything works:
   ```bash
   pytest tests/
   ```

## Development Workflow

### Branch Naming

Use descriptive names with a prefix:
- `feat/` for new features (e.g. `feat/crewai-parser`)
- `fix/` for bug fixes (e.g. `fix/ir-serialization-null`)
- `docs/` for documentation changes (e.g. `docs/api-reference`)
- `refactor/` for code refactoring (e.g. `refactor/planner-interface`)

### Commit Messages

Write clear, conventional commits:
```
type(scope): brief description

Optional longer description of what and why.
```
Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `perf`.

### Pull Requests

- Open PRs early and mark them as draft until ready for review.
- Reference related issues: `Closes #123`.
- Keep PRs focused on a single concern. Split large changes into multiple PRs.

## Code Standards

- **Python 3.11+** is required. Use modern typing syntax (`list[str]`, `dict[str, int]`).
- **Type hints** are mandatory for all function signatures and public methods.
- **Docstrings** follow Google-style:
  ```python
  def generate_workflow(domain: str, backend: str) -> Workflow:
      """Generate a synthetic workflow for the given domain and backend.

      Args:
          domain: Target automation domain (e.g. "aws", "kubernetes").
          backend: Target backend (e.g. "cloudslang", "uipath").

      Returns:
          A fully populated Workflow instance.

      Raises:
          ValueError: If domain or backend is unsupported.
      """
  ```
- **Testing** is required for all new code (see Testing section below).
- **No commented-out code** in pull requests. Remove dead code, don't comment it.
- Format code with `ruff`:
  ```bash
  pip install ruff
  ruff check .
  ruff format .
  ```

## Adding a New Backend

1. **Define the backend identifier** in the appropriate constants or config file.

2. **Create the generator** under `automation_dataset_factory/factory/synthesis/backends/`:
   ```python
   """Backend generator for MyBackend."""

   from automation_dataset_factory.factory.ir import IRWorkflow
   from automation_dataset_factory.factory.synthesis.backends.base import BackendGenerator

   class MyBackendGenerator(BackendGenerator):
       """Generate MyBackend workflow definitions from IR."""

       backend = "mybackend"

       def generate(self, ir: IRWorkflow) -> str:
           """Translate IR workflow to MyBackend format."""
           # Your translation logic here
           ...
   ```

3. **Register the generator** in the backend dispatcher so it is discoverable.

4. **Add validation rules** in `validators/` if the backend has specific constraints.

5. **Write tests** covering at least the IR-to-backend translation and edge cases.

6. **Add documentation** in `docs/` listing the new backend's supported features.

## Adding a New Dataset Builder

1. **Create the builder** under `automation_dataset_factory/factory/datasets/`:
   ```python
   """Dataset builder for MyDataset type."""

   from automation_dataset_factory.factory.datasets.base import DatasetBuilder
   from automation_dataset_factory.factory.corpus import WorkflowCorpus

   class MyDatasetBuilder(DatasetBuilder):
       """Build the MyDataset dataset type."""

       name = "mydataset"
       requires = ["workflow", "trace"]  # Required data sources

       def build(self, corpus: WorkflowCorpus) -> list[dict]:
           """Transform corpus into dataset examples."""
           examples = []
           for workflow in corpus.workflows:
               # Build your examples here
               ...
           return examples
   ```

2. **Register the builder** in the dataset registry.

3. **Add tests** in `tests/test_v*_datasets.py` following the existing patterns.

## Adding a New Domain

1. **Update the ontology** in `ontology.yaml`:
   ```yaml
   my_new_domain:
     description: "Automation tasks for MyNewDomain"
     actions:
       - name: my_action
         description: "Perform a specific operation"
         parameters:
           - name: param1
             type: string
   ```

2. **Add domain-specific templates** in `workflow_templates.yaml` if applicable.

3. **Add validation rules** in `workflow_validation_rules.yaml` if the domain has specific constraints.

4. **Validate the ontology**:
   ```bash
   python validate_ontology.py
   ```

5. **Test generation** for the new domain:
   ```bash
   adf generate -n 10 --domain my_new_domain -o test_output.jsonl
   ```

## Testing

### Running Tests

```bash
# Run the full test suite
pytest tests/

# Run with coverage
pytest tests/ --cov=automation_dataset_factory

# Run a specific test file
pytest tests/test_ir.py

# Run tests by keyword
pytest -k "cloudslang"
```

### Writing Tests

- Place tests in the `tests/` directory mirroring the source structure where possible.
- Name test files `test_<module>.py` and test functions `test_<feature>`.
- Use pytest fixtures for shared setup:
  ```python
  @pytest.fixture
  def sample_ir_workflow():
      return IRWorkflow(...)
  ```
- Prefer parameterized tests for multiple input variants:
  ```python
  @pytest.mark.parametrize("domain,expected", [("aws", True), ("unknown", False)])
  def test_domain_support(domain, expected):
      assert is_domain_supported(domain) == expected
  ```
- Mock external dependencies. Tests should not require network access or external services.

### Test Organization

- `tests/test_ir.py` — Intermediate Representation tests
- `tests/test_backends.py` — Backend generator tests
- `tests/test_ontology.py` — Ontology parsing and validation
- `tests/test_synthesis.py` — Workflow synthesis pipeline
- `tests/test_mutation.py` — Mutation strategy tests
- `tests/test_validators.py` — Workflow validation tests
- `tests/test_integration.py` — End-to-end pipeline tests
- `tests/test_v*_*.py` — Version-specific feature tests

## Documentation

- **Docstrings**: All public modules, classes, and functions must have Google-style docstrings.
- **docs/ files**: When adding or changing a feature, update the relevant documentation in `docs/`.
- **Examples**: Update `examples/` or the README if you add user-facing functionality.
- For CLI changes, update the command table in the README.

## Pull Request Process

1. Ensure all tests pass locally: `pytest tests/`.
2. Run the linter: `ruff check . && ruff format . --check`.
3. Update documentation and tests as described above.
4. Submit your PR with a clear description of the change and its motivation.
5. A maintainer will review your PR. Address any feedback with additional commits.
6. Once approved, a maintainer will merge your PR.

### CI Checks

Every PR runs the following checks automatically:
- **Tests**: Full pytest suite on Python 3.11 and 3.12.
- **Lint**: `ruff check` and `ruff format --check`.
- **Type check**: `mypy` on the source tree.

## Release Process

Releases follow semantic versioning (MAJOR.MINOR.PATCH):
1. The version is bumped in `pyproject.toml`.
2. A CHANGELOG entry is drafted summarizing changes.
3. A GitHub release is created with release notes.
4. The package is published to PyPI.

Maintainers handle the release process. Contributors do not need to worry about this step.

Thank you for contributing to Automation Dataset Factory!
