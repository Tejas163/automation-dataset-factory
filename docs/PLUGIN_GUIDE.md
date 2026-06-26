# Plugin Guide

## Adding a New Backend

Create `automation_dataset_factory/factory/plugins/backends/<name>/` with:

```
backends/<name>/
    __init__.py      # Export your BackendPlugin class
    backend.py       # Implement BackendPlugin abstract class
    validator.py     # Platform-specific validation
    templates/       # Workflow templates (YAML)
    ontology.yaml    # Domain-specific actions
```

### Backend Implementation

```python
from ....ir.models import Workflow
from ....validators.base import ValidationResult
from ..manager import BackendPlugin

class MyBackend(BackendPlugin):
    @property
    def name(self) -> str:
        return "my_backend"

    def generate(self, workflow: Workflow) -> str:
        # Convert IR workflow to platform code
        return "generated_code"

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        # Platform-specific validation rules
        return []
```

### Registration

```python
from automation_dataset_factory.factory.plugins.manager import PluginManager
pm = PluginManager()
pm.load_backend("my_backend")
```

### Template Format

```yaml
name: template_name
category: provisioning
description: "Description"
node_sequence:
  - {name: step1, type: TASK, params: {key: "type"}, retry: true}
difficulty: INTERMEDIATE
```
