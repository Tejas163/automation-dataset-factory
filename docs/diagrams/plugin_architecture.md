# Plugin Architecture

Abstract backend plugin system with registry, manager, and seven concrete implementations.

```mermaid
classDiagram
    class BackendPlugin {
        <<abstract>>
        +name() str
        +generate(workflow: Workflow) str*
        +validate(workflow: Workflow) List~ValidationResult~*
        +templates_dir() Optional~str~
        +ontology_path() Optional~str~
    }

    class PluginRegistry {
        +backends: Dict~str, BackendPlugin~
        +register(plugin: BackendPlugin)
        +get(name: str) Optional~BackendPlugin~
        +list() List~str~
        +unload(name: str)
    }

    class PluginManager {
        +registry: PluginRegistry
        +load_plugin(plugin: BackendPlugin)
        +load_backend(name: str) Optional~BackendPlugin~
        +load_all_backends()
        +get_backend(name: str) Optional~BackendPlugin~
        +list_backends() List~str~
        +generate(backend: str, workflow: Workflow) str
        +validate(backend: str, workflow: Workflow) List~ValidationResult~
    }

    class CloudSlangBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class UiPathBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class LangGraphBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class CamundaBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class TemporalBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class CrewAIBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    class OpenAIAgentsBackend {
        +name() str
        +generate() str
        +validate() List~ValidationResult~
    }

    PluginManager --> PluginRegistry : manages
    PluginRegistry --> BackendPlugin : registers
    BackendPlugin <|-- CloudSlangBackend : implements
    BackendPlugin <|-- UiPathBackend : implements
    BackendPlugin <|-- LangGraphBackend : implements
    BackendPlugin <|-- CamundaBackend : implements
    BackendPlugin <|-- TemporalBackend : implements
    BackendPlugin <|-- CrewAIBackend : implements
    BackendPlugin <|-- OpenAIAgentsBackend : implements
```
