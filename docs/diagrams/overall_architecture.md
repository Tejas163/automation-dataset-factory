# Overall System Architecture

Complete compiler-pipeline architecture of the Automation Dataset Factory V12.

```mermaid
flowchart TD
    subgraph Input["Input Layer"]
        direction LR
        Config["Config / CLI Args"]
        Ontology["YAML Ontology<br/>(ontology.yaml)"]
        Templates["Template Library<br/>(workflow_templates.yaml)"]
        DomainRules["Domain Rules<br/>(action_to_primitive_mapping.yaml)"]
        Primitives["Workflow Primitives<br/>(workflow_primitives.yaml)"]
    end

    subgraph Processing["Processing Layer"]
        direction TB
        Planning["Planning Engine<br/>(planning/)"]
        IR["IR Construction<br/>(ir/)"]
        Semantic["Semantic Graph<br/>(semantic/)"]
        BackendGen["Backend Generator<br/>(plugins/)"]
        Validator["Validator<br/>(validators/)"]
        Repair["Repair Engine<br/>(mutation/)"]
    end

    subgraph Output["Output Layer"]
        direction LR
        JSONL["JSONL Exporter"]
        Parquet["Parquet Exporter"]
        CSV["CSV Exporter"]
        SQLite["SQLite Exporter"]
        DuckDB["DuckDB Exporter"]
        Arrow["Arrow Exporter"]
    end

    subgraph Supporting["Supporting Layer"]
        direction LR
        Metrics["Metrics<br/>(metrics/)"]
        Vis["Visualization<br/>(visualization/)"]
        Replay["Replay<br/>(replay/)"]
        Checkpoint["Checkpoint<br/>(checkpoints/)"]
        Streaming["Streaming<br/>(streaming/)"]
    end

    Input --> Planning
    Planning --> IR
    IR --> Semantic
    Semantic --> BackendGen
    BackendGen --> Validator
    Validator --> Repair
    Repair --> Validator
    Validator --> Output
    Supporting -.-> Processing
    Supporting -.-> Output
```
