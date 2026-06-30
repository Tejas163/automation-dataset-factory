# V12 Workflow Generation Pipeline

SynthesisEngine orchestrates four generation strategies with validation, repair, and deduplication.

```mermaid
flowchart LR
    subgraph Config["Synthesis Configuration"]
        SC[SynthesisConfig]
        Ontology[OntologyLoader]
    end

    subgraph Strategies["Generation Strategies"]
        direction TB
        Balanced["Balanced<br/>template + mutation + planning<br/>1/3 each"]
        TemplateOnly["Template Only<br/>100% template instantiation"]
        MutationOnly["Mutation Only<br/>100% mutation from templates"]
        PlanningOnly["Planning Only<br/>100% ontology-driven planning"]
    end

    subgraph Components["Core Components"]
        direction TB
        Planner[WorkflowPlanner]
        TEngine[TemplateEngine]
        MEngine[MutationEngine]
        ValidatorWF[WorkflowValidator]
    end

    subgraph Pipeline["Generation Loop"]
        direction LR
        A["1. build_strategy_sequence()"]
        B["2. _generate_single()"]
        C["3. validator.validate()"]
        D{"valid?"}
        E["4. _attempt_repair()"]
        F{"repaired?"}
        G{"deduplicate?\n_seen_signatures"}
        H["5. yield Workflow"]
        X["❌ discard"]
    end

    subgraph Stats["Statistics"]
        ST[Stats dict<br/>by_domain / by_difficulty / by_dataset_type<br/>validation_stats / generation_time]
    end

    Config --> Strategies
    Ontology --> Planner
    Strategies --> A
    A --> B
    B --> C
    C --> D
    D -- Yes --> G
    D -- No --> E
    E --> F
    F -- Yes --> C
    F -- No --> X
    G -- New --> H
    G -- Duplicate --> X
    H --> ST
    Planner --> B
    TEngine --> B
    MEngine --> B
    Components --> C
    Components --> E
```
