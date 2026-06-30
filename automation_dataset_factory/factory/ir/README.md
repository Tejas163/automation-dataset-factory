# IR (Intermediate Representation)

Canonical data model for the entire dataset factory. Defines the core Workflow, Node, Edge, and SFTRecord types used by all modules. Every pipeline stage (synthesis, planning, mutation, validation, export) operates on IR objects before backend-specific translation.

## Major Classes

- **Workflow**: Root container with id, name, description, nodes list, edges list, metadata dict, tags, domain, difficulty, backend, created_at
- **Node**: A single step in a workflow — id, type (30+ NodeType values), label, properties dict, config dict
- **Edge**: Directed connection between nodes — source_id, target_id, label, edge_type, condition, properties
- **NodeType**: Enum with 30+ types (TRIGGER, ACTION, CONDITION, LOOP, SUBWORKFLOW, INPUT, OUTPUT, ERROR_HANDLER, HUMAN_TASK, WAIT, TRANSFORM, FILTER, AGGREGATE, MERGE, SPLIT, SWITCH, FORK, JOIN, SCHEDULE, TIMEOUT, RETRY, LOCK, NOTIFY, LOG, ASSERT, ENCRYPT, DECRYPT, API_CALL, FILE_OP, DB_OP, CUSTOM)
- **DatasetType**: Enum (SFT, DPO, ORPO, KTO, GRPO, RLVR, EVALUATION)
- **Difficulty**: Enum (BEGINNER, INTERMEDIATE, ADVANCED, EXPERT)
- **SFTRecord**: Dataclass for training records — instruction, response, system_prompt, workflow_id, metadata, domain, difficulty, backend, task_family
- **WorkflowMetadata**: Metadata container for workflow statistics (node_count, edge_count, max_depth, avg_fan_out, etc.)

## Design Notes

- All workflow types, dataset types, and difficulty levels are defined as Python enums for type safety
- SFTRecord is the final output format consumed by dataset builders and training pipelines
- The IR is backend-agnostic — backend-specific translation happens in exporter and plugin layers
- Metadata is a free-form dict allowing extension without schema changes
