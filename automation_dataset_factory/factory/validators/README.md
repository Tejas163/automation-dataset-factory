# Validators

Multi-stage workflow validation pipeline that checks generated workflows for correctness at four levels: schema compliance, graph structural validity, IR constraint enforcement, and backend-specific validation.

## Major Classes

- **SchemaValidator**: Validates workflow structure against the IR schema — required fields, type correctness, and value constraints
- **GraphValidator**: Validates graph properties — acyclicity, connectivity, node reachability, and structural integrity
- **IRValidator**: Validates IR-specific constraints — node type compatibility, edge type consistency, and metadata completeness
- **WorkflowValidator**: Composite validator that runs all validation stages in sequence and collects results
- **ValidationResult**: Dataclass holding pass/fail status, per-stage results, error messages, and warnings
- **ValidationStage**: Enum (SCHEMA, GRAPH, IR, BACKEND)
- **ValidationSeverity**: Enum (ERROR, WARNING, INFO)

## Extension Points

- New validation stages can be added by extending ValidationStage and implementing the validator
- Backend-specific validators can be registered with WorkflowValidator for technology-specific checks
- Custom validation rules can be added to existing stages

## Design Notes

- Validation is sequential: earlier stages must pass before later stages run
- Errors and warnings are collected with detailed messages for debugging
- Backend-specific validation is optional and depends on available BackendPlugin
- The composite WorkflowValidator is the primary entry point used by SynthesisEngine and ProductionPipeline
