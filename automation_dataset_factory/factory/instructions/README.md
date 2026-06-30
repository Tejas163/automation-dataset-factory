# Instructions

Instruction generation engine that constructs natural language instruction-response pairs from workflow IR data. Supports multiple task families including workflow generation, planning, repair, optimization, translation, and explanation.

## Major Classes

- **InstructionEngine**: Main class that generates instruction-response pairs from workflows by selecting task templates and formatting workflow data
- **InstructionConfig**: Configuration for task families to include, instruction styles (directive, question, incomplete), paraphrasing, and language settings
- **InstructionGenerator**: Abstract base class for task-specific instruction generators
- **TaskFamily**: Enum defining 40+ task families (WORKFLOW_GENERATION, WORKFLOW_PLANNING, WORKFLOW_REPAIR, WORKFLOW_OPTIMIZATION, WORKFLOW_TRANSLATION, WORKFLOW_EXPLANATION, ERROR_DETECTION, etc.)
- **SFT_TASK_TEMPLATES**: Dictionary mapping task families to template tuples (InstructionGenerator subclass, weight, description)

## Extension Points

- New task families can be added by extending TaskFamily and registering in SFT_TASK_TEMPLATES
- Custom instruction generators can be implemented by subclassing InstructionGenerator
- Paraphrasing backends are pluggable via InstructioConfig.paraphrase_backend

## Design Notes

- Uses Jinja2 templates for instruction formatting with configurable templates
- Supports instruction styles: directive ("Generate a workflow..."), question ("How would you..."), incomplete ("Complete the workflow...")
- Task families can be weighted for balanced sampling during dataset construction
- Paraphrasing is optional and supports LLM-based backends
