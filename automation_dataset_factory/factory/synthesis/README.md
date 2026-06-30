# Synthesis

Workflow synthesis engine that orchestrates the generation of synthetic workflow data. Composes planning, templates, mutation, and validation into a configurable generation pipeline for producing diverse, high-quality workflow examples.

## Major Classes

- **SynthesisEngine**: Main orchestrator that runs the generation loop: plan → template → optional mutation → validate → collect
- **SynthesisConfig**: Configuration for number of workflows, domains per strategy, templates per plan, mutation rate, validation mode, and batch size

## Extension Points

- New generation strategies can be added by extending the strategy dispatch in SynthesisEngine.generate()
- SynthesisConfig supports fine-grained control over each sub-component (planning, templates, mutation, validation)

## Design Notes

- Delegates planning to WorkflowPlanner, templating to TemplateEngine, mutation to MutationEngine, and validation to WorkflowValidator
- Supports configurable generation strategies (default, quality-focused, diversity-focused, speed-focused)
- Returns a list of validated Workflow objects ready for instruction generation and export
- Each generated workflow includes full provenance via the Workflow metadata field
