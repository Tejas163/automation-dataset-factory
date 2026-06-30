# Regeneration

Targeted workflow regeneration engine that re-generates workflows for specific categories where the model performs poorly. Used by the flywheel pipeline to iteratively improve data quality based on error analysis and hard example mining results.

## Major Classes

- **RegenerationEngine**: Main class that accepts error analysis results and hard examples, selects regeneration parameters, generates improved workflows, and validates improvements
- **RegenerationConfig**: Configuration for regeneration strategy, maximum workflows per category, validation requirements, and iteration limits
- **RegenerationResult**: Dataclass holding regenerated workflows, improvement metrics, and before/after comparison

## Extension Points

- New regeneration strategies can be implemented by extending RegenerationEngine._generate_by_strategy
- Target category definitions can be customized for domain-specific regeneration

## Design Notes

- Supports targeted regeneration by error category, difficulty level, domain, and task family
- Validates that regenerated workflows address the identified failure modes
- Tracks improvement metrics for flywheel convergence detection
- Integrates with ErrorAnalysisEngine and HardExampleMiner for targeted improvement
