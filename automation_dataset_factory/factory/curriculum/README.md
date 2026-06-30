# Curriculum

Curriculum learning assigner that orders training records by complexity for progressive model learning. Implements pacing strategies that present easier examples first and gradually introduce harder ones, following principles from curriculum learning research.

## Major Classes

- **CurriculumAssigner**: Core class that scores records by complexity (task type, node count, domain, backend, instruction length, step count), ranks them, and applies configurable pacing strategies
- **CurriculumConfig**: Configuration for difficulty weights, pacing strategy (linear, exponential, logarithmic, step), and optional domain ordering
- **PacingStrategy**: Enum (LINEAR, EXPONENTIAL, LOGARITHMIC, STEP) controlling the progression rate through ranked records

## Extension Points

- New pacing strategies can be added by extending CurriculumAssigner._get_pacing_fn
- Complexity scoring weights are user-configurable for custom difficulty definitions

## Design Notes

- Records are sorted by composite difficulty score and then assigned to batches according to the pacing function
- Pacing determines what fraction of top-K records to include in each batch
- Domain-based ordering can optionally group records by domain before complexity sorting
