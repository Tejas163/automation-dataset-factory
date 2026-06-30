# Quality

Workflow quality scoring module that evaluates generated workflows across multiple quality dimensions. Assigns composite quality scores used for filtering low-quality records and prioritizing high-quality data for training.

## Major Classes

- **QualityScorer**: Main class that computes quality scores across configurable dimensions (syntax, complexity, completeness, diversity, realism)
- **QualityConfig**: Configuration for dimension weights, scoring thresholds, and minimum acceptable scores
- **QualityScore**: Dataclass holding per-dimension scores and composite weighted score
- **ScoreDimension**: Enum defining scoring dimensions (SYNTAX, COMPLEXITY, COMPLETENESS, DIVERSITY, REALISM)

## Extension Points

- New scoring dimensions can be added by extending ScoreDimension and implementing scoring logic in QualityScorer
- Custom scoring functions can be registered for existing dimensions

## Design Notes

- Composite score is a weighted sum of dimension scores with configurable weights
- Scoring is applied as a filter: records below quality_threshold are dropped
- Syntax score checks structural validity, complexity score rewards appropriate complexity, completeness checks required fields
- Quality scoring runs before curriculum assignment and balancing in the pipeline
