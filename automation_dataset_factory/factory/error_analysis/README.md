# Error Analysis

Error analysis engine for diagnosing model failures on workflow-related tasks. Performs structured error categorization, failure mode identification, and produces actionable reports for targeted model improvement.

## Major Classes

- **ErrorAnalysisEngine**: Main class that analyzes model predictions against ground truth workflows across multiple dimensions (structural, semantic, syntactic, task completion)
- **ErrorAnalysisConfig**: Configuration for analysis dimensions, categorization thresholds, and report output
- **ErrorCategory**: Enum defining error categories (NODE_MISSING, EDGE_WRONG, TYPE_ERROR, etc.)
- **AnalysisResult**: Dataclass holding per-sample errors, aggregated statistics, confusion matrices, and severity scores

## Extension Points

- New error categories can be added by extending ErrorCategory
- Custom analysis dimensions can be implemented by subclassing ErrorAnalysisEngine

## Design Notes

- Supports per-category and aggregate-level analysis with confusion matrices
- Errors are categorized and assigned severity scores for prioritization
- Produces structured reports that feed into the regeneration pipeline for targeted improvement
