# Reports

Report generation module that produces structured reports from pipeline runs, evaluation results, and leaderboard data. Supports multiple output formats (Markdown, HTML, JSON) for sharing results with stakeholders.

## Major Classes

- **ReportGenerator**: Main class that compiles data from pipeline statistics, evaluation results, leaderboard rankings, and experiment tracking into formatted reports
- **ReportConfig**: Configuration for report sections, format selection, template customization, and output path
- **ReportSection**: Enum defining report sections (EXECUTIVE_SUMMARY, PIPELINE_STATS, DATASET_COMPOSITION, QUALITY_DISTRIBUTION, EVALUATION_RESULTS, LEADERBOARD, ERROR_ANALYSIS, RECOMMENDATIONS)
- **ReportFormat**: Enum (MARKDOWN, HTML, JSON)

## Extension Points

- New report sections can be added by extending ReportSection and implementing the rendering method
- Custom report templates can be provided via ReportConfig.template_path
- Additional output formats can be supported by extending ReportFormat

## Design Notes

- Reports are compiled from structured data sources (PipelineStats, EvaluationResult, ModelRankings, ExperimentRun)
- Markdown format produces readable human reports, JSON enables programmatic consumption
- Report sections can be independently enabled/disabled for focused reporting
- Used by the flywheel pipeline for cycle summary reports
