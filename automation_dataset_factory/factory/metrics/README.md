# Metrics

Workflow metrics collection and analysis module for tracking generation pipeline characteristics. Produces structural complexity metrics, diversity measures, and quality indicators for quality scoring and reporting.

## Major Classes

- **MetricsCollector**: Main class that computes metrics from generated workflows including node count distribution, edge count distribution, depth distribution, type diversity, domain diversity, backend diversity, and task family distribution
- **WorkflowMetrics**: Dataclass holding all computed metrics for a workflow (node_count, edge_count, max_depth, avg_fan_out, type_diversity, complexity_score)
- **MetricsConfig**: Configuration for metric collection dimensions

## Extension Points

- New metrics can be added by extending MetricsCollector with additional computation methods
- WorkflowMetrics fields can be extended for custom metric tracking

## Design Notes

- Supports both per-workflow and aggregate (corpus-level) metrics
- Metrics are consumed by the quality scorer, curriculum assigner, and report generator
- Complexity scores are computed from topology (depth, branching) and type diversity
