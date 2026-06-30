# Evaluation

Model evaluation framework for benchmarking language model performance on workflow generation, understanding, and reasoning tasks. Supports multiple evaluation modes including held-out domain, task-specific, and cross-backend evaluation.

## Major Classes

- **ModelEvaluator**: Main evaluation orchestrator that loads models, runs inference on evaluation datasets, compares predictions to ground truth, and computes metrics
- **EvaluationConfig**: Configuration for model path, evaluation set, batch size, max tokens, temperature, and metric selection
- **MetricType**: Enum defining 14+ metric categories (exact_match, f1, rouge, bleu, bert_score, syntax_validity, graph_edit_dist, plan_accuracy, hallucination_rate, coverage, etc.)

## Extension Points

- New metric types can be added by extending MetricType and implementing the metric function
- Custom evaluation modes can be added to ModelEvaluator for specialized benchmarks

## Design Notes

- Evaluates at multiple levels: exact match, semantic similarity (Rouge/BLEU), graph structural similarity (GED), and task-specific (plan accuracy, coverage)
- Supports both reference-free (hallucination rate, syntax validity) and reference-based metrics
- Results are recorded for leaderboard ranking and experiment tracking
