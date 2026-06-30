"""Public API for the evaluation package.

Provides the model evaluator, evaluation configurations, backend types,
metric types, and evaluation result containers for multi-backend automation
workflow evaluation.
"""

from .evaluator import (
    ModelEvaluator, EvaluationResult, EvaluationConfig,
    BackendType, MetricType,
    EvaluationSample, MetricResult, BackendResult,
    EVALUATION_BACKENDS, EVALUATION_METRICS,
)
