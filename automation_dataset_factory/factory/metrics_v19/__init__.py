"""Metrics collection and export module for training, evaluation, dataset, and benchmark metrics.

Provides data classes for structured metrics collection across multiple
dimensions (training, evaluation, dataset, benchmark) and an exporter
for serializing metrics to JSON, CSV, Markdown, and HTML formats.
"""

from .collector import (
    TrainingMetrics, EvaluationMetrics, DatasetMetrics, BenchmarkMetrics,
    MetricsConfig, MetricsCollection, MetricsExporter,
)
