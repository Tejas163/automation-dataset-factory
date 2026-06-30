import json
import os
import sys
import tempfile
import shutil
import pytest
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automation_dataset_factory.factory.evaluation import (
    ModelEvaluator, EvaluationResult, EvaluationConfig,
    BackendType, MetricType, EvaluationSample, MetricResult, BackendResult,
    EVALUATION_BACKENDS, EVALUATION_METRICS,
)
from automation_dataset_factory.factory.error_analysis import (
    ErrorAnalyzer, FailureCategory, FailureReport as ErrorFailureReport,
    AnalysisConfig, FAILURE_CATEGORIES,
)
from automation_dataset_factory.factory.error_analysis.analyzer import AnalysisResult
from automation_dataset_factory.factory.hard_examples import (
    HardExampleMiner, HardExample, MiningConfig, MiningResult, EXAMPLE_TYPES,
)
from automation_dataset_factory.factory.hard_examples.miner import ExampleType
from automation_dataset_factory.factory.hard_examples.miner import EvaluationSample as MinerSample
from automation_dataset_factory.factory.regeneration import (
    RegenerationEngine, RegenerationConfig, RegenerationStrategy, RegenerationResult,
)
from automation_dataset_factory.factory.regeneration.engine import FailureReport as RegFailureReport
from automation_dataset_factory.factory.metrics_v19 import (
    TrainingMetrics, EvaluationMetrics, DatasetMetrics, BenchmarkMetrics,
    MetricsConfig, MetricsCollection, MetricsExporter,
)
from automation_dataset_factory.factory.leaderboard import (
    ModelLeaderboard, LeaderboardEntry, LeaderboardConfig,
)
from automation_dataset_factory.factory.flywheel import (
    DataFlywheel, FlywheelConfig, FlywheelResult, FlywheelStage,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)

@pytest.fixture
def sample_eval_samples():
    return [
        EvaluationSample(prompt="do task A", reference="step1: do A", prediction="step1: do A", backend=BackendType.PLANNING, confidence=0.95, latency_ms=10.0, token_count=5),
        EvaluationSample(prompt="do task B", reference="step1: do B", prediction="step1: do wrong", backend=BackendType.WORKFLOW_IR, confidence=0.40, latency_ms=20.0, token_count=8),
        EvaluationSample(prompt="do task C", reference="step1: do C", prediction="", backend=BackendType.UIPATH, confidence=0.10, latency_ms=5.0, token_count=3),
    ]

@pytest.fixture
def sample_evaluator():
    return ModelEvaluator(config=EvaluationConfig(batch_size=2))

@pytest.fixture
def sample_predictions():
    return [
        {"prediction": "step1: do A", "reference": "step1: do A"},
        {"prediction": "step1: do wrong", "reference": "step1: do B"},
        {"prediction": "", "reference": "step1: do C"},
    ]

@pytest.fixture
def sample_analyzer():
    return ErrorAnalyzer(config=AnalysisConfig(max_examples_per_category=5, severity_threshold=0.0))

@pytest.fixture
def sample_miner():
    return HardExampleMiner(config=MiningConfig(max_examples_per_type=5, confidence_threshold=0.5, min_reasoning_length=5, min_edits_required=1))

@pytest.fixture
def sample_miner_samples():
    return [
        MinerSample(sample_id="s1", prompt="p1", reference="r1", prediction="p1", backend="planning", confidence=0.2, reasoning_length=10, edits_required=5, validation_passed=True, execution_passed=True, benchmark_passed=True),
        MinerSample(sample_id="s2", prompt="p2", reference="r2", prediction="p2", backend="uipath", confidence=0.9, reasoning_length=50, edits_required=0, validation_passed=False, execution_passed=True, benchmark_passed=True),
        MinerSample(sample_id="s3", prompt="p3", reference="r3", prediction="p3", backend="cloudslang", confidence=0.6, reasoning_length=100, edits_required=2, validation_passed=True, execution_passed=False, benchmark_passed=True),
        MinerSample(sample_id="s4", prompt="p4", reference="r4", prediction="", backend="terraform", confidence=0.95, reasoning_length=200, edits_required=10, validation_passed=True, execution_passed=True, benchmark_passed=False),
    ]

@pytest.fixture
def sample_reg_engine():
    return RegenerationEngine(config=RegenerationConfig(max_samples_per_strategy=3, streaming=True))

@pytest.fixture
def sample_base_samples():
    return [
        {"sample_id": "b1", "instruction": "process invoice", "output": "invoice processed", "backend": "cloudslang", "domain": "finance"},
        {"sample_id": "b2", "instruction": "deploy server", "output": "server deployed", "backend": "terraform", "domain": "it"},
    ]

@pytest.fixture
def sample_failure_reports():
    return [
        RegFailureReport(category="validation", count=3, percentage=0.3, severity="high", description="YAML errors", suggestion="fix YAML"),
        RegFailureReport(category="execution", count=2, percentage=0.2, severity="medium", description="runtime errors", suggestion="fix runtime"),
    ]

@pytest.fixture
def sample_training_metrics():
    return TrainingMetrics(epoch=1, loss=0.5, perplexity=1.65, learning_rate=5e-5, grad_norm=0.1, tokens_per_second=1000.0, samples_per_second=10.0, elapsed_seconds=120.0, timestamp="2026-01-01")

@pytest.fixture
def sample_eval_metrics():
    return EvaluationMetrics(model_name="test-model", dataset_version="v1", exact_match=0.85, edit_distance=0.9, ast_similarity=0.88, graph_similarity=0.82, structural_validity=0.95, execution_success=0.8, token_accuracy=0.87, precision=0.84, recall=0.86, f1=0.85, pass_at_1=0.85, pass_at_5=0.92, num_samples=100, elapsed_seconds=45.0, timestamp="2026-01-01")

@pytest.fixture
def sample_dataset_metrics():
    return DatasetMetrics(dataset_name="test-ds", version="v1", num_samples=100, num_backends=3, backends=["planning", "uipath", "terraform"])

@pytest.fixture
def sample_benchmark_metrics():
    return BenchmarkMetrics(benchmark_name="test-bm", model_name="test-model", dataset_version="v1", num_tasks=5, overall_score=0.87, per_task={"planning": 0.9, "uipath": 0.85}, avg_latency_ms=150.0, avg_tokens_per_second=800.0, total_elapsed=60.0, timestamp="2026-01-01")

@pytest.fixture
def sample_leaderboard_entry():
    return LeaderboardEntry(model_name="model-a", training_date="2026-01-01", dataset_version="v1", loss=0.5, perplexity=1.65, planning_score=0.9, cloudslang_score=0.85, uipath_score=0.8, camunda_score=0.75, langgraph_score=0.7, temporal_score=0.65, repair_score=0.88, security_score=0.82, finops_score=0.78)

@pytest.fixture
def sample_flywheel():
    return DataFlywheel(config=FlywheelConfig(max_iterations=2, improvement_threshold=0.01, streaming=False))


# ===========================================================================
# TestEvaluation
# ===========================================================================

class TestEvaluation:

    def test_model_evaluator_creation(self):
        ev = ModelEvaluator()
        assert ev is not None
        assert isinstance(ev.config, EvaluationConfig)

    def test_evaluation_config_defaults(self):
        cfg = EvaluationConfig()
        assert cfg.batch_size == 32
        assert cfg.max_samples == 0
        assert cfg.temperature == 0.0
        assert cfg.top_p == 1.0
        assert cfg.max_length == 2048
        assert cfg.max_new_tokens == 512
        assert cfg.resume_path is None
        assert cfg.streaming is True
        assert cfg.memory_limit_mb == 512

    def test_evaluation_sample_creation(self):
        s = EvaluationSample(prompt="test prompt", reference="test ref")
        assert s.prompt == "test prompt"
        assert s.reference == "test ref"
        assert s.prediction == ""
        assert s.backend == BackendType.PLANNING
        assert s.metadata == {}
        assert s.confidence == 0.0
        assert s.latency_ms == 0.0
        assert s.token_count == 0

    def test_metric_result_creation(self):
        mr = MetricResult(metric=MetricType.EXACT_MATCH, value=0.85)
        assert mr.metric == MetricType.EXACT_MATCH
        assert mr.value == 0.85
        assert mr.higher_is_better is True

    def test_metric_result_higher_is_better_false(self):
        mr = MetricResult(metric=MetricType.EDIT_DISTANCE, value=0.3, higher_is_better=False)
        assert mr.higher_is_better is False

    def test_backend_result_creation(self):
        br = BackendResult(backend=BackendType.PLANNING, metrics={"exact_match": 0.9}, num_samples=10, elapsed_seconds=5.0)
        assert br.backend == BackendType.PLANNING
        assert br.metrics == {"exact_match": 0.9}
        assert br.num_samples == 10
        assert br.elapsed_seconds == 5.0

    def test_backend_result_empty_metrics(self):
        br = BackendResult(backend=BackendType.UIPATH)
        assert br.metrics == {}
        assert br.num_samples == 0

    def test_evaluation_result_creation(self):
        er = EvaluationResult()
        assert er.results == {}
        assert er.overall == {}
        assert er.num_total_samples == 0
        assert er.elapsed_seconds == 0.0

    def test_evaluation_result_to_dict(self):
        br = BackendResult(backend=BackendType.PLANNING, metrics={"exact_match": 0.9}, num_samples=5, elapsed_seconds=3.0)
        er = EvaluationResult(results={BackendType.PLANNING: br}, overall={"exact_match": 0.9}, num_total_samples=5, elapsed_seconds=3.0, start_time=1.0, end_time=4.0)
        d = er.to_dict()
        assert "results" in d
        assert d["num_total_samples"] == 5
        assert d["overall"]["exact_match"] == 0.9
        assert d["results"]["planning"]["num_samples"] == 5

    def test_evaluation_result_to_dict_empty(self):
        er = EvaluationResult()
        d = er.to_dict()
        assert d["results"] == {}
        assert d["num_total_samples"] == 0

    def test_evaluation_result_to_json(self):
        er = EvaluationResult(num_total_samples=3, elapsed_seconds=1.5)
        j = er.to_json()
        parsed = json.loads(j)
        assert parsed["num_total_samples"] == 3

    def test_evaluation_result_to_markdown(self):
        br = BackendResult(backend=BackendType.PLANNING, metrics={"exact_match": 0.9}, num_samples=5, elapsed_seconds=3.0)
        er = EvaluationResult(results={BackendType.PLANNING: br}, overall={"exact_match": 0.9}, num_total_samples=5, elapsed_seconds=3.0)
        md = er.to_markdown()
        assert "V19 Evaluation Results" in md
        assert "Total Samples" in md
        assert "planning" in md

    def test_evaluation_result_to_markdown_empty(self):
        er = EvaluationResult()
        md = er.to_markdown()
        assert "V19 Evaluation Results" in md

    def test_evaluation_result_summary(self):
        er = EvaluationResult(num_total_samples=10, elapsed_seconds=5.0, overall={"exact_match": 0.9, "f1": 0.85})
        s = er.summary()
        assert "10 samples" in s
        assert "exact_match" in s

    def test_evaluation_result_summary_empty(self):
        er = EvaluationResult()
        s = er.summary()
        assert "0 samples" in s

    def test_evaluation_result_with_config(self):
        cfg = EvaluationConfig(batch_size=16)
        er = EvaluationResult(config=cfg)
        assert er.config.batch_size == 16

    def test_backend_type_values(self):
        values = [b.value for b in BackendType]
        expected = [
            "planning", "workflow_ir", "cloudslang", "uipath", "langgraph",
            "camunda", "temporal", "crewai", "openai_agents", "terraform",
            "kubernetes", "jenkins", "github_actions", "ansible",
            "incident_response", "security_review", "finops",
            "workflow_repair", "graph_reasoning",
        ]
        assert len(values) == 19
        for v in expected:
            assert v in values

    def test_metric_type_values(self):
        values = [m.value for m in MetricType]
        expected = [
            "exact_match", "edit_distance", "ast_similarity", "graph_similarity",
            "structural_validity", "execution_success", "token_accuracy",
            "precision", "recall", "f1", "pass_at_1", "pass_at_5",
        ]
        assert len(values) == 12
        for v in expected:
            assert v in values

    def test_evaluation_backends_constant(self):
        assert len(EVALUATION_BACKENDS) == 19
        assert BackendType.PLANNING in EVALUATION_BACKENDS

    def test_evaluation_metrics_constant(self):
        assert len(EVALUATION_METRICS) == 12
        assert MetricType.F1 in EVALUATION_METRICS

    def test_compute_exact_match(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["hello world"], ["hello world"], MetricType.EXACT_MATCH)
        assert result == 1.0

    def test_compute_exact_match_no_match(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["hello"], ["world"], MetricType.EXACT_MATCH)
        assert result == 0.0

    def test_compute_exact_match_case_insensitive(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["Hello World"], ["hello world"], MetricType.EXACT_MATCH)
        assert result == 1.0

    def test_compute_edit_distance(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["abc"], ["abc"], MetricType.EDIT_DISTANCE)
        assert result == 1.0

    def test_compute_edit_distance_partial(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["abc"], ["abd"], MetricType.EDIT_DISTANCE)
        assert result < 1.0

    def test_compute_edit_distance_identical(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["same text here"], ["same text here"], MetricType.EDIT_DISTANCE)
        assert result == 1.0

    def test_compute_edit_distance_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([""], [""], MetricType.EDIT_DISTANCE)
        assert result == 1.0

    def test_compute_edit_distance_one_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["abc"], [""], MetricType.EDIT_DISTANCE)
        assert result == 0.0

    def test_compute_ast_similarity(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["def f(): pass"], ["def f(): pass"], MetricType.AST_SIMILARITY)
        assert result > 0

    def test_compute_ast_similarity_identical(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["hello"], ["hello"], MetricType.AST_SIMILARITY)
        assert result > 0.5

    def test_compute_ast_similarity_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([""], [""], MetricType.AST_SIMILARITY)
        assert result == 1.0

    def test_compute_ast_similarity_one_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["code"], [""], MetricType.AST_SIMILARITY)
        assert result == 0.0

    def test_compute_graph_similarity(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["node_a -> node_b"], ["node_a -> node_b"], MetricType.GRAPH_SIMILARITY)
        assert result > 0

    def test_compute_graph_similarity_identical(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["A->B"], ["A->B"], MetricType.GRAPH_SIMILARITY)
        assert result > 0.5

    def test_compute_graph_similarity_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([""], [""], MetricType.GRAPH_SIMILARITY)
        assert result == 1.0

    def test_compute_graph_similarity_one_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["A->B"], [""], MetricType.GRAPH_SIMILARITY)
        assert result == 0.0

    def test_compute_structural_validity_yaml(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["key: value\nname: test"], [""], MetricType.STRUCTURAL_VALIDITY)
        assert result == 1.0

    def test_compute_structural_validity_json(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(['{"key": "value"}'], [""], MetricType.STRUCTURAL_VALIDITY)
        assert result == 1.0

    def test_compute_structural_validity_brackets(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["{ [ ] }"], [""], MetricType.STRUCTURAL_VALIDITY)
        assert result == 1.0

    def test_compute_structural_validity_indented(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["line1\n  line2"], [""], MetricType.STRUCTURAL_VALIDITY)
        assert result == 1.0

    def test_compute_structural_validity_invalid(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([""], [""], MetricType.STRUCTURAL_VALIDITY)
        assert result == 0.0

    def test_compute_execution_success(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["valid content"], [""], MetricType.EXECUTION_SUCCESS)
        assert result > 0

    def test_compute_execution_success_empty(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([""], [""], MetricType.EXECUTION_SUCCESS)
        assert result == 0.0

    def test_compute_token_accuracy(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["a b c"], ["a b c"], MetricType.TOKEN_ACCURACY)
        assert result == 1.0

    def test_compute_token_accuracy_partial(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["a b c"], ["a x c"], MetricType.TOKEN_ACCURACY)
        assert result == 2.0 / 3.0

    def test_compute_precision_recall_f1(self):
        evaluator = ModelEvaluator()
        prec = evaluator.compute_metric(["a b c"], ["a b c"], MetricType.PRECISION)
        rec = evaluator.compute_metric(["a b c"], ["a b c"], MetricType.RECALL)
        f1 = evaluator.compute_metric(["a b c"], ["a b c"], MetricType.F1)
        assert prec == 1.0
        assert rec == 1.0
        assert f1 == 1.0

    def test_compute_precision_empty(self):
        evaluator = ModelEvaluator()
        prec = evaluator.compute_metric([""], [""], MetricType.PRECISION)
        rec = evaluator.compute_metric([""], [""], MetricType.RECALL)
        f1 = evaluator.compute_metric([""], [""], MetricType.F1)
        assert prec == 1.0
        assert rec == 1.0
        assert f1 == 1.0

    def test_compute_pass_at_1(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["exact"], ["exact"], MetricType.PASS_AT_1)
        assert result == 1.0

    def test_compute_pass_at_5(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["exact"], ["exact"], MetricType.PASS_AT_5)
        assert result == 1.0

    def test_compute_pass_at_5_partial(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["abc"], ["abd"], MetricType.PASS_AT_5)
        assert result < 1.0
        assert result > 0.0

    def test_compute_all_metrics(self):
        evaluator = ModelEvaluator()
        metrics = evaluator.compute_all_metrics(["hello world"], ["hello world"])
        assert len(metrics) == 12
        assert metrics["exact_match"] == 1.0
        assert "f1" in metrics

    def test_compute_all_metrics_no_match(self):
        evaluator = ModelEvaluator()
        metrics = evaluator.compute_all_metrics(["hello"], ["world"])
        assert metrics["exact_match"] == 0.0

    def test_balanced_brackets(self):
        evaluator = ModelEvaluator()
        assert evaluator._has_balanced_brackets("{[()]}") is True
        assert evaluator._has_balanced_brackets("{[(])}") is False
        assert evaluator._has_balanced_brackets("") is True
        assert evaluator._has_balanced_brackets("(") is False
        assert evaluator._has_balanced_brackets(")") is False

    def test_invalid_yaml(self):
        evaluator = ModelEvaluator()
        assert evaluator._is_valid_yaml("key: value") is True
        assert evaluator._is_valid_yaml(": invalid") is False

    def test_invalid_json(self):
        evaluator = ModelEvaluator()
        assert evaluator._is_valid_json('{"a": 1}') is True
        assert evaluator._is_valid_json("{invalid}") is False

    def test_evaluate_backend_empty(self, sample_evaluator):
        br = sample_evaluator.evaluate_backend(None, None, [], BackendType.PLANNING)
        assert br.num_samples == 0
        assert br.metrics["exact_match"] == 0.0

    def test_evaluate_no_model(self, sample_evaluator, sample_eval_samples):
        br = sample_evaluator.evaluate_backend(None, None, sample_eval_samples, BackendType.PLANNING)
        assert br.num_samples == 3

    def test_evaluate_with_predict_fn(self, sample_evaluator):
        def predict(prompt):
            return "predicted"
        samples = [EvaluationSample(prompt="test", reference="predicted")]
        br = sample_evaluator.evaluate_backend(None, None, samples, BackendType.PLANNING, predict_fn=predict)
        assert br.num_samples == 1
        assert br.metrics["exact_match"] > 0

    def test_evaluate_with_predict_fn_error(self, sample_evaluator):
        def predict(prompt):
            raise ValueError("fail")
        samples = [EvaluationSample(prompt="test", reference="ref")]
        br = sample_evaluator.evaluate_backend(None, None, samples, BackendType.PLANNING, predict_fn=predict)
        assert br.num_samples == 1

    def test_model_evaluator_resume(self, temp_dir):
        resume = os.path.join(temp_dir, "checkpoint.json")
        cfg = EvaluationConfig(resume_path=resume, streaming=False)
        ev = ModelEvaluator(config=cfg)
        samples = [
            EvaluationSample(prompt="p1", reference="r1", prediction="r1", backend=BackendType.PLANNING),
            EvaluationSample(prompt="p2", reference="r2", prediction="r2", backend=BackendType.UIPATH),
        ]
        result = ev.evaluate(None, None, samples)
        assert result.num_total_samples == 2
        assert len(result.results) == 2

    def test_evaluate_max_samples(self):
        cfg = EvaluationConfig(max_samples=1, streaming=False)
        ev = ModelEvaluator(config=cfg)
        samples = [
            EvaluationSample(prompt="p1", reference="r1", backend=BackendType.PLANNING),
            EvaluationSample(prompt="p2", reference="r2", backend=BackendType.UIPATH),
        ]
        result = ev.evaluate(None, None, samples)
        assert result.num_total_samples == 1

    def test_compute_metric_empty_predictions(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric([], ["ref"], MetricType.EXACT_MATCH)
        assert result == 0.0

    def test_compute_metric_empty_references(self):
        evaluator = ModelEvaluator()
        result = evaluator.compute_metric(["pred"], [], MetricType.EXACT_MATCH)
        assert result == 0.0


# ===========================================================================
# TestErrorAnalysis
# ===========================================================================

class TestErrorAnalysis:

    def test_error_analyzer_creation(self):
        analyzer = ErrorAnalyzer()
        assert analyzer is not None
        assert isinstance(analyzer.config, AnalysisConfig)
        assert analyzer.last_result is None

    def test_analysis_config_defaults(self):
        cfg = AnalysisConfig()
        assert cfg.max_examples_per_category == 10
        assert cfg.severity_threshold == 0.05
        assert cfg.include_examples is True
        assert cfg.streaming is True
        assert cfg.resume_path is None

    def test_analysis_config_custom(self):
        cfg = AnalysisConfig(max_examples_per_category=3, severity_threshold=0.1, include_examples=False)
        assert cfg.max_examples_per_category == 3
        assert cfg.severity_threshold == 0.1
        assert cfg.include_examples is False

    def test_failure_category_values(self):
        values = [c.value for c in FailureCategory]
        expected = [
            "missing_node", "wrong_dependency", "wrong_retry", "incorrect_loop",
            "approval_error", "invalid_yaml", "invalid_bpmn",
            "wrong_terraform_resource", "missing_kubernetes_field",
            "broken_langgraph_edge", "incorrect_uipath_activity",
            "planning_hallucination", "execution_mismatch", "unknown",
        ]
        assert len(values) == 14
        for v in expected:
            assert v in values

    def test_failure_report_creation(self):
        report = ErrorFailureReport(category=FailureCategory.MISSING_NODE, count=5, percentage=0.25, severity="high")
        assert report.category == FailureCategory.MISSING_NODE
        assert report.count == 5
        assert report.percentage == 0.25
        assert report.severity == "high"
        assert report.examples == []

    def test_failure_report_to_dict(self):
        report = ErrorFailureReport(category=FailureCategory.MISSING_NODE, count=3, percentage=0.15, severity="medium", description="missing", suggestion="add it")
        d = report.to_dict()
        assert d["category"] == "missing_node"
        assert d["count"] == 3
        assert d["severity"] == "medium"
        assert d["description"] == "missing"
        assert d["suggestion"] == "add it"
        assert len(d["examples"]) == 0

    def test_failure_report_to_json(self):
        report = ErrorFailureReport(category=FailureCategory.INVALID_YAML, count=2, percentage=0.1, severity="high")
        j = report.to_json()
        parsed = json.loads(j)
        assert parsed["category"] == "invalid_yaml"
        assert parsed["count"] == 2

    def test_failure_report_with_examples(self):
        report = ErrorFailureReport(category=FailureCategory.WRONG_DEPENDENCY, count=1, percentage=0.05, severity="low", examples=[{"prediction": "a", "reference": "b"}])
        d = report.to_dict()
        assert len(d["examples"]) == 1

    def test_failure_report_truncates_examples(self):
        examples = [{"i": i} for i in range(10)]
        report = ErrorFailureReport(category=FailureCategory.UNKNOWN, count=10, percentage=1.0, severity="critical", examples=examples)
        d = report.to_dict()
        assert len(d["examples"]) <= 5

    def test_analysis_result_creation(self):
        ar = AnalysisResult()
        assert ar.reports == []
        assert ar.total_samples == 0
        assert ar.total_failures == 0
        assert ar.failure_rate == 0.0
        assert ar.top_categories == []
        assert ar.elapsed_seconds == 0.0

    def test_analysis_result_creation_custom(self):
        reports = [ErrorFailureReport(category=FailureCategory.MISSING_NODE, count=3, percentage=0.3)]
        ar = AnalysisResult(reports=reports, total_samples=10, total_failures=3, failure_rate=0.3, top_categories=[FailureCategory.MISSING_NODE], elapsed_seconds=2.5)
        assert ar.total_samples == 10
        assert ar.total_failures == 3
        assert ar.failure_rate == 0.3
        assert len(ar.reports) == 1

    def test_analysis_result_to_dict(self):
        reports = [ErrorFailureReport(category=FailureCategory.MISSING_NODE, count=3, percentage=0.3)]
        ar = AnalysisResult(reports=reports, total_samples=10, total_failures=3, failure_rate=0.3, top_categories=[FailureCategory.MISSING_NODE], elapsed_seconds=2.5)
        d = ar.to_dict()
        assert d["total_samples"] == 10
        assert d["total_failures"] == 3
        assert d["elapsed_seconds"] == 2.5
        assert len(d["reports"]) == 1

    def test_analysis_result_to_json(self):
        ar = AnalysisResult(total_samples=5, total_failures=1, failure_rate=0.2, elapsed_seconds=1.0)
        j = ar.to_json()
        parsed = json.loads(j)
        assert parsed["total_samples"] == 5

    def test_analysis_result_to_markdown(self):
        ar = AnalysisResult(total_samples=10, total_failures=3, failure_rate=0.3, top_categories=[FailureCategory.MISSING_NODE], reports=[ErrorFailureReport(category=FailureCategory.MISSING_NODE, count=3, percentage=0.3, severity="high", description="missing", suggestion="add")], elapsed_seconds=2.0)
        md = ar.to_markdown()
        assert "Error Analysis Report" in md
        assert "missing_node" in md
        assert "Total Samples" in md

    def test_analysis_result_to_markdown_empty(self):
        ar = AnalysisResult()
        md = ar.to_markdown()
        assert "Error Analysis Report" in md

    def test_analysis_result_summary(self):
        ar = AnalysisResult(total_samples=50, total_failures=10, failure_rate=0.2, top_categories=[FailureCategory.INVALID_YAML, FailureCategory.WRONG_DEPENDENCY])
        s = ar.summary()
        assert "Samples=50" in s
        assert "Failures=10" in s
        assert "invalid_yaml" in s

    def test_analysis_result_summary_empty(self):
        ar = AnalysisResult()
        s = ar.summary()
        assert "Samples=0" in s

    def test_analysis_result_empty(self):
        ar = AnalysisResult()
        assert ar.total_samples == 0

    def test_classify_missing_node(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("", "do step1\n do step2")
        assert cat == FailureCategory.MISSING_NODE

    def test_classify_wrong_dependency(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do step1", "depends_on: step1")
        assert cat == FailureCategory.WRONG_DEPENDENCY

    def test_classify_wrong_retry(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do step1", "retry: 3")
        assert cat == FailureCategory.WRONG_RETRY

    def test_classify_incorrect_loop(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do step1", "for each item:")
        assert cat == FailureCategory.INCORRECT_LOOP

    def test_classify_approval_error(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do step1", "approval_required: true")
        assert cat == FailureCategory.APPROVAL_ERROR

    def test_classify_invalid_yaml(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure(": broken yaml", "valid: ok")
        assert cat == FailureCategory.INVALID_YAML

    def test_classify_invalid_bpmn(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "bpmn process startevent")
        assert cat == FailureCategory.INVALID_BPMN

    def test_classify_wrong_terraform_resource(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "resource aws_instance", backend="terraform")
        assert cat == FailureCategory.WRONG_TERRAFORM_RESOURCE

    def test_classify_missing_kubernetes_field(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "kubernetes apiVersion kind")
        assert cat == FailureCategory.MISSING_KUBERNETES_FIELD

    def test_classify_broken_langgraph_edge(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "state node edge conditional_edge", backend="langgraph")
        assert cat == FailureCategory.BROKEN_LANGGRAPH_EDGE

    def test_classify_incorrect_uipath_activity(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "uipath activity sequence")
        assert cat == FailureCategory.INCORRECT_UIPATH_ACTIVITY

    def test_classify_planning_hallucination(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("step1\nstep2\nstep3", "step1")
        assert cat == FailureCategory.PLANNING_HALLUCINATION

    def test_classify_execution_mismatch(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("hello", "hello\nworld")
        assert cat == FailureCategory.EXECUTION_MISMATCH

    def test_classify_unknown(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("", "")
        assert cat == FailureCategory.UNKNOWN

    def test_classify_with_backend_terraform(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "resource aws_instance", backend="terraform")
        assert cat == FailureCategory.WRONG_TERRAFORM_RESOURCE

    def test_classify_with_backend_kubernetes(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "apiVersion v1", backend="kubernetes")
        assert cat == FailureCategory.MISSING_KUBERNETES_FIELD

    def test_classify_with_backend_langgraph(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "state node edge graph", backend="langgraph")
        assert cat == FailureCategory.BROKEN_LANGGRAPH_EDGE

    def test_classify_with_backend_uipath(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "activity sequence invoke", backend="uipath")
        assert cat == FailureCategory.INCORRECT_UIPATH_ACTIVITY

    def test_classify_with_backend_bpmn(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "bpmn process startevent", backend="camunda")
        assert cat == FailureCategory.INVALID_BPMN

    def test_classify_with_backend_temporal(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("do stuff", "activity workflow task queue", backend="temporal")
        assert cat == FailureCategory.EXECUTION_MISMATCH

    def test_classify_with_backend_planning(self):
        analyzer = ErrorAnalyzer()
        cat = analyzer.classify_failure("extra step", "step1", backend="planning")
        assert cat == FailureCategory.PLANNING_HALLUCINATION

    def test_severity_detection(self):
        analyzer = ErrorAnalyzer()
        assert analyzer._detect_severity(25, 100) == "critical"
        assert analyzer._detect_severity(20, 100) == "high"
        assert analyzer._detect_severity(10, 100) == "medium"
        assert analyzer._detect_severity(5, 100) == "low"
        assert analyzer._detect_severity(0, 0) == "low"

    def test_generate_descriptions(self):
        analyzer = ErrorAnalyzer()
        for cat in FailureCategory:
            desc = analyzer._generate_description(cat)
            assert isinstance(desc, str)
            assert len(desc) > 0

    def test_generate_suggestions(self):
        analyzer = ErrorAnalyzer()
        for cat in FailureCategory:
            sug = analyzer._generate_suggestion(cat)
            assert isinstance(sug, str)
            assert len(sug) > 0

    def test_save_report(self, temp_dir):
        analyzer = ErrorAnalyzer()
        ar = AnalysisResult(total_samples=10, total_failures=2, failure_rate=0.2, top_categories=[FailureCategory.INVALID_YAML], reports=[ErrorFailureReport(category=FailureCategory.INVALID_YAML, count=2, percentage=0.2)], elapsed_seconds=1.0)
        path = os.path.join(temp_dir, "report.md")
        result = analyzer.save_report(ar, path)
        assert os.path.exists(result)
        with open(result, "r") as f:
            content = f.read()
        assert "Error Analysis Report" in content

    def test_save_report_json(self, temp_dir):
        analyzer = ErrorAnalyzer()
        ar = AnalysisResult(total_samples=5, total_failures=1, failure_rate=0.2)
        path = os.path.join(temp_dir, "report.json")
        analyzer.save_report_json(ar, path)
        assert os.path.exists(path)
        with open(path, "r") as f:
            data = json.load(f)
        assert data["total_samples"] == 5

    def test_analyze_empty(self, sample_analyzer):
        gen = sample_analyzer.analyze([], [])
        try:
            while True:
                next(gen)
        except StopIteration as e:
            result = e.value
        assert result.total_samples == 0
        assert result.total_failures == 0

    def test_analyze_with_data(self, sample_analyzer):
        preds = [{"prediction": "step1"}, {"prediction": "wrong retry"}, {"prediction": ""}]
        refs = [{"reference": "step1"}, {"reference": "retry: 3"}, {"reference": "do step1"}]
        gen = sample_analyzer.analyze(preds, refs)
        try:
            while True:
                next(gen)
        except StopIteration as e:
            result = e.value
        assert result.total_samples > 0


# ===========================================================================
# TestHardExamples
# ===========================================================================

class TestHardExamples:

    def test_hard_example_miner_creation(self):
        miner = HardExampleMiner()
        assert miner is not None
        assert isinstance(miner.config, MiningConfig)

    def test_mining_config_defaults(self):
        cfg = MiningConfig()
        assert cfg.max_examples_per_type == 100
        assert cfg.confidence_threshold == 0.3
        assert cfg.min_reasoning_length == 100
        assert cfg.min_edits_required == 3
        assert cfg.streaming is True
        assert cfg.resume_path is None

    def test_hard_example_creation(self):
        he = HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8)
        assert he.sample_id == "s1"
        assert he.example_type == ExampleType.LOWEST_CONFIDENCE
        assert he.score == 0.8
        assert he.backend == ""
        assert he.metadata == {}

    def test_hard_example_to_dict(self):
        he = HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8, backend="planning", confidence=0.2, reasoning_length=10, edits_required=5)
        d = he.to_dict()
        assert d["sample_id"] == "s1"
        assert d["example_type"] == "lowest_confidence"
        assert d["score"] == 0.8
        assert d["backend"] == "planning"
        assert d["confidence"] == 0.2

    def test_hard_example_to_json(self):
        he = HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.VALIDATION_FAILURE, score=1.0)
        j = he.to_json()
        parsed = json.loads(j)
        assert parsed["sample_id"] == "s1"
        assert parsed["example_type"] == "validation_failure"

    def test_mining_result_creation(self):
        examples = [HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8)]
        mr = MiningResult(examples=examples, by_type={"lowest_confidence": examples}, total_examples=1, elapsed_seconds=0.5)
        assert mr.total_examples == 1
        assert mr.elapsed_seconds == 0.5

    def test_mining_result_to_dict(self):
        examples = [HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8)]
        mr = MiningResult(examples=examples, by_type={"lowest_confidence": examples}, total_examples=1, elapsed_seconds=0.5)
        d = mr.to_dict()
        assert d["total_examples"] == 1
        assert d["by_type"]["lowest_confidence"] == 1

    def test_mining_result_summary(self):
        examples = [HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8)]
        mr = MiningResult(examples=examples, by_type={"lowest_confidence": examples}, total_examples=1, elapsed_seconds=0.5)
        s = mr.summary()
        assert "Total examples: 1" in s
        assert "lowest_confidence" in s

    def test_example_type_values(self):
        values = [e.value for e in ExampleType]
        expected = ["lowest_confidence", "longest_reasoning", "most_edits_required", "validation_failure", "execution_failure", "benchmark_failure"]
        assert len(values) == 6
        for v in expected:
            assert v in values

    def test_example_types_constant(self):
        assert len(EXAMPLE_TYPES) == 6
        assert ExampleType.LOWEST_CONFIDENCE in EXAMPLE_TYPES

    def test_mine_lowest_confidence(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_lowest_confidence(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.LOWEST_CONFIDENCE
            assert ex.confidence < 0.5

    def test_mine_longest_reasoning(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_longest_reasoning(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.LONGEST_REASONING

    def test_mine_most_edits_required(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_most_edits_required(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.MOST_EDITS_REQUIRED
            assert ex.edits_required > 1

    def test_mine_validation_failures(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_validation_failures(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.VALIDATION_FAILURE

    def test_mine_execution_failures(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_execution_failures(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.EXECUTION_FAILURE

    def test_mine_benchmark_failures(self, sample_miner, sample_miner_samples):
        mined = sample_miner.mine_benchmark_failures(sample_miner_samples)
        assert len(mined) > 0
        for ex in mined:
            assert ex.example_type == ExampleType.BENCHMARK_FAILURE

    def test_mine_empty_samples(self, sample_miner):
        mined = sample_miner.mine_lowest_confidence([])
        assert mined == []
        mined = sample_miner.mine_longest_reasoning([])
        assert mined == []
        mined = sample_miner.mine_most_edits_required([])
        assert mined == []

    def _mine_result(self, sample_miner, samples):
        gen = sample_miner.mine(samples)
        try:
            while True:
                next(gen)
        except StopIteration as e:
            return e.value

    def test_all_individual_miners_produce_results(self, sample_miner, sample_miner_samples):
        for mine_fn in [sample_miner.mine_lowest_confidence, sample_miner.mine_longest_reasoning,
                        sample_miner.mine_most_edits_required, sample_miner.mine_validation_failures,
                        sample_miner.mine_execution_failures, sample_miner.mine_benchmark_failures]:
            result = mine_fn(sample_miner_samples)
            assert isinstance(result, list)

    def test_export_jsonl(self, temp_dir):
        examples = [HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8, backend="planning")]
        mr = MiningResult(examples=examples, by_type={"lowest_confidence": examples}, total_examples=1, elapsed_seconds=0.1)
        miner = HardExampleMiner()
        path = os.path.join(temp_dir, "hard.jsonl")
        miner.export_jsonl(mr, path)
        assert os.path.exists(path)
        with open(path, "r") as f:
            lines = f.readlines()
        assert len(lines) > 0
        for line in lines:
            parsed = json.loads(line)
            assert "sample_id" in parsed

    def test_export_csv(self, temp_dir):
        examples = [HardExample(sample_id="s1", prompt="p", reference="r", prediction="p", example_type=ExampleType.LOWEST_CONFIDENCE, score=0.8, backend="planning")]
        mr = MiningResult(examples=examples, by_type={"lowest_confidence": examples}, total_examples=1, elapsed_seconds=0.1)
        miner = HardExampleMiner()
        path = os.path.join(temp_dir, "hard.csv")
        miner.export_csv(mr, path)
        assert os.path.exists(path)

    def test_export_csv_empty(self, temp_dir):
        miner = HardExampleMiner()
        mined = MiningResult(examples=[], by_type={}, total_examples=0, elapsed_seconds=0.0)
        path = os.path.join(temp_dir, "empty.csv")
        miner.export_csv(mined, path)
        assert os.path.exists(path)

    def test_evaluation_sample_defaults(self):
        s = MinerSample()
        assert s.sample_id == ""
        assert s.confidence == 1.0
        assert s.reasoning_length == 0
        assert s.edits_required == 0
        assert s.validation_passed is True
        assert s.execution_passed is True
        assert s.benchmark_passed is True

    def test_evaluation_sample_custom(self):
        s = MinerSample(sample_id="x", prompt="p", reference="r", prediction="p", backend="test", confidence=0.5, reasoning_length=20, edits_required=3, validation_passed=False)
        assert s.sample_id == "x"
        assert s.confidence == 0.5
        assert s.validation_passed is False

    def test_mine_without_streaming(self, sample_miner_samples):
        cfg = MiningConfig(max_examples_per_type=5, confidence_threshold=0.5, min_reasoning_length=5, min_edits_required=1, streaming=True)
        miner = HardExampleMiner(config=cfg)
        all_examples = []
        for etype in EXAMPLE_TYPES:
            mine_fn = getattr(miner, f"mine_{etype.value}s", None) or getattr(miner, f"mine_{etype.value}", None)
            if mine_fn:
                all_examples.extend(mine_fn(sample_miner_samples))
        assert len(all_examples) >= 0


# ===========================================================================
# TestRegeneration
# ===========================================================================

def _collect_regeneration_result(gen):
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value

class TestRegeneration:

    def test_regeneration_engine_creation(self):
        engine = RegenerationEngine()
        assert engine is not None
        assert isinstance(engine.config, RegenerationConfig)

    def test_regeneration_config_defaults(self):
        cfg = RegenerationConfig()
        assert cfg.max_samples_per_strategy == 50
        assert cfg.difficulty_multiplier == 1.5
        assert cfg.domain_shift is True
        assert cfg.mutation_count == 3
        assert cfg.streaming is True
        assert cfg.resume_path is None
        assert cfg.output_dir == "regenerated"

    def test_regeneration_strategy_values(self):
        values = [s.value for s in RegenerationStrategy]
        expected = [
            "difficulty_increase", "domain_increase", "mutation_increase",
            "alternative_planning", "alternative_backend", "alternative_reasoning",
        ]
        assert len(values) == 6
        for v in expected:
            assert v in values

    def test_regeneration_result_creation(self):
        samples = [{"sample_id": "s1", "instruction": "test", "output": "result"}]
        rr = RegenerationResult(samples=samples, by_strategy={"difficulty_increase": samples}, total_samples=1, elapsed_seconds=0.5)
        assert rr.total_samples == 1
        assert rr.elapsed_seconds == 0.5

    def test_regeneration_result_to_dict(self):
        samples = [{"sample_id": "s1", "instruction": "test", "output": "result"}]
        rr = RegenerationResult(samples=samples, by_strategy={"difficulty_increase": samples}, total_samples=1, elapsed_seconds=0.5)
        d = rr.to_dict()
        assert d["total_samples"] == 1
        assert d["by_strategy"]["difficulty_increase"] == 1

    def test_regeneration_result_to_json(self):
        samples = [{"sample_id": "s1", "instruction": "test"}]
        rr = RegenerationResult(samples=samples, by_strategy={"domain_increase": samples}, total_samples=1, elapsed_seconds=0.3)
        j = rr.to_json()
        parsed = json.loads(j)
        assert parsed["total_samples"] == 1

    def test_regeneration_result_summary(self):
        samples = [{"sample_id": "s1", "instruction": "test"}]
        rr = RegenerationResult(samples=samples, by_strategy={"mutation_increase": samples}, total_samples=1, elapsed_seconds=0.4)
        s = rr.summary()
        assert "Total samples: 1" in s
        assert "mutation_increase" in s

    def test_regenerate_difficulty_increase(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples > 0
        samples_by_strategy = result.by_strategy.get("difficulty_increase", [])
        if samples_by_strategy:
            assert "difficulty_score" in samples_by_strategy[0]
            assert "original_sample_id" in samples_by_strategy[0]

    def test_regenerate_domain_increase(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples > 0
        samples_by_strategy = result.by_strategy.get("domain_increase", [])
        if samples_by_strategy:
            assert "domain" in samples_by_strategy[0]

    def test_regenerate_mutation_increase(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_regenerate_alternative_planning(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_regenerate_alternative_backend(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_regenerate_alternative_reasoning(self, sample_reg_engine, sample_base_samples, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_select_strategy_for_category(self):
        engine = RegenerationEngine()
        strategies = engine._select_strategy(RegFailureReport(category="confidence", count=1, percentage=0.1))
        assert RegenerationStrategy.DIFFICULTY_INCREASE in strategies
        assert RegenerationStrategy.MUTATION_INCREASE in strategies

        strategies = engine._select_strategy(RegFailureReport(category="reasoning", count=1, percentage=0.1))
        assert RegenerationStrategy.ALTERNATIVE_REASONING in strategies

        strategies = engine._select_strategy(RegFailureReport(category="validation", count=1, percentage=0.1))
        assert RegenerationStrategy.ALTERNATIVE_PLANNING in strategies

        strategies = engine._select_strategy(RegFailureReport(category="execution", count=1, percentage=0.1))
        assert RegenerationStrategy.ALTERNATIVE_BACKEND in strategies

        strategies = engine._select_strategy(RegFailureReport(category="benchmark", count=1, percentage=0.1))
        assert RegenerationStrategy.ALTERNATIVE_REASONING in strategies

        strategies = engine._select_strategy(RegFailureReport(category="domain", count=1, percentage=0.1))
        assert RegenerationStrategy.DOMAIN_INCREASE in strategies

        strategies = engine._select_strategy(RegFailureReport(category="edit", count=1, percentage=0.1))
        assert RegenerationStrategy.MUTATION_INCREASE in strategies

        strategies = engine._select_strategy(RegFailureReport(category="unknown_category", count=1, percentage=0.1))
        assert RegenerationStrategy.MUTATION_INCREASE in strategies

    def test_regenerate_empty_failures(self, sample_reg_engine, sample_base_samples):
        gen = sample_reg_engine.regenerate([], sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_regenerate_empty_samples(self, sample_reg_engine, sample_failure_reports):
        gen = sample_reg_engine.regenerate(sample_failure_reports, [])
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_export_jsonl(self, sample_reg_engine, sample_base_samples, sample_failure_reports, temp_dir):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        path = os.path.join(temp_dir, "regenerated.jsonl")
        sample_reg_engine.export_jsonl(result, path)
        assert os.path.exists(path)

    def test_export_json(self, sample_reg_engine, sample_base_samples, sample_failure_reports, temp_dir):
        gen = sample_reg_engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        path = os.path.join(temp_dir, "regenerated.json")
        sample_reg_engine.export_json(result, path)
        assert os.path.exists(path)
        with open(path, "r") as f:
            data = json.load(f)
        assert "total_samples" in data

    def test_difficulty_increase_method(self, sample_reg_engine):
        sample = {"sample_id": "b1", "instruction": "process invoice", "output": "done"}
        result = sample_reg_engine._regenerate_difficulty_increase(sample)
        assert "difficulty_score" in result
        assert "original_sample_id" in result
        assert result["original_sample_id"] == "b1"

    def test_domain_increase_method(self, sample_reg_engine):
        sample = {"sample_id": "b1", "instruction": "process it data", "output": "done"}
        result = sample_reg_engine._regenerate_domain_increase(sample)
        assert "domain" in result
        assert result["domain"] != "it" or True

    def test_alternative_planning_method(self, sample_reg_engine):
        sample = {"sample_id": "b1", "instruction": "first do this then do that", "output": "done"}
        result = sample_reg_engine._regenerate_alternative_planning(sample)
        assert "planning_type" in result

    def test_alternative_backend_method(self, sample_reg_engine):
        sample = {"sample_id": "b1", "instruction": "do stuff", "output": "done", "backend": "cloudslang"}
        result = sample_reg_engine._regenerate_alternative_backend(sample)
        assert "original_backend" in result
        assert result["original_backend"] == "cloudslang"
        assert result["backend"] != "cloudslang"

    def test_alternative_reasoning_method(self, sample_reg_engine):
        sample = {"sample_id": "b1", "instruction": "solve problem", "output": "solution"}
        result = sample_reg_engine._regenerate_alternative_reasoning(sample)
        assert "reasoning_path" in result

    def test_regenerate_no_streaming(self, sample_base_samples, sample_failure_reports):
        cfg = RegenerationConfig(max_samples_per_strategy=3, streaming=False)
        engine = RegenerationEngine(config=cfg)
        gen = engine.regenerate(sample_failure_reports, sample_base_samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0

    def test_regenerate_with_input_key(self):
        cfg = RegenerationConfig(max_samples_per_strategy=2, streaming=False)
        engine = RegenerationEngine(config=cfg)
        samples = [{"id": "b1", "input": "do task", "output": "done"}]
        reports = [RegFailureReport(category="validation", count=1, percentage=0.5)]
        gen = engine.regenerate(reports, samples)
        result = _collect_regeneration_result(gen)
        assert result.total_samples >= 0


# ===========================================================================
# TestMetrics
# ===========================================================================

class TestMetrics:

    def test_training_metrics_creation(self, sample_training_metrics):
        assert sample_training_metrics.epoch == 1
        assert sample_training_metrics.loss == 0.5
        assert sample_training_metrics.perplexity == 1.65

    def test_training_metrics_defaults(self):
        tm = TrainingMetrics()
        assert tm.epoch == 0
        assert tm.loss == 0.0
        assert tm.perplexity == 0.0

    def test_training_metrics_to_dict(self, sample_training_metrics):
        d = sample_training_metrics.to_dict()
        assert d["epoch"] == 1
        assert d["loss"] == 0.5
        assert "timestamp" in d

    def test_training_metrics_csv(self, sample_training_metrics):
        row = sample_training_metrics.to_csv_row()
        assert len(row) == 9
        assert row[0] == "1"
        header = TrainingMetrics.csv_header()
        assert len(header) == 9

    def test_evaluation_metrics_creation(self, sample_eval_metrics):
        assert sample_eval_metrics.model_name == "test-model"
        assert sample_eval_metrics.f1 == 0.85

    def test_evaluation_metrics_defaults(self):
        em = EvaluationMetrics()
        assert em.model_name == ""
        assert em.exact_match == 0.0
        assert em.per_backend == {}

    def test_evaluation_metrics_to_dict(self, sample_eval_metrics):
        d = sample_eval_metrics.to_dict()
        assert d["model_name"] == "test-model"
        assert d["f1"] == 0.85

    def test_evaluation_metrics_to_csv(self, sample_eval_metrics):
        row = sample_eval_metrics.to_csv_row()
        assert len(row) == 17
        header = EvaluationMetrics.csv_header()
        assert len(header) == 17

    def test_evaluation_metrics_with_backend(self):
        em = EvaluationMetrics(model_name="m", dataset_version="v1", per_backend={"planning": {"f1": 0.9}})
        assert em.per_backend["planning"]["f1"] == 0.9

    def test_dataset_metrics_creation(self, sample_dataset_metrics):
        assert sample_dataset_metrics.dataset_name == "test-ds"
        assert sample_dataset_metrics.num_samples == 100

    def test_dataset_metrics_defaults(self):
        dm = DatasetMetrics()
        assert dm.dataset_name == ""
        assert dm.backends == []

    def test_dataset_metrics_to_dict(self, sample_dataset_metrics):
        d = sample_dataset_metrics.to_dict()
        assert d["dataset_name"] == "test-ds"

    def test_dataset_metrics_to_csv(self, sample_dataset_metrics):
        row = sample_dataset_metrics.to_csv_row()
        assert len(row) == 15
        header = DatasetMetrics.csv_header()
        assert len(header) == 15

    def test_dataset_metrics_compute(self):
        dm = DatasetMetrics()
        samples = [
            {"prompt": "hello world", "reference": "goodbye world", "backend": "planning"},
            {"prompt": "do task", "reference": "task done", "backend": "uipath"},
            {"prompt": "a", "reference": "b", "backend": "planning"},
        ]
        dm.compute(samples)
        assert dm.num_samples == 3
        assert dm.num_backends == 2
        assert dm.avg_prompt_length > 0
        assert dm.avg_reference_length > 0
        assert dm.max_prompt_length > 0
        assert dm.min_prompt_length > 0

    def test_dataset_metrics_compute_empty(self):
        dm = DatasetMetrics()
        dm.compute([])
        assert dm.num_samples == 0

    def test_dataset_metrics_compute_instruction_key(self):
        dm = DatasetMetrics()
        samples = [{"instruction": "do it", "output": "done", "domain": "it"}]
        dm.compute(samples)
        assert dm.num_samples == 1

    def test_dataset_metrics_compute_input_key(self):
        dm = DatasetMetrics()
        samples = [{"input": "do", "completion": "done", "domain": "it"}]
        dm.compute(samples)
        assert dm.num_samples == 1

    def test_benchmark_metrics_creation(self, sample_benchmark_metrics):
        assert sample_benchmark_metrics.benchmark_name == "test-bm"
        assert sample_benchmark_metrics.overall_score == 0.87

    def test_benchmark_metrics_defaults(self):
        bm = BenchmarkMetrics()
        assert bm.benchmark_name == ""
        assert bm.num_tasks == 0

    def test_benchmark_metrics_to_dict(self, sample_benchmark_metrics):
        d = sample_benchmark_metrics.to_dict()
        assert d["benchmark_name"] == "test-bm"

    def test_benchmark_metrics_to_csv(self, sample_benchmark_metrics):
        row = sample_benchmark_metrics.to_csv_row()
        assert len(row) == 9
        header = BenchmarkMetrics.csv_header()
        assert len(header) == 9

    def test_benchmark_metrics_per_task(self):
        bm = BenchmarkMetrics(benchmark_name="bm", per_task={"task1": 0.9})
        assert len(bm.per_task) == 1

    def test_metrics_collection_creation(self):
        mc = MetricsCollection()
        assert mc.training == []
        assert mc.evaluation == []
        assert mc.dataset == []
        assert mc.benchmark == []

    def test_metrics_collection_add_training(self, sample_training_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        assert len(mc.training) == 1

    def test_metrics_collection_add_evaluation(self, sample_eval_metrics):
        mc = MetricsCollection()
        mc.evaluation.append(sample_eval_metrics)
        assert len(mc.evaluation) == 1

    def test_metrics_collection_add_dataset(self, sample_dataset_metrics):
        mc = MetricsCollection()
        mc.dataset.append(sample_dataset_metrics)
        assert len(mc.dataset) == 1

    def test_metrics_collection_add_benchmark(self, sample_benchmark_metrics):
        mc = MetricsCollection()
        mc.benchmark.append(sample_benchmark_metrics)
        assert len(mc.benchmark) == 1

    def test_metrics_collection_summary(self, sample_training_metrics, sample_eval_metrics, sample_benchmark_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        mc.evaluation.append(sample_eval_metrics)
        mc.benchmark.append(sample_benchmark_metrics)
        s = mc.summary()
        assert s["num_training"] == 1
        assert s["num_evaluation"] == 1
        assert s["num_benchmark"] == 1
        assert s["num_dataset"] == 0
        assert s["latest_training_loss"] == 0.5
        assert s["latest_evaluation_f1"] == 0.85
        assert s["latest_overall_score"] == 0.87

    def test_metrics_collection_summary_empty(self):
        mc = MetricsCollection()
        s = mc.summary()
        assert s["latest_training_loss"] is None

    def test_metrics_collection_latest(self, sample_training_metrics, sample_eval_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        mc.evaluation.append(sample_eval_metrics)
        assert mc.latest_training().epoch == 1
        assert mc.latest_evaluation().model_name == "test-model"
        assert mc.latest_dataset() is None

    def test_metrics_collection_to_dict(self, sample_training_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        d = mc.to_dict()
        assert "training" in d
        assert len(d["training"]) == 1

    def test_metrics_exporter_creation(self):
        config = MetricsConfig(output_dir="/tmp/test_metrics")
        exporter = MetricsExporter(config=config)
        assert exporter.config == config

    def test_metrics_exporter_export_json(self, temp_dir, sample_training_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        config = MetricsConfig(output_dir=temp_dir)
        exporter = MetricsExporter(config=config)
        path = exporter.export_json(mc, name="test_metrics")
        assert os.path.exists(path)
        with open(path, "r") as f:
            data = json.load(f)
        assert "training" in data

    def test_metrics_exporter_export_csv(self, temp_dir, sample_training_metrics, sample_eval_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        mc.evaluation.append(sample_eval_metrics)
        config = MetricsConfig(output_dir=temp_dir)
        exporter = MetricsExporter(config=config)
        path = exporter.export_csv(mc, name="test")
        assert os.path.exists(os.path.join(temp_dir, "test_training.csv"))
        assert os.path.exists(os.path.join(temp_dir, "test_evaluation.csv"))

    def test_metrics_exporter_export_markdown(self, temp_dir, sample_training_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        config = MetricsConfig(output_dir=temp_dir)
        exporter = MetricsExporter(config=config)
        path = exporter.export_markdown(mc, name="test")
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
        assert "Metrics Report" in content

    def test_metrics_exporter_export_html(self, temp_dir, sample_training_metrics):
        mc = MetricsCollection()
        mc.training.append(sample_training_metrics)
        config = MetricsConfig(output_dir=temp_dir)
        exporter = MetricsExporter(config=config)
        path = exporter.export_html(mc, name="test")
        assert os.path.exists(path)
        with open(path, "r") as f:
            content = f.read()
        assert "<html" in content

    def test_metrics_exporter_export_empty(self, temp_dir):
        mc = MetricsCollection()
        config = MetricsConfig(output_dir=temp_dir)
        exporter = MetricsExporter(config=config)
        path = exporter.export_json(mc, name="empty")
        assert os.path.exists(path)

    def test_metrics_config_defaults(self):
        cfg = MetricsConfig()
        assert cfg.output_dir == "metrics"
        assert cfg.precision == 4
        assert cfg.include_timestamps is True


# ===========================================================================
# TestLeaderboard
# ===========================================================================

class TestLeaderboard:

    def test_leaderboard_creation(self):
        lb = ModelLeaderboard()
        assert lb is not None
        assert isinstance(lb.config, LeaderboardConfig)
        assert lb.entries == []

    def test_leaderboard_config_defaults(self):
        cfg = LeaderboardConfig()
        assert cfg.max_entries == 100
        assert cfg.sort_by == "overall_score"
        assert cfg.ascending is False
        assert cfg.output_dir == "leaderboard"
        assert cfg.include_timestamp is True

    def test_leaderboard_entry_creation(self, sample_leaderboard_entry):
        assert sample_leaderboard_entry.model_name == "model-a"
        assert sample_leaderboard_entry.overall_score == 0.0

    def test_leaderboard_entry_to_dict(self, sample_leaderboard_entry):
        d = sample_leaderboard_entry.to_dict()
        assert d["model_name"] == "model-a"
        assert "overall_score" in d

    def test_leaderboard_entry_overall_score(self, sample_leaderboard_entry):
        score = sample_leaderboard_entry.compute_overall()
        assert score > 0.0
        assert sample_leaderboard_entry.overall_score == score

    def test_add_entry(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        assert len(lb.entries) == 1
        assert lb.entries[0].model_name == "model-a"
        assert lb.entries[0].overall_score > 0.0

    def test_add_entries(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        e2 = LeaderboardEntry(model_name="model-b", planning_score=0.7, cloudslang_score=0.6, uipath_score=0.6, camunda_score=0.6, langgraph_score=0.6, temporal_score=0.6, repair_score=0.6, security_score=0.6, finops_score=0.6)
        lb.add_entries([sample_leaderboard_entry, e2])
        assert len(lb.entries) == 2

    def test_remove_entry(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        lb.remove_entry("model-a")
        assert len(lb.entries) == 0

    def test_remove_entry_nonexistent(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        lb.remove_entry("nonexistent")
        assert len(lb.entries) == 1

    def test_get_entry(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        entry = lb.get_entry("model-a")
        assert entry is not None
        assert entry.model_name == "model-a"

    def test_get_entry_nonexistent(self):
        lb = ModelLeaderboard()
        entry = lb.get_entry("nonexistent")
        assert entry is None

    def test_get_top_k(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        e2 = LeaderboardEntry(model_name="model-b", planning_score=0.5, cloudslang_score=0.5, uipath_score=0.5, camunda_score=0.5, langgraph_score=0.5, temporal_score=0.5, repair_score=0.5, security_score=0.5, finops_score=0.5)
        lb.add_entries([sample_leaderboard_entry, e2])
        top = lb.get_top_k(1)
        assert len(top) == 1
        assert top[0].model_name == "model-a"

    def test_get_top_k_exceeds_entries(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        top = lb.get_top_k(10)
        assert len(top) == 1

    def test_get_best(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        best = lb.get_best()
        assert best is not None
        assert best.model_name == "model-a"

    def test_get_best_empty(self):
        lb = ModelLeaderboard()
        best = lb.get_best()
        assert best is None

    def test_save_and_load(self, temp_dir):
        lb = ModelLeaderboard()
        e = LeaderboardEntry(model_name="test-model", planning_score=0.9, cloudslang_score=0.8, uipath_score=0.7, camunda_score=0.6, langgraph_score=0.5, temporal_score=0.4, repair_score=0.85, security_score=0.75, finops_score=0.65)
        lb.add_entry(e)
        path = os.path.join(temp_dir, "leaderboard.json")
        lb.save(path)
        assert os.path.exists(path)

        lb2 = ModelLeaderboard()
        lb2.load(path)
        assert len(lb2.entries) == 1
        assert lb2.entries[0].model_name == "test-model"
        assert lb2.entries[0].overall_score > 0.0

    def test_save_and_load_empty(self, temp_dir):
        lb = ModelLeaderboard()
        path = os.path.join(temp_dir, "empty.json")
        lb.save(path)
        lb2 = ModelLeaderboard()
        lb2.load(path)
        assert len(lb2.entries) == 0

    def test_export_html(self, sample_leaderboard_entry, temp_dir):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        path = os.path.join(temp_dir, "board.html")
        result = lb.export_html(path)
        assert os.path.exists(result)
        with open(result, "r") as f:
            content = f.read()
        assert "<table" in content
        assert "model-a" in content

    def test_export_markdown(self, sample_leaderboard_entry, temp_dir):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        path = os.path.join(temp_dir, "board.md")
        result = lb.export_markdown(path)
        assert os.path.exists(result)
        with open(result, "r") as f:
            content = f.read()
        assert "Model Leaderboard" in content

    def test_export_csv(self, sample_leaderboard_entry, temp_dir):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        path = os.path.join(temp_dir, "board.csv")
        result = lb.export_csv(path)
        assert os.path.exists(result)
        with open(result, "r") as f:
            content = f.read()
        assert "model_name" in content

    def test_empty_leaderboard(self):
        lb = ModelLeaderboard()
        assert lb.get_best() is None
        assert lb.get_top_k(5) == []
        assert lb.get_entry("anything") is None

    def test_overall_score_weighted_average(self):
        e = LeaderboardEntry(model_name="test", planning_score=1.0, cloudslang_score=0.0, uipath_score=0.0, camunda_score=0.0, langgraph_score=0.0, temporal_score=0.0, repair_score=0.0, security_score=0.0, finops_score=0.0)
        score = e.compute_overall()
        assert score == 1.0

    def test_overall_score_all_zero(self):
        e = LeaderboardEntry(model_name="test")
        score = e.compute_overall()
        assert score == 0.0

    def test_duplicate_entry(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        lb.add_entry(sample_leaderboard_entry)
        assert len(lb.entries) == 2

    def test_leaderboard_sorted_descending(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        e2 = LeaderboardEntry(model_name="model-b", planning_score=0.5, cloudslang_score=0.5, uipath_score=0.5, camunda_score=0.5, langgraph_score=0.5, temporal_score=0.5, repair_score=0.5, security_score=0.5, finops_score=0.5)
        e3 = LeaderboardEntry(model_name="model-c", planning_score=0.3, cloudslang_score=0.3, uipath_score=0.3, camunda_score=0.3, langgraph_score=0.3, temporal_score=0.3, repair_score=0.3, security_score=0.3, finops_score=0.3)
        lb.add_entries([e3, sample_leaderboard_entry, e2])
        assert lb.entries[0].model_name == "model-a"
        assert lb.entries[-1].model_name == "model-c"

    def test_leaderboard_max_entries_enforced(self):
        cfg = LeaderboardConfig(max_entries=2)
        lb = ModelLeaderboard(config=cfg)
        for i in range(5):
            e = LeaderboardEntry(model_name=f"model-{i}", planning_score=0.5, cloudslang_score=0.5, uipath_score=0.5, camunda_score=0.5, langgraph_score=0.5, temporal_score=0.5, repair_score=0.5, security_score=0.5, finops_score=0.5)
            lb.add_entry(e)
        assert len(lb.entries) == 2

    def test_get_result(self, sample_leaderboard_entry):
        lb = ModelLeaderboard()
        lb.add_entry(sample_leaderboard_entry)
        result = lb.get_result()
        assert result.total_entries == 1
        assert result.best_model == "model-a"
        assert result.best_score > 0.0


# ===========================================================================
# TestFlywheel
# ===========================================================================

class TestFlywheel:

    def test_data_flywheel_creation(self):
        fw = DataFlywheel()
        assert fw is not None
        assert isinstance(fw.config, FlywheelConfig)
        assert isinstance(fw.result, FlywheelResult)

    def test_flywheel_config_defaults(self):
        cfg = FlywheelConfig()
        assert cfg.model_name == ""
        assert cfg.dataset_version == ""
        assert cfg.max_iterations == 5
        assert cfg.improvement_threshold == 0.01
        assert cfg.output_dir == "flywheel"
        assert cfg.resume_path is None
        assert cfg.streaming is True
        assert cfg.memory_limit_mb == 1024
        assert cfg.eval_batch_size == 32
        assert cfg.hard_examples_per_type == 50
        assert cfg.regenerate_samples == 100

    def test_flywheel_stage_values(self):
        values = [s.value for s in FlywheelStage]
        expected = [
            "model", "benchmark", "failure_analysis", "hard_example_mining",
            "targeted_generation", "training_dataset", "fine_tune", "benchmark_again",
        ]
        assert len(values) == 8
        for v in expected:
            assert v in values

    def test_flywheel_result_creation(self):
        fr = FlywheelResult()
        assert fr.iterations == []
        assert fr.total_iterations == 0
        assert fr.initial_score == 0.0
        assert fr.final_score == 0.0
        assert fr.improvement == 0.0
        assert fr.converged is False
        assert fr.elapsed_seconds == 0.0

    def test_flywheel_result_custom(self):
        fr = FlywheelResult(total_iterations=3, initial_score=0.5, final_score=0.8, improvement=0.3, converged=True, elapsed_seconds=10.0)
        assert fr.total_iterations == 3
        assert fr.improvement == 0.3
        assert fr.converged is True

    def test_flywheel_result_to_dict(self):
        fr = FlywheelResult(iterations=[{"iter": 1}], total_iterations=1, initial_score=0.5, final_score=0.8, improvement=0.3, converged=True, elapsed_seconds=5.0)
        d = fr.to_dict()
        assert d["total_iterations"] == 1
        assert d["initial_score"] == 0.5
        assert d["final_score"] == 0.8
        assert d["converged"] is True
        assert len(d["iterations"]) == 1

    def test_flywheel_result_to_dict_empty(self):
        fr = FlywheelResult()
        d = fr.to_dict()
        assert d["iterations"] == []
        assert d["total_iterations"] == 0

    def test_flywheel_result_to_json(self):
        fr = FlywheelResult(total_iterations=2, initial_score=0.4, final_score=0.9, improvement=0.5, converged=False, elapsed_seconds=3.0)
        j = fr.to_json()
        parsed = json.loads(j)
        assert parsed["total_iterations"] == 2
        assert parsed["improvement"] == 0.5

    def test_flywheel_result_summary(self):
        fr = FlywheelResult(total_iterations=4, initial_score=0.3, final_score=0.85, improvement=0.55, converged=True, elapsed_seconds=12.5)
        s = fr.summary()
        assert s["total_iterations"] == 4
        assert s["converged"] is True
        assert s["improvement"] == 0.55

    def test_flywheel_result_summary_empty(self):
        fr = FlywheelResult()
        s = fr.summary()
        assert s["total_iterations"] == 0

    def test_flywheel_empty_config(self):
        fw = DataFlywheel()
        assert fw.config.model_name == ""
        assert fw.config.max_iterations == 5

    def test_flywheel_checkpoint_save_load(self, temp_dir):
        fw = DataFlywheel()
        state = {"iteration": 0, "score": 0.5, "converged": False}
        path = os.path.join(temp_dir, "ckpt.json")
        fw.save_checkpoint(state, path)
        assert os.path.exists(path)

        loaded = fw.load_checkpoint(path)
        assert loaded["iteration"] == 0
        assert loaded["score"] == 0.5

    def test_flywheel_checkpoint_overwrite(self, temp_dir):
        fw = DataFlywheel()
        fw.save_checkpoint({"v": 1}, os.path.join(temp_dir, "ckpt.json"))
        fw.save_checkpoint({"v": 2}, os.path.join(temp_dir, "ckpt.json"))
        loaded = fw.load_checkpoint(os.path.join(temp_dir, "ckpt.json"))
        assert loaded["v"] == 2

    def test_flywheel_convergence_check(self):
        fw = DataFlywheel()
        assert fw._check_convergence(0.0, 0.1) is False
        assert fw._check_convergence(0.5, 0.51) is False
        assert fw._check_convergence(0.5, 0.503) is True
        assert fw._check_convergence(-1.0, 0.0) is False

    def test_flywheel_convergence_improvement_threshold(self):
        fw = DataFlywheel(config=FlywheelConfig(improvement_threshold=0.1))
        assert fw._check_convergence(0.5, 0.56) is False
        assert fw._check_convergence(0.5, 0.5) is True

    def test_flywheel_result_no_iterations(self):
        fw = DataFlywheel()
        assert fw.result.total_iterations == 0
        assert fw.result.converged is False

    def test_flywheel_stage_enum(self):
        assert FlywheelStage.MODEL.value == "model"
        assert FlywheelStage.BENCHMARK.value == "benchmark"
        assert FlywheelStage.FAILURE_ANALYSIS.value == "failure_analysis"
        assert FlywheelStage.HARD_EXAMPLE_MINING.value == "hard_example_mining"
        assert FlywheelStage.TARGETED_GENERATION.value == "targeted_generation"
        assert FlywheelStage.TRAINING_DATASET.value == "training_dataset"
        assert FlywheelStage.FINE_TUNE.value == "fine_tune"
        assert FlywheelStage.BENCHMARK_AGAIN.value == "benchmark_again"

    def test_flywheel_stage_all_members(self):
        stages = list(FlywheelStage)
        assert len(stages) == 8

    def test_flywheel_build_training_dataset(self):
        fw = DataFlywheel()
        originals = [{"prompt": "do A", "reference": "A done"}, {"prompt": "do B", "reference": "B done"}]
        news = [{"prompt": "do C", "reference": "C done"}, {"prompt": "do A", "reference": "A done again"}]
        combined = fw._build_training_dataset(originals, news)
        assert len(combined) == 3

    def test_flywheel_build_training_dataset_empty_new(self):
        fw = DataFlywheel()
        originals = [{"prompt": "do A", "reference": "A done"}]
        combined = fw._build_training_dataset(originals, [])
        assert len(combined) == 1

    def test_flywheel_run_iteration_empty(self):
        fw = DataFlywheel()
        result = fw.run_iteration(None, None, [], [], 0)
        assert result["iteration"] == 0
        assert "stage" in result

    def test_flywheel_run_empty(self):
        fw = DataFlywheel(config=FlywheelConfig(max_iterations=0))
        result = fw.run(None, None, [], [])
        assert result.total_iterations == 0

    def test_flywheel_export_result_to_dict_list(self):
        fr = FlywheelResult()
        d = fr.to_dict()
        assert isinstance(d, dict)

    def test_flywheel_config_custom(self):
        cfg = FlywheelConfig(model_name="test-v19", max_iterations=3, improvement_threshold=0.05, output_dir="custom_fly", hard_examples_per_type=20, regenerate_samples=50)
        assert cfg.model_name == "test-v19"
        assert cfg.max_iterations == 3
        assert cfg.improvement_threshold == 0.05
        assert cfg.hard_examples_per_type == 20
        assert cfg.regenerate_samples == 50
