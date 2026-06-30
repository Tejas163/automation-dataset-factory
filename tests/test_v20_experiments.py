import json
import os
import sys
import tempfile
import shutil
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automation_dataset_factory.factory.experiments import (
    ExperimentManager, ExperimentConfig, RunConfig,
    ExperimentRun, RunStatus, ExperimentArtifact, ArtifactType,
    RunComparison, close_connection as close_exp_conn,
)
from automation_dataset_factory.factory.production.dataset_registry import DatasetRegistry
from automation_dataset_factory.factory.production.dataset_registry import close_connection as close_ds_conn
from automation_dataset_factory.factory.trainer.registry import TrainingRegistry
from automation_dataset_factory.factory.trainer.registry import close_connection as close_tr_conn
from automation_dataset_factory.factory.trainer.orchestrator import OrchestratorConfig
from automation_dataset_factory.factory.evaluation.registry import EvaluationRegistry
from automation_dataset_factory.factory.evaluation.registry import close_connection as close_ev_conn
from automation_dataset_factory.factory.trainer.model_zoo import ModelZoo
from automation_dataset_factory.factory.leaderboard.board import ModelLeaderboard, LeaderboardEntry, LeaderboardConfig
from automation_dataset_factory.factory.leaderboard.rankings import ModelRankings, RANKING_CATEGORIES
from automation_dataset_factory.factory.reports import ReportGenerator, ReportFormat

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    close_exp_conn()
    close_ds_conn()
    close_tr_conn()
    close_ev_conn()
    shutil.rmtree(d)


@pytest.fixture
def db_path(temp_dir):
    return os.path.join(temp_dir, "experiments.db")


@pytest.fixture
def manager(db_path):
    return ExperimentManager(db_path=db_path)


@pytest.fixture
def sample_experiment(manager):
    return manager.create_experiment(name="test_experiment", description="A test experiment", tags=["test", "v20"])


@pytest.fixture
def sample_run(manager, sample_experiment):
    config = RunConfig(base_model="unsloth/Qwen2.5-7B-bnb-4bit", batch_size=2, learning_rate=2e-5)
    run = manager.start_run(sample_experiment["id"], config)
    return run


# ---------------------------------------------------------------------------
# Experiment Config Tests
# ---------------------------------------------------------------------------

class TestExperimentConfig:
    def test_create_config(self):
        config = ExperimentConfig(name="test", description="desc", tags=["a", "b"])
        assert config.name == "test"
        assert config.description == "desc"
        assert config.tags == ["a", "b"]

    def test_config_to_from_dict(self):
        config = ExperimentConfig(name="test", base_model="model", hyperparameters={"lr": 1e-4})
        d = config.to_dict()
        restored = ExperimentConfig.from_dict(d)
        assert restored.name == "test"
        assert restored.hyperparameters["lr"] == 1e-4

    def test_config_to_from_json(self):
        config = ExperimentConfig(name="test", notes="hello")
        j = config.to_json()
        restored = ExperimentConfig.from_json(j)
        assert restored.name == "test"
        assert restored.notes == "hello"


class TestRunConfig:
    def test_create_config(self):
        config = RunConfig(base_model="test", batch_size=4, learning_rate=1e-4)
        assert config.base_model == "test"
        assert config.batch_size == 4
        assert config.learning_rate == 1e-4

    def test_config_to_from_dict(self):
        config = RunConfig(base_model="m", lora_r=32, use_4bit=False)
        d = config.to_dict()
        restored = RunConfig.from_dict(d)
        assert restored.base_model == "m"
        assert restored.lora_r == 32
        assert restored.use_4bit is False


# ---------------------------------------------------------------------------
# Experiment Manager Tests
# ---------------------------------------------------------------------------

class TestExperimentManager:
    def test_create_experiment(self, manager):
        result = manager.create_experiment("test", "description", ["tag1"])
        assert "id" in result
        assert result["name"] == "test"
        assert result["description"] == "description"

    def test_get_experiment(self, manager, sample_experiment):
        exp = manager.get_experiment(sample_experiment["id"])
        assert exp is not None
        assert exp["name"] == "test_experiment"
        assert exp["description"] == "A test experiment"

    def test_list_experiments(self, manager, sample_experiment):
        exps = manager.list_experiments()
        assert len(exps) >= 1
        assert any(e["id"] == sample_experiment["id"] for e in exps)

    def test_update_experiment(self, manager, sample_experiment):
        manager.update_experiment(sample_experiment["id"], name="updated_name")
        exp = manager.get_experiment(sample_experiment["id"])
        assert exp["name"] == "updated_name"

    def test_archive_restore_experiment(self, manager, sample_experiment):
        manager.archive_experiment(sample_experiment["id"])
        exps = manager.list_experiments()
        assert not any(e["id"] == sample_experiment["id"] for e in exps)
        exps_archived = manager.list_experiments(include_archived=True)
        assert any(e["id"] == sample_experiment["id"] for e in exps_archived)
        manager.restore_experiment(sample_experiment["id"])
        exps = manager.list_experiments()
        assert any(e["id"] == sample_experiment["id"] for e in exps)

    def test_delete_experiment(self, manager, sample_experiment):
        manager.delete_experiment(sample_experiment["id"])
        assert manager.get_experiment(sample_experiment["id"]) is None

    def test_experiment_with_runs_delete(self, manager, sample_experiment):
        run = manager.start_run(sample_experiment["id"])
        manager.delete_experiment(sample_experiment["id"])
        assert manager.get_experiment(sample_experiment["id"]) is None
        assert manager.get_run(run.id) is None


class TestRunManagement:
    def test_start_run(self, manager, sample_experiment):
        run = manager.start_run(sample_experiment["id"])
        assert run.id is not None
        assert run.experiment_id == sample_experiment["id"]
        assert run.status == RunStatus.RUNNING
        assert run.git_commit_hash is not None

    def test_start_run_with_config(self, manager, sample_experiment):
        config = RunConfig(base_model="test-model", batch_size=8)
        run = manager.start_run(sample_experiment["id"], config)
        assert run.config.base_model == "test-model"
        assert run.config.batch_size == 8

    def test_finish_run(self, manager, sample_experiment, sample_run):
        manager.finish_run(sample_run.id)
        run = manager.get_run(sample_run.id)
        assert run.status == RunStatus.COMPLETED
        assert run.end_time is not None
        assert run.elapsed_seconds >= 0.0

    def test_finish_run_failed(self, manager, sample_experiment, sample_run):
        manager.finish_run(sample_run.id, RunStatus.FAILED)
        run = manager.get_run(sample_run.id)
        assert run.status == RunStatus.FAILED

    def test_get_run(self, manager, sample_experiment, sample_run):
        run = manager.get_run(sample_run.id)
        assert run is not None
        assert run.id == sample_run.id

    def test_list_runs(self, manager, sample_experiment, sample_run):
        runs = manager.list_runs(sample_experiment["id"])
        assert len(runs) >= 1
        assert runs[0].id == sample_run.id

    def test_list_runs_filter_status(self, manager, sample_experiment, sample_run):
        manager.finish_run(sample_run.id)
        runs = manager.list_runs(sample_experiment["id"], status="completed")
        assert len(runs) >= 1

    def test_log_metric(self, manager, sample_experiment, sample_run):
        manager.log_metric(sample_run.id, "accuracy", 0.95, step=100)
        run = manager.get_run(sample_run.id)
        assert run.metrics.get("accuracy") == 0.95

    def test_log_loss(self, manager, sample_experiment, sample_run):
        manager.log_loss(sample_run.id, 0.5, step=100)
        run = manager.get_run(sample_run.id)
        assert len(run.loss_history) >= 1
        assert run.loss_history[0]["loss"] == 0.5

    def test_log_eval(self, manager, sample_experiment, sample_run):
        manager.log_eval(sample_run.id, {"accuracy": 0.9, "f1": 0.88}, step=200)
        run = manager.get_run(sample_run.id)
        assert len(run.eval_history) >= 1
        assert run.eval_history[0]["metrics"]["accuracy"] == 0.9

    def test_log_checkpoint(self, manager, sample_experiment, sample_run):
        manager.log_checkpoint(sample_run.id, "/tmp/ckpt-100", step=100)
        run = manager.get_run(sample_run.id)
        assert len(run.checkpoint_history) >= 1
        assert run.checkpoint_history[0]["path"] == "/tmp/ckpt-100"

    def test_log_artifact(self, manager, sample_experiment, sample_run, temp_dir):
        artifact_path = os.path.join(temp_dir, "test.txt")
        with open(artifact_path, "w") as f:
            f.write("hello")
        artifact = manager.log_artifact(sample_run.id, artifact_path, ArtifactType.LOG)
        assert artifact is not None
        assert artifact.path == os.path.abspath(artifact_path)
        assert artifact.size_bytes > 0
        assert artifact.hash != ""

    def test_get_metrics(self, manager, sample_experiment, sample_run):
        manager.log_metric(sample_run.id, "loss", 0.5, step=1)
        manager.log_metric(sample_run.id, "loss", 0.3, step=2)
        metrics = manager.get_metrics(sample_run.id)
        assert len(metrics) == 2

    def test_get_artifacts(self, manager, sample_experiment, sample_run, temp_dir):
        path = os.path.join(temp_dir, "art.txt")
        with open(path, "w") as f:
            f.write("data")
        manager.log_artifact(sample_run.id, path, ArtifactType.CONFIG)
        artifacts = manager.get_artifacts(sample_run.id)
        assert len(artifacts) == 1

    def test_archive_restore_run(self, manager, sample_experiment, sample_run):
        manager.archive_run(sample_run.id)
        runs = manager.list_runs(experiment_id=sample_experiment["id"])
        assert not any(r.id == sample_run.id for r in runs)
        manager.restore_run(sample_run.id)
        runs = manager.list_runs(experiment_id=sample_experiment["id"])
        assert any(r.id == sample_run.id for r in runs)

    def test_get_best_run(self, manager, sample_experiment):
        run1 = manager.start_run(sample_experiment["id"])
        manager.finish_run(run1.id)
        manager.log_metric(run1.id, "val_loss", 0.5)
        run2 = manager.start_run(sample_experiment["id"])
        manager.finish_run(run2.id)
        manager.log_metric(run2.id, "val_loss", 0.3)
        run3 = manager.start_run(sample_experiment["id"])
        manager.finish_run(run3.id)
        manager.log_metric(run3.id, "val_loss", 0.4)
        best = manager.get_best_run(sample_experiment["id"], "val_loss")
        assert best is not None
        assert best.id == run2.id

    def test_delete_run(self, manager, sample_experiment, sample_run):
        manager.log_metric(sample_run.id, "test", 1.0)
        manager.delete_run(sample_run.id)
        assert manager.get_run(sample_run.id) is None
        assert len(manager.get_metrics(sample_run.id)) == 0


class TestRunComparison:
    def test_compare_metrics(self, manager, sample_experiment):
        run1 = manager.start_run(sample_experiment["id"])
        manager.log_metric(run1.id, "accuracy", 0.9)
        manager.log_metric(run1.id, "loss", 0.3)
        manager.finish_run(run1.id)
        run2 = manager.start_run(sample_experiment["id"])
        manager.log_metric(run2.id, "accuracy", 0.95)
        manager.log_metric(run2.id, "loss", 0.2)
        manager.finish_run(run2.id)
        comparison = manager.compare_runs([run1.id, run2.id])
        table = comparison.compare_metrics()
        assert len(table.headers) == 3
        assert len(table.rows) >= 2

    def test_compare_loss_curves(self, manager, sample_experiment):
        run1 = manager.start_run(sample_experiment["id"])
        manager.log_loss(run1.id, 1.0, 1)
        run2 = manager.start_run(sample_experiment["id"])
        manager.log_loss(run2.id, 0.8, 1)
        r1 = manager.get_run(run1.id)
        r2 = manager.get_run(run2.id)
        table = RunComparison([r1, r2]).compare_loss_curves()
        assert len(table.rows) == 1

    def test_compare_hardware(self, manager, sample_experiment, sample_run):
        comparison = RunComparison([sample_run])
        table = comparison.compare_hardware()
        assert "ram_gb" in [r[0] for r in table.rows]

    def test_generate_report_markdown(self, manager, sample_experiment, sample_run):
        comparison = manager.compare_runs([sample_run.id])
        report = comparison.generate_report("markdown")
        assert report.startswith("#")

    def test_generate_report_json(self, manager, sample_experiment, sample_run):
        comparison = manager.compare_runs([sample_run.id])
        j = comparison.generate_json()
        data = json.loads(j)
        assert "run_ids" in data


# ---------------------------------------------------------------------------
# Dataset Registry Tests
# ---------------------------------------------------------------------------

class TestDatasetRegistry:
    def test_register_dataset(self, temp_dir):
        db_path = os.path.join(temp_dir, "index.db")
        registry = DatasetRegistry(db_path=db_path)
        dataset_path = os.path.join(temp_dir, "data.jsonl")
        with open(dataset_path, "w") as f:
            f.write('{"id":"1","instruction":"test","output":"out"}\n')
            f.write('{"id":"2","instruction":"test2","output":"out2"}\n')
        result = registry.register_dataset(dataset_path, record_count=2, token_count=100)
        assert "id" in result
        assert result["sha256"] != ""

    def test_get_dataset(self, temp_dir):
        db_path = os.path.join(temp_dir, "index.db")
        registry = DatasetRegistry(db_path=db_path)
        dataset_path = os.path.join(temp_dir, "data.jsonl")
        with open(dataset_path, "w") as f:
            f.write('{"id":"1","output":"out"}\n')
        result = registry.register_dataset(dataset_path)
        retrieved = registry.get_dataset(result["id"])
        assert retrieved is not None
        assert retrieved["id"] == result["id"]

    def test_find_by_path(self, temp_dir):
        db_path = os.path.join(temp_dir, "index.db")
        registry = DatasetRegistry(db_path=db_path)
        dataset_path = os.path.join(temp_dir, "data.jsonl").replace("\\", "/")
        with open(dataset_path, "w") as f:
            f.write('{"id":"1"}\n')
        registry.register_dataset(dataset_path)
        found = registry.find_by_path(dataset_path)
        assert found is not None
        if found:
            assert os.path.exists(found["path"])

    def test_list_datasets(self, temp_dir):
        db_path = os.path.join(temp_dir, "index.db")
        registry = DatasetRegistry(db_path=db_path)
        assert len(registry.list_datasets()) == 0
        for i in range(3):
            p = os.path.join(temp_dir, f"data{i}.jsonl")
            with open(p, "w") as f:
                f.write('{"id":"%d"}\n' % i)
            registry.register_dataset(p)
        assert len(registry.list_datasets()) == 3

    def test_scan_jsonl_stream(self, temp_dir):
        db_path = os.path.join(temp_dir, "index.db")
        registry = DatasetRegistry(db_path=db_path)
        dataset_path = os.path.join(temp_dir, "scan.jsonl")
        with open(dataset_path, "w") as f:
            for i in range(10):
                f.write(json.dumps({
                    "id": str(i), "domain": "cloud", "difficulty": "INTERMEDIATE",
                    "task": "planning", "instruction": "do something",
                    "output": "result", "metadata": {
                        "backend": "cloudslang", "task_family": "nl_to_planning", "quality_score": 0.85,
                    },
                }) + "\n")
        result = registry.scan_jsonl_stream(dataset_path)
        assert result["record_count"] == 10


# ---------------------------------------------------------------------------
# Training Registry Tests
# ---------------------------------------------------------------------------

class TestTrainingRegistry:
    def test_register_training(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        config = OrchestratorConfig(model_name_or_path="test-model", lora_r=16, batch_size=2)
        result = registry.register_training("run-1", config)
        assert result["run_id"] == "run-1"
        assert result["base_model"] == "test-model"

    def test_get_training(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        config = OrchestratorConfig(model_name_or_path="test")
        registry.register_training("run-1", config)
        training = registry.get_training("run-1")
        assert training is not None
        assert training["base_model"] == "test"

    def test_update_training_result(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        registry.register_training("run-1", OrchestratorConfig(model_name_or_path="m"))
        registry.update_training_result("run-1", validation_loss=0.25, benchmark_score=0.85, total_steps=1000)
        training = registry.get_training("run-1")
        assert training["validation_loss"] == 0.25
        assert training["benchmark_score"] == 0.85

    def test_log_checkpoint(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        registry.register_training("run-1", OrchestratorConfig())
        registry.log_checkpoint("run-1", 100, "/tmp/ckpt-100", 0.5)
        training = registry.get_training("run-1")
        assert len(training["checkpoints"]) == 1

    def test_list_trainings(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        for i in range(3):
            registry.register_training(f"run-{i}", OrchestratorConfig(model_name_or_path=f"m{i}"))
        assert len(registry.list_trainings()) == 3

    def test_delete_training(self, temp_dir):
        db_path = os.path.join(temp_dir, "training.db")
        registry = TrainingRegistry(db_path=db_path)
        registry.register_training("run-1", OrchestratorConfig())
        registry.log_checkpoint("run-1", 1, "/tmp/c", 0.0)
        registry.delete_training("run-1")
        assert registry.get_training("run-1") is None


# ---------------------------------------------------------------------------
# Evaluation Registry Tests
# ---------------------------------------------------------------------------

class TestEvaluationRegistry:
    def test_register_evaluation(self, temp_dir):
        db_path = os.path.join(temp_dir, "eval.db")
        registry = EvaluationRegistry(db_path=db_path)
        results = {
            "overall": {"planning_accuracy": 0.85, "repair_accuracy": 0.78, "overall_score": 0.82},
            "results": {"planning": {"accuracy": 0.85, "num_samples": 100}},
        }
        result = registry.register_evaluation("run-1", results)
        assert result["run_id"] == "run-1"
        assert result["overall_score"] == 0.82

    def test_get_evaluation(self, temp_dir):
        db_path = os.path.join(temp_dir, "eval.db")
        registry = EvaluationRegistry(db_path=db_path)
        results = {
            "overall": {"planning_accuracy": 0.9, "overall_score": 0.9},
            "results": {"planning": {"accuracy": 0.9, "num_samples": 50}},
        }
        registry.register_evaluation("run-1", results)
        ev = registry.get_evaluation("run-1")
        assert ev is not None
        assert ev["run_id"] == "run-1"

    def test_get_best_by_metric(self, temp_dir):
        db_path = os.path.join(temp_dir, "eval.db")
        registry = EvaluationRegistry(db_path=db_path)
        for i, score in enumerate([0.7, 0.9, 0.8]):
            results = {"overall": {"overall_score": score}, "results": {}}
            registry.register_evaluation(f"run-{i}", results)
        best = registry.get_best_by_metric("overall_score", 1)
        assert len(best) == 1
        assert best[0]["run_id"] == "run-1"

    def test_list_evaluations(self, temp_dir):
        db_path = os.path.join(temp_dir, "eval.db")
        registry = EvaluationRegistry(db_path=db_path)
        for i in range(3):
            registry.register_evaluation(f"run-{i}", {"overall": {}, "results": {}})
        assert len(registry.list_evaluations()) == 3

    def test_delete_evaluation(self, temp_dir):
        db_path = os.path.join(temp_dir, "eval.db")
        registry = EvaluationRegistry(db_path=db_path)
        registry.register_evaluation("run-1", {"overall": {}, "results": {"b": {"accuracy": 1.0}}})
        registry.delete_evaluation("run-1")
        assert registry.get_evaluation("run-1") is None


# ---------------------------------------------------------------------------
# Model Zoo Tests
# ---------------------------------------------------------------------------

class TestModelZoo:
    def test_register_model(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        result = zoo.register_model("test-model", "/tmp/path", run_id="run-1", base_model="base")
        assert result["name"] == "test-model"
        assert result["run_id"] == "run-1"

    def test_get_model(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("test-model", "/p")
        model = zoo.get_model("test-model")
        assert model is not None
        assert model["name"] == "test-model"

    def test_get_model_by_id(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        result = zoo.register_model("m1", "/p")
        found = zoo.get_model_by_id(result["id"])
        assert found is not None
        assert found["name"] == "m1"

    def test_list_models(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", "/p")
        zoo.register_model("m2", "/p")
        assert len(zoo.list_models()) == 2

    def test_list_models_by_tag(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", "/p", tags=["production"])
        zoo.register_model("m2", "/p", tags=["experimental"])
        assert len(zoo.list_models(tag="production")) == 1

    def test_update_model(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", "/p")
        zoo.update_model("m1", description="updated")
        model = zoo.get_model("m1")
        assert model["description"] == "updated"

    def test_remove_model(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", "/p")
        zoo.remove_model("m1")
        assert zoo.get_model("m1") is None

    def test_export_model(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", "", base_model="base")
        source = os.path.join(temp_dir, "source")
        os.makedirs(source, exist_ok=True)
        # Create minimal directories to simulate export
        os.makedirs(os.path.join(source, "merged"), exist_ok=True)
        os.makedirs(os.path.join(source, "gguf"), exist_ok=True)
        dst = zoo.export_model("m1", source, include_weights=True, include_gguf=True)
        assert dst is not None
        assert os.path.exists(os.path.join(dst, "README.md"))

    def test_publish(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        source = os.path.join(temp_dir, "source")
        os.makedirs(source, exist_ok=True)
        dst = zoo.publish("published-model", source, base_model="base", description="Published model")
        assert dst != ""
        assert zoo.get_model("published-model") is not None

    def test_get_stats(self, temp_dir):
        zoo = ModelZoo(models_dir=os.path.join(temp_dir, "models"))
        zoo.register_model("m1", temp_dir)
        stats = zoo.get_stats()
        assert stats["total_models"] >= 1
        assert stats["models_dir"] == os.path.join(temp_dir, "models")


# ---------------------------------------------------------------------------
# Leaderboard Rankings Tests
# ---------------------------------------------------------------------------

class TestModelRankings:
    def test_rankings_from_leaderboard(self):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", planning_score=0.9, overall_score=0.85))
        board.add_entry(LeaderboardEntry(model_name="m2", planning_score=0.8, overall_score=0.75))
        rankings = ModelRankings(board)
        best = rankings.get_best_in_category("best_planning")
        assert best is not None
        assert best["model_name"] == "m1"
        assert best["score"] == 0.9

    def test_get_all_rankings(self):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", planning_score=0.9, cloudslang_score=0.8, overall_score=0.85))
        rankings = ModelRankings(board)
        all_r = rankings.get_all_rankings(5)
        assert "best_overall" in all_r
        assert "best_planning" in all_r
        assert "best_cloudslang" in all_r

    def test_export_markdown(self, temp_dir):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", overall_score=0.9))
        rankings = ModelRankings(board)
        path = rankings.export_markdown(os.path.join(temp_dir, "rankings.md"))
        assert os.path.exists(path)

    def test_export_html(self, temp_dir):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", overall_score=0.9))
        rankings = ModelRankings(board)
        path = rankings.export_html(os.path.join(temp_dir, "rankings.html"))
        assert os.path.exists(path)

    def test_export_csv(self, temp_dir):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", overall_score=0.9))
        rankings = ModelRankings(board)
        path = rankings.export_csv(os.path.join(temp_dir, "rankings.csv"))
        assert os.path.exists(path)

    def test_export_json(self, temp_dir):
        board = ModelLeaderboard()
        board.add_entry(LeaderboardEntry(model_name="m1", overall_score=0.9))
        rankings = ModelRankings(board)
        path = rankings.export_json(os.path.join(temp_dir, "rankings.json"))
        assert os.path.exists(path)

    def test_ranking_categories(self):
        assert "best_overall" in RANKING_CATEGORIES
        assert "best_planning" in RANKING_CATEGORIES
        assert "best_rpa" in RANKING_CATEGORIES
        assert "best_devops" in RANKING_CATEGORIES
        assert "best_reasoning" in RANKING_CATEGORIES


# ---------------------------------------------------------------------------
# Report Generation Tests
# ---------------------------------------------------------------------------

class TestReportGenerator:
    def test_experiment_report(self):
        gen = ReportGenerator()
        experiment = {"name": "Test Exp", "description": "Desc", "tags": '["a"]', "created_at": "2026-01-01"}
        runs = [{"id": "r1", "status": "completed", "base_model": "m1", "elapsed_seconds": 100, "tokens_processed": 1000, "metrics": {"loss": 0.5}, "created_at": "2026-01-01"}]
        report = gen.experiment_report(experiment, runs)
        md = report.to_markdown()
        assert "Test Exp" in md
        assert "Summary" in md

    def test_training_report(self):
        gen = ReportGenerator()
        training = {"run_id": "r1", "base_model": "test", "validation_loss": 0.25, "benchmark_score": 0.9}
        report = gen.training_report(training)
        md = report.to_markdown()
        assert "test" in md
        assert "Configuration" in md

    def test_evaluation_report(self):
        gen = ReportGenerator()
        evaluation = {"run_id": "r1", "overall_score": 0.85, "planning_accuracy": 0.9}
        report = gen.evaluation_report(evaluation)
        md = report.to_markdown()
        assert "overall_score" in md

    def test_report_markdown(self):
        gen = ReportGenerator()
        report = gen.generate({"experiment": {"name": "E1"}, "runs": []}, "experiment")
        md = report.to_markdown()
        assert md.startswith("#")

    def test_report_html(self):
        from automation_dataset_factory.factory.reports.generator import Report
        r = Report(title="Test")
        r.add_section("Section", "Content")
        html = r.to_html()
        assert "<h1>Test</h1>" in html
        assert "Content" in html

    def test_report_json(self):
        from automation_dataset_factory.factory.reports.generator import Report
        r = Report(title="Test")
        r.add_section("S1", "C1")
        j = json.loads(r.to_json())
        assert j["title"] == "Test"

    def test_report_save_markdown(self, temp_dir):
        from automation_dataset_factory.factory.reports.generator import Report
        r = Report(title="Test")
        r.add_section("S1", "C1")
        path = os.path.join(temp_dir, "report.md")
        r.save(path)
        assert os.path.exists(path)

    def test_report_save_html(self, temp_dir):
        from automation_dataset_factory.factory.reports.generator import Report
        r = Report(title="Test")
        path = os.path.join(temp_dir, "report.html")
        r.save(path, ReportFormat.HTML)
        assert os.path.exists(path)

    def test_report_add_table(self, temp_dir):
        from automation_dataset_factory.factory.reports.generator import Report
        r = Report(title="Test")
        r.add_table("Table", ["A", "B"], [["1", "2"]])
        md = r.to_markdown()
        assert "| A | B |" in md
        assert "| 1 | 2 |" in md


# ---------------------------------------------------------------------------
# CLI Smoke Tests
# ---------------------------------------------------------------------------

class TestCLIV20Commands:
    def test_experiment_create(self):
        from automation_dataset_factory.factory.cli.main import cmd_experiment
        import argparse
        ns = argparse.Namespace(action="create", name="cli_test", description="CLI test", tags=["test"], id="", db=":memory:")
        cmd_experiment(ns)
        # Should not raise

    def test_experiment_list(self):
        from automation_dataset_factory.factory.cli.main import cmd_experiment
        import argparse
        ns = argparse.Namespace(action="list", name="", description="", tags=[], id="", db=":memory:")
        cmd_experiment(ns)

    def test_experiments_list(self):
        from automation_dataset_factory.factory.cli.main import cmd_experiments
        import argparse
        ns = argparse.Namespace(db=":memory:", include_archived=False)
        cmd_experiments(ns)

    def test_register_dataset(self):
        from automation_dataset_factory.factory.cli.main import cmd_register_dataset
        import argparse
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id":"1","instruction":"test","output":"out"}\n')
            f.write('{"id":"2","instruction":"test2","output":"out2"}\n')
            tmp = f.name
        try:
            ns = argparse.Namespace(path=tmp, db=":memory:", scan=False, record_count=2, token_count=50)
            cmd_register_dataset(ns)
        finally:
            os.unlink(tmp)

    def test_register_dataset_scan(self):
        from automation_dataset_factory.factory.cli.main import cmd_register_dataset
        import argparse
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id":"1","domain":"cloud","difficulty":"INTERMEDIATE","task":"planning","instruction":"test","output":"out","metadata":{"backend":"cs","task_family":"plan","quality_score":0.9}}\n')
            tmp = f.name
        try:
            ns = argparse.Namespace(path=tmp, db=":memory:", scan=True, record_count=0, token_count=0)
            cmd_register_dataset(ns)
        finally:
            os.unlink(tmp)

    def test_models_list(self):
        from automation_dataset_factory.factory.cli.main import cmd_models
        import argparse
        import tempfile
        ns = argparse.Namespace(models_dir=tempfile.mkdtemp(), tag="", stats=False)
        cmd_models(ns)

    def test_models_stats(self):
        from automation_dataset_factory.factory.cli.main import cmd_models
        import argparse
        import tempfile
        ns = argparse.Namespace(models_dir=tempfile.mkdtemp(), tag="", stats=True)
        cmd_models(ns)

    def test_register_model(self):
        from automation_dataset_factory.factory.cli.main import cmd_register_model
        import argparse
        import tempfile
        d = tempfile.mkdtemp()
        ns = argparse.Namespace(name="cli-model", path="", run_id="", base_model="base",
                                dataset_version="v1", description="CLI model", tags=["test"],
                                metrics="", config="", models_dir=d, export=False)
        cmd_register_model(ns)

    def test_archive_restore_run(self):
        from automation_dataset_factory.factory.cli.main import cmd_archive, cmd_restore
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        run = mgr.start_run(exp["id"])
        ns = argparse.Namespace(run_id=run.id, db=":memory:")
        cmd_archive(ns)
        cmd_restore(ns)
        restored = mgr.get_run(run.id)
        assert restored is not None
        assert not restored.archived

    def test_publish(self):
        from automation_dataset_factory.factory.cli.main import cmd_publish
        import argparse
        import tempfile
        d = tempfile.mkdtemp()
        source = os.path.join(d, "source")
        os.makedirs(source, exist_ok=True)
        ns = argparse.Namespace(name="published-model", source=source, run_id="r1",
                                base_model="base", description="Pub", tags=["pub"],
                                models_dir=os.path.join(d, "models"), metrics="")
        cmd_publish(ns)

    def test_compare(self):
        from automation_dataset_factory.factory.cli.main import cmd_compare
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        run1 = mgr.start_run(exp["id"])
        mgr.finish_run(run1.id)
        run2 = mgr.start_run(exp["id"])
        mgr.finish_run(run2.id)
        ns = argparse.Namespace(run_ids=[run1.id, run2.id], db=":memory:", output="", format="markdown")
        cmd_compare(ns)

    def test_run_start_finish(self):
        from automation_dataset_factory.factory.cli.main import cmd_run
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        # Test start
        ns = argparse.Namespace(action="start", experiment_id=exp["id"], base_model="test",
                                config="", db=":memory:", run_id="")
        cmd_run(ns)
        # Get the run and test finish
        runs = mgr.list_runs(exp["id"])
        assert len(runs) >= 1
        ns = argparse.Namespace(action="finish", run_id=runs[0].id, status="completed", db=":memory:",
                                experiment_id="", metric="", loss=0.0, step=0, path="", base_model="", config="")
        cmd_run(ns)
        run = mgr.get_run(runs[0].id)
        assert run.status == RunStatus.COMPLETED

    def test_run_log_metric(self):
        from automation_dataset_factory.factory.cli.main import cmd_run
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        run = mgr.start_run(exp["id"])
        ns = argparse.Namespace(action="log-metric", run_id=run.id, metric="accuracy=0.95",
                                step=100, db=":memory:", experiment_id="", status="completed",
                                loss=0.0, path="", base_model="", config="")
        cmd_run(ns)
        r = mgr.get_run(run.id)
        assert r.metrics.get("accuracy") == 0.95

    def test_run_log_loss(self):
        from automation_dataset_factory.factory.cli.main import cmd_run
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        run = mgr.start_run(exp["id"])
        ns = argparse.Namespace(action="log-loss", run_id=run.id, loss=0.5, step=10,
                                db=":memory:", experiment_id="", status="completed",
                                metric="", path="", base_model="", config="")
        cmd_run(ns)
        r = mgr.get_run(run.id)
        assert r.loss_history[0]["loss"] == 0.5

    def test_run_log_checkpoint(self):
        from automation_dataset_factory.factory.cli.main import cmd_run
        import argparse
        mgr = ExperimentManager(db_path=":memory:")
        exp = mgr.create_experiment("test")
        run = mgr.start_run(exp["id"])
        ns = argparse.Namespace(action="log-checkpoint", run_id=run.id, path="/tmp/ckpt", step=100,
                                db=":memory:", experiment_id="", status="completed", metric="",
                                loss=0.0, base_model="", config="")
        cmd_run(ns)
        r = mgr.get_run(run.id)
        assert len(r.checkpoint_history) == 1
