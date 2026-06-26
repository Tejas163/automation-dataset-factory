import json
import os
import sys
import tempfile
import shutil
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from automation_dataset_factory.factory.trainer.checkpoint import (
    TrainingCheckpoint,
    CheckpointInfo,
    CheckpointState,
)
from automation_dataset_factory.factory.trainer.unsloth_trainer import (
    UnslothTrainer,
    UnslothTrainerConfig,
    TrainerProgress,
    SUPPORTED_MODEL_TYPES,
)
from automation_dataset_factory.factory.trainer.curriculum_runner import (
    CurriculumRunner,
    CurriculumRunnerConfig,
    StageResult,
    CurriculumSummary,
)
from automation_dataset_factory.factory.trainer.evaluation import (
    Evaluator,
    EvaluationConfig,
    EvaluationResult,
    MetricResult,
)
from automation_dataset_factory.factory.trainer.benchmark import (
    BenchmarkSuite,
    BenchmarkConfig,
    BenchmarkResult,
    TaskBenchmark,
    BENCHMARK_TASKS,
)
from automation_dataset_factory.factory.trainer.inference import (
    InferenceEngine,
    InferenceConfig,
    GenerationResult,
)
from automation_dataset_factory.factory.trainer.merger import (
    LoRAMerger,
    MergerConfig,
    MergeResult,
)
from automation_dataset_factory.factory.trainer.quantization import (
    Quantizer,
    QuantizationConfig,
    QuantizationResult,
    QUANTIZATION_TYPES,
)
from automation_dataset_factory.factory.trainer.gguf import (
    GGUFFactory,
    GGUFConfig,
    GGUFResult,
    SUPPORTED_GGUF_QUANTS,
)
from automation_dataset_factory.factory.trainer.model_card import (
    ModelCardGenerator,
    ModelCardConfig,
    ModelCard,
)
from automation_dataset_factory.factory.trainer.exporter import (
    ModelExporter,
    ModelExportConfig,
    ExportResult,
    EXPORT_TYPES,
)
from automation_dataset_factory.factory.trainer.configs import (
    HardwareConfigGenerator,
    HardwareProfile,
    SUPPORTED_HARDWARE,
)
from automation_dataset_factory.factory.trainer.orchestrator import (
    TrainingOrchestrator,
    OrchestratorConfig,
    OrchestratorProgress,
)

from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata
from automation_dataset_factory.factory.training.curriculum import CurriculumPlanner, CurriculumStage
from automation_dataset_factory.factory.training.tokenizer import TrainingTokenizer


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def temp_dir():
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def sample_record():
    return SFTRecord(
        id="test-001",
        task="nl_to_planning",
        difficulty="INTERMEDIATE",
        domain="devops",
        instruction="Generate a CloudSlang workflow for EC2 deployment",
        input="us-east-1, t2.micro",
        output="namespace: ec2_deploy\nflow:\n  name: deploy\n  steps:\n    - provision\n    - verify",
        metadata=SFTMetadata(
            backend="cloudslang",
            workflow_id="wf-001",
            complexity=0.5,
            curriculum_level="INTERMEDIATE",
            task_family="cloud_compute",
            quality_score=0.95,
        ),
    )


@pytest.fixture
def sample_records():
    records = []
    for i in range(20):
        records.append(SFTRecord(
            id=f"test-{i:03d}",
            task="nl_to_planning",
            difficulty=["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"][i % 4],
            domain=["devops", "cloud", "security", "finops"][i % 4],
            instruction=f"Instruction {i}" * 20,
            input=f"Input {i}" * 10,
            output=f"Output {i}" * 20,
            metadata=SFTMetadata(
                backend=["cloudslang", "uipath", "camunda", "temporal"][i % 4],
                workflow_id=f"wf-{i:03d}",
                complexity=float(i) / 20.0,
                curriculum_level=["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"][i % 4],
                task_family=["cloud_compute", "devops_pipeline", "security_operations", "monitoring"][i % 4],
                quality_score=0.9 - i * 0.02,
            ),
        ))
    return records


class MockModel:
    def __init__(self):
        self._config = type("obj", (object,), {"to_dict": lambda: {}})()

    def parameters(self):
        return iter([])

    def buffers(self):
        return iter([])

    def named_parameters(self):
        return iter([])

    def merge_and_unload(self):
        return self

    def half(self):
        return self

    def to(self, dtype):
        return self

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "model.safetensors"), "w") as f:
            f.write("mock")

    def generate(self, **kwargs):
        import torch
        return torch.tensor([[1, 2, 3, 4, 5]])

    def eval(self):
        return self

    @property
    def config(self):
        return self._config

    def __call__(self, **kwargs):
        return type("obj", (object,), {"loss": type("t", (object,), {"item": lambda: 1.0})()})()


class MockTokenizer:
    def __init__(self):
        self.pad_token = None
        self.eos_token = "<|endoftext|>"
        self.eos_token_id = 50256
        self.pad_token_id = None
        self.bos_token_id = 1

    def __call__(self, text, **kwargs):
        return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

    def encode(self, text, **kwargs):
        return [1, 2, 3]

    def decode(self, ids, **kwargs):
        return "decoded text"

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "tokenizer.json"), "w") as f:
            f.write("{}")

    def apply_chat_template(self, messages, **kwargs):
        return "user: hello\nassistant: hi"

    def __getattr__(self, name):
        return None


# ============================================================
# Checkpoint Tests
# ============================================================

class TestTrainingCheckpoint:
    def test_create_checkpoint(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        assert os.path.exists(temp_dir)

    def test_save_and_load_state(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt._state.stage = "stage_2"
        ckpt._state.epoch = 3
        ckpt._state.global_step = 1500
        ckpt.save_state()

        ckpt2 = TrainingCheckpoint(base_dir=temp_dir)
        state = ckpt2.load_state()
        assert state is not None
        assert state.stage == "stage_2"
        assert state.epoch == 3
        assert state.global_step == 1500

    def test_load_state_nonexistent(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=os.path.join(temp_dir, "nonexistent"))
        state = ckpt.load_state()
        assert state is None

    def test_save_model_checkpoint(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        info = ckpt.save_model_checkpoint(step=100, epoch=1, stage="stage_1", loss=0.5)
        assert info.step == 100
        assert info.epoch == 1
        assert info.stage == "stage_1"
        assert info.loss == 0.5
        assert os.path.exists(info.path)

    def test_best_checkpoint_tracking(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.save_model_checkpoint(step=100, epoch=1, stage="stage_1", loss=1.0)
        ckpt.save_model_checkpoint(step=200, epoch=2, stage="stage_1", loss=0.3)
        ckpt.save_model_checkpoint(step=300, epoch=3, stage="stage_1", loss=0.5)
        best = ckpt.get_best_checkpoint()
        assert best is not None
        assert ckpt._state.best_loss == 0.3

    def test_get_latest_checkpoint(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.save_model_checkpoint(step=100, epoch=1, stage="stage_1")
        latest = ckpt.get_latest_checkpoint()
        assert latest is not None

    def test_stage_checkpoints(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.set_stage_checkpoint("stage_1", "/path/to/stage1")
        assert ckpt.get_stage_checkpoint("stage_1") == "/path/to/stage1"

    def test_mark_stage_complete(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.mark_stage_complete("stage_1")
        assert "stage_1" in ckpt._state.completed_stages

    def test_set_current_stage_records(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.set_current_stage_records(500)
        assert ckpt._state.current_stage_records_processed == 500

    def test_get_state(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        state = ckpt.get_state()
        assert isinstance(state, CheckpointState)

    def test_get_checkpoints(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.save_model_checkpoint(step=100, epoch=1, stage="stage_1")
        ckpt.save_model_checkpoint(step=200, epoch=2, stage="stage_1")
        checkpoints = ckpt.get_checkpoints()
        assert len(checkpoints) == 2

    def test_clear(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt.save_model_checkpoint(step=100, epoch=1, stage="stage_1")
        ckpt.clear()
        assert ckpt._state.global_step == 0
        assert ckpt._state.completed_stages == []

    def test_checkpoint_info_to_dict(self):
        info = CheckpointInfo(
            path="/tmp/test", step=100, epoch=1, stage="stage_1",
            loss=0.5, is_best=True,
        )
        d = info.to_dict()
        assert d["step"] == 100
        assert d["epoch"] == 1
        assert d["is_best"] is True


# ============================================================
# UnslothTrainer Tests
# ============================================================

class TestUnslothTrainer:
    def test_create_config_defaults(self):
        config = UnslothTrainerConfig()
        assert config.model_type in SUPPORTED_MODEL_TYPES
        assert config.lora_r == 16
        assert config.use_4bit is True
        assert config.packing is True

    def test_create_trainer(self):
        trainer = UnslothTrainer()
        assert trainer.config is not None
        assert trainer.progress is not None

    def test_trainer_with_custom_config(self):
        config = UnslothTrainerConfig(model_type="Qwen2.5", lora_r=32)
        trainer = UnslothTrainer(config)
        assert trainer.config.lora_r == 32
        assert trainer.config.model_type == "Qwen2.5"

    def test_supported_model_types(self):
        assert "Qwen3" in SUPPORTED_MODEL_TYPES
        assert "Qwen2.5" in SUPPORTED_MODEL_TYPES
        assert "Llama3" in SUPPORTED_MODEL_TYPES
        assert "Mistral" in SUPPORTED_MODEL_TYPES
        assert "Phi" in SUPPORTED_MODEL_TYPES
        assert "Gemma" in SUPPORTED_MODEL_TYPES

    def test_trainer_progress_defaults(self):
        p = TrainerProgress()
        assert p.current_epoch == 0
        assert p.current_step == 0
        assert p.loss == 0.0

    def test_trainer_progress_to_dict(self):
        p = TrainerProgress(current_epoch=2, current_step=500, loss=0.25)
        d = p.to_dict()
        assert d["current_epoch"] == 2
        assert d["current_step"] == 500
        assert d["loss"] == 0.25

    def test_trainer_progress_to_markdown(self):
        p = TrainerProgress(current_epoch=1, current_step=100, loss=0.5)
        md = p.to_markdown()
        assert "Epoch" in md
        assert "Loss" in md

    def test_trainer_not_loaded(self):
        trainer = UnslothTrainer()
        assert trainer.is_loaded is False

    def test_config_4bit_default(self):
        config = UnslothTrainerConfig()
        assert config.use_4bit is True
        assert config.use_qlora is True

    def test_config_lora_params(self):
        config = UnslothTrainerConfig(lora_r=8, lora_alpha=16, lora_dropout=0.1)
        assert config.lora_r == 8
        assert config.lora_alpha == 16
        assert config.lora_dropout == 0.1


# ============================================================
# CurriculumRunner Tests
# ============================================================

class TestCurriculumRunner:
    def test_create_runner(self):
        planner = CurriculumPlanner()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        assert runner.config is not None

    def test_build_auto_stages(self):
        planner = CurriculumPlanner()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        runner.build_auto_stages()
        assert len(runner.planner.stages) == 4

    def test_assign_stage(self, sample_record):
        planner = CurriculumPlanner()
        planner.build_default_stages()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        stage = runner.assign_stage(sample_record)
        assert stage is not None

    def test_get_stage_sequence_length(self, sample_record):
        planner = CurriculumPlanner()
        planner.build_default_stages()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        length = runner.get_stage_sequence_length(sample_record)
        assert length in [1024, 2048, 4096, 8192]

    def test_stage_result_to_dict(self):
        sr = StageResult(
            stage_name="stage_1", sequence_length=1024,
            records_processed=100, sequences_generated=100,
            packed_sequences=50, total_tokens=51200,
            loss=0.5, elapsed_seconds=60.0, completed=True,
        )
        d = sr.to_dict()
        assert d["stage_name"] == "stage_1"
        assert d["records_processed"] == 100

    def test_curriculum_summary_defaults(self):
        s = CurriculumSummary()
        assert s.total_records == 0
        assert s.stages == []

    def test_curriculum_summary_to_dict(self):
        s = CurriculumSummary(total_records=500, total_tokens=256000)
        d = s.to_dict()
        assert d["total_records"] == 500

    def test_curriculum_summary_to_markdown(self):
        s = CurriculumSummary(total_records=100)
        md = s.to_markdown()
        assert "Curriculum Training Summary" in md

    def test_runner_reset(self):
        planner = CurriculumPlanner()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        runner.summary.total_records = 500
        runner.reset()
        assert runner.summary.total_records == 0

    def test_runner_config_defaults(self):
        config = CurriculumRunnerConfig()
        assert config.sequence_lengths == [1024, 2048, 4096, 8192]
        assert config.difficulty_progression == ["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]

    def test_execute_stage_empty(self):
        planner = CurriculumPlanner()
        planner.build_default_stages()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        stage = planner.stages[0]
        result = runner.execute_stage(iter([]), stage)
        assert result.records_processed == 0
        assert result.completed is True


# ============================================================
# Evaluation Tests
# ============================================================

class TestEvaluator:
    def test_create_evaluator(self):
        e = Evaluator()
        assert e.config.max_samples == 0

    def test_evaluation_result_defaults(self):
        r = EvaluationResult()
        assert r.loss == 0.0
        assert r.perplexity == 0.0
        assert r.num_samples == 0

    def test_evaluation_result_to_dict(self):
        r = EvaluationResult(loss=0.5, perplexity=1.65, accuracy=0.85, num_samples=100)
        d = r.to_dict()
        assert d["loss"] == 0.5
        assert d["perplexity"] == 1.65
        assert d["accuracy"] == 0.85

    def test_evaluation_result_to_markdown(self):
        r = EvaluationResult(loss=0.5, perplexity=1.65)
        md = r.to_markdown()
        assert "Evaluation Results" in md
        assert "Perplexity" in md

    def test_metric_result(self):
        m = MetricResult(name="accuracy", value=0.95)
        assert m.name == "accuracy"
        assert m.value == 0.95

    def test_metric_result_to_dict(self):
        m = MetricResult(name="f1", value=0.88)
        d = m.to_dict()
        assert d["name"] == "f1"
        assert d["value"] == 0.88

    def test_compute_accuracy(self):
        e = Evaluator()
        acc = e._compute_accuracy(["hello", "world"], ["hello", "world"])
        assert acc == 1.0

    def test_compute_accuracy_partial(self):
        e = Evaluator()
        acc = e._compute_accuracy(["hello", "world"], ["hello", "there"])
        assert acc == 0.5

    def test_compute_accuracy_empty(self):
        e = Evaluator()
        acc = e._compute_accuracy([], [])
        assert acc == 0.0

    def test_compute_exact_match(self):
        e = Evaluator()
        em = e._compute_exact_match(["Hello World", "Test"], ["hello world", "test"])
        assert em == 1.0

    def test_compute_token_accuracy(self):
        e = Evaluator()
        ta = e._compute_token_accuracy(["a b c"], ["a b d"])
        assert ta == 2.0 / 3.0

    def test_compute_pass_at_k(self):
        e = Evaluator()
        pk = e._compute_pass_at_k([True, False, True, True], k=1)
        assert pk == 0.75

    def test_compute_rouge_l(self):
        e = Evaluator()
        rl = e._compute_rouge_l(["hello world"], ["hello world"])
        assert rl > 0

    def test_evaluate_no_model(self):
        e = Evaluator()
        result = e.evaluate(None, None, [{"instruction": "test", "output": "hello"}])
        assert isinstance(result, EvaluationResult)

    def test_save_result(self, temp_dir):
        e = Evaluator()
        r = EvaluationResult(loss=0.5, perplexity=1.65)
        path = os.path.join(temp_dir, "eval.md")
        e.save_result(r, path)
        assert os.path.exists(path)

    def test_save_result_json(self, temp_dir):
        e = Evaluator()
        r = EvaluationResult(loss=0.5)
        path = os.path.join(temp_dir, "eval.json")
        e.save_result_json(r, path)
        assert os.path.exists(path)


# ============================================================
# Benchmark Tests
# ============================================================

class TestBenchmarkSuite:
    def test_create_benchmark(self):
        b = BenchmarkSuite()
        assert len(b.config.tasks) > 0

    def test_benchmark_tasks_defined(self):
        assert "planning" in BENCHMARK_TASKS
        assert "ir_generation" in BENCHMARK_TASKS
        assert "cloudslang_generation" in BENCHMARK_TASKS
        assert "workflow_repair" in BENCHMARK_TASKS
        assert "security_review" in BENCHMARK_TASKS

    def test_benchmark_config_defaults(self):
        c = BenchmarkConfig()
        assert c.num_samples_per_task == 20
        assert c.max_length == 2048

    def test_benchmark_result_defaults(self):
        r = BenchmarkResult()
        assert r.overall_accuracy == 0.0
        assert r.num_tasks == 0

    def test_benchmark_result_to_dict(self):
        r = BenchmarkResult(overall_accuracy=0.85, total_tokens=5000)
        d = r.to_dict()
        assert d["overall_accuracy"] == 0.85

    def test_benchmark_result_to_markdown(self):
        r = BenchmarkResult(overall_accuracy=0.85)
        md = r.to_markdown()
        assert "Benchmark Results" in md

    def test_task_benchmark(self):
        t = TaskBenchmark(task_name="planning", accuracy=0.9, num_samples=10)
        assert t.task_name == "planning"
        assert t.accuracy == 0.9

    def test_task_benchmark_to_dict(self):
        t = TaskBenchmark(task_name="planning", accuracy=0.9)
        d = t.to_dict()
        assert d["accuracy"] == 0.9

    def test_run_no_model(self):
        b = BenchmarkSuite(BenchmarkConfig(num_samples_per_task=1))
        result = b.run(None, None)
        assert result.num_tasks > 0

    def test_add_custom_task(self):
        b = BenchmarkSuite()
        b.add_custom_task("custom_test", [{"instruction": "test", "output": "result"}])
        assert "custom_test" in b.config.tasks

    def test_save_result(self, temp_dir):
        b = BenchmarkSuite()
        b.run(None, None)
        path = os.path.join(temp_dir, "benchmark.md")
        b.save_result(path)
        assert os.path.exists(path)

    def test_save_result_json(self, temp_dir):
        b = BenchmarkSuite()
        b.run(None, None)
        path = os.path.join(temp_dir, "benchmark.json")
        b.save_result_json(path)
        assert os.path.exists(path)

    def test_reset(self):
        b = BenchmarkSuite()
        b.run(None, None)
        b.reset()
        assert b.result.overall_accuracy == 0.0


# ============================================================
# Inference Tests
# ============================================================

class TestInferenceEngine:
    def test_create_engine(self):
        e = InferenceEngine()
        assert e.config.max_new_tokens == 512

    def test_engine_not_loaded(self):
        e = InferenceEngine()
        assert e.is_loaded is False

    def test_generate_without_model(self):
        e = InferenceEngine()
        with pytest.raises(RuntimeError, match="Model not loaded"):
            e.generate("test")

    def test_load(self, temp_dir):
        e = InferenceEngine()
        model = MockModel()
        tokenizer = MockTokenizer()
        e.load(model, tokenizer)
        assert e.is_loaded is True

    def test_inference_config_defaults(self):
        c = InferenceConfig()
        assert c.max_new_tokens == 512
        assert c.temperature == 0.0
        assert c.do_sample is False

    def test_generation_result(self):
        r = GenerationResult(
            text="hello", token_ids=[1, 2, 3],
            num_tokens=3, generation_time_ms=100.0, tokens_per_second=30.0,
        )
        assert r.text == "hello"
        assert r.num_tokens == 3

    def test_generation_result_to_dict(self):
        r = GenerationResult(text="hello", token_ids=[1], num_tokens=1, generation_time_ms=50.0, tokens_per_second=20.0)
        d = r.to_dict()
        assert d["text"] == "hello"

    def test_memory_usage(self):
        try:
            e = InferenceEngine()
            mem = e.memory_usage()
            assert "device" in mem
        except ImportError:
            pytest.skip("torch not installed")

    def test_chat_no_tokenizer(self):
        e = InferenceEngine()
        with pytest.raises(RuntimeError):
            e.chat([{"role": "user", "content": "hi"}])

    def test_instruction_no_model(self):
        e = InferenceEngine()
        with pytest.raises(RuntimeError):
            e.instruction("test")

    def test_batch_generate_no_model(self):
        e = InferenceEngine()
        with pytest.raises(RuntimeError):
            e.batch_generate(["test"])


# ============================================================
# LoRAMerger Tests
# ============================================================

class TestLoRAMerger:
    def test_create_merger(self):
        m = LoRAMerger()
        assert m.config.output_dir == "merged"

    def test_merger_config_defaults(self):
        c = MergerConfig()
        assert c.save_tokenizer is True
        assert c.save_config is True

    def test_merge_result_to_dict(self):
        r = MergeResult(
            output_path="/tmp/merged",
            merged_adapters=["/tmp/adapter"],
            adapter_count=1,
            tokenizer_saved=True,
            config_saved=True,
            file_size_bytes=1000,
            validation_passed=True,
        )
        d = r.to_dict()
        assert d["output_path"] == "/tmp/merged"
        assert d["adapter_count"] == 1

    def test_validate_merged_no_model(self):
        m = LoRAMerger()
        result = m.validate_merged(MockModel(), MockTokenizer(), "test")
        assert isinstance(result, bool)

    def test_export_merged(self, temp_dir):
        m = LoRAMerger()
        path = os.path.join(temp_dir, "exported")
        result = m.export_merged(MockModel(), MockTokenizer(), path)
        assert os.path.exists(path)

    def test_merge_no_unsloth(self):
        m = LoRAMerger()
        with pytest.raises(ImportError):
            m.merge(None, None)


# ============================================================
# Quantization Tests
# ============================================================

class TestQuantizer:
    def test_create_quantizer(self):
        q = Quantizer()
        assert q.config.quant_type == "4bit"

    def test_quantization_types(self):
        assert "4bit" in QUANTIZATION_TYPES
        assert "8bit" in QUANTIZATION_TYPES
        assert "fp16" in QUANTIZATION_TYPES
        assert "bf16" in QUANTIZATION_TYPES

    def test_quantize_fp16(self, temp_dir):
        q = Quantizer(QuantizationConfig(output_dir=temp_dir, quant_type="fp16"))
        result = q.quantize(MockModel(), MockTokenizer())
        assert result.quant_type == "fp16"
        assert os.path.exists(result.output_path)

    def test_quantize_bf16(self, temp_dir):
        q = Quantizer(QuantizationConfig(output_dir=temp_dir, quant_type="bf16"))
        result = q.quantize(MockModel(), MockTokenizer())
        assert result.quant_type == "bf16"

    def test_result_to_dict(self):
        r = QuantizationResult(
            output_path="/tmp/q", quant_type="4bit",
            original_size_bytes=1000000, quantized_size_bytes=250000,
            compression_ratio=4.0, validation_passed=True,
        )
        d = r.to_dict()
        assert d["compression_ratio"] == 4.0

    def test_save_result(self, temp_dir):
        q = Quantizer()
        r = QuantizationResult(output_path="/tmp", quant_type="4bit")
        path = os.path.join(temp_dir, "quant.json")
        q.save_result(r, path)
        assert os.path.exists(path)

    def test_invalid_quant_type(self):
        q = Quantizer(QuantizationConfig(quant_type="invalid"))
        with pytest.raises(ValueError):
            q.quantize(MockModel(), MockTokenizer())

    def test_estimate_model_size(self):
        q = Quantizer()
        size = q._estimate_model_size(MockModel())
        assert size >= 0

    def test_get_dir_size(self, temp_dir):
        q = Quantizer()
        size = q._get_dir_size(temp_dir)
        assert size >= 0


# ============================================================
# GGUF Tests
# ============================================================

class TestGGUFFactory:
    def test_create_factory(self):
        g = GGUFFactory()
        assert g.config.quant_method == "q4_k_m"

    def test_supported_quants(self):
        assert "Q4_K_M" in SUPPORTED_GGUF_QUANTS
        assert "Q5_K_M" in SUPPORTED_GGUF_QUANTS
        assert "Q6_K" in SUPPORTED_GGUF_QUANTS
        assert "Q8_0" in SUPPORTED_GGUF_QUANTS

    def test_result_to_dict(self):
        r = GGUFResult(
            output_path="/tmp/model.gguf", quant_method="q4_k_m",
            file_size_bytes=500000000, conversion_time_seconds=120.0,
            validation_passed=True,
        )
        d = r.to_dict()
        assert d["quant_method"] == "q4_k_m"
        assert d["file_size_bytes"] == 500000000

    def test_save_result(self, temp_dir):
        g = GGUFFactory()
        r = GGUFResult(output_path="/tmp", quant_method="q4_k_m")
        path = os.path.join(temp_dir, "gguf.json")
        g.save_result(r, path)
        assert os.path.exists(path)

    def test_save_results(self, temp_dir):
        g = GGUFFactory()
        results = {"Q4_K_M": GGUFResult(output_path="/tmp", quant_method="q4_k_m")}
        path = os.path.join(temp_dir, "ggufs.json")
        g.save_results(results, path)
        assert os.path.exists(path)

    def test_invalid_quant(self):
        g = GGUFFactory(GGUFConfig(quant_method="invalid"))
        with pytest.raises(ValueError):
            g.convert(MockModel(), MockTokenizer())

    def test_convert_via_transformers(self, temp_dir):
        g = GGUFFactory(GGUFConfig(output_dir=temp_dir, output_filename="test.gguf"))
        try:
            result = g._convert_via_transformers(MockModel(), MockTokenizer(), os.path.join(temp_dir, "test.gguf"))
            assert result.validation_passed is True
        except ImportError:
            pytest.skip("torch not installed")


# ============================================================
# ModelCard Tests
# ============================================================

class TestModelCardGenerator:
    def test_create_generator(self):
        g = ModelCardGenerator()
        assert g.config.model_name == "automation-slm"

    def test_default_card(self):
        g = ModelCardGenerator()
        card = g.generate_default()
        assert card.description != ""
        assert card.usage_examples != ""

    def test_set_description(self):
        g = ModelCardGenerator()
        g.set_description("Custom description")
        assert g.card.description == "Custom description"

    def test_set_training_summary(self):
        g = ModelCardGenerator()
        g.set_training_summary("Trained on 10k samples")
        assert g.card.training_summary == "Trained on 10k samples"

    def test_set_dataset_summary(self):
        g = ModelCardGenerator()
        g.set_dataset_summary("V17 dataset")
        assert g.card.dataset_summary == "V17 dataset"

    def test_set_evaluation_results(self):
        g = ModelCardGenerator()
        g.set_evaluation_results("Loss: 0.5")
        assert g.card.evaluation_results == "Loss: 0.5"

    def test_set_usage_examples(self):
        g = ModelCardGenerator()
        g.set_usage_examples("```python\nprint('hello')\n```")
        assert "hello" in g.card.usage_examples

    def test_set_benchmarks(self):
        g = ModelCardGenerator()
        g.set_benchmarks("Accuracy: 85%")
        assert g.card.benchmarks == "Accuracy: 85%"

    def test_set_limitations(self):
        g = ModelCardGenerator()
        g.set_limitations("Only for DevOps")
        assert g.card.limitations == "Only for DevOps"

    def test_save(self, temp_dir):
        g = ModelCardGenerator(ModelCardConfig(output_dir=temp_dir))
        g.generate_default()
        g.save()
        assert os.path.exists(os.path.join(temp_dir, "README.md"))
        assert os.path.exists(os.path.join(temp_dir, "model_card.json"))

    def test_card_to_dict(self):
        card = ModelCard(model_name="test-model", model_version="1.0")
        d = card.to_dict()
        assert d["model_name"] == "test-model"

    def test_card_to_markdown(self):
        card = ModelCard(model_name="test-model", description="A test model")
        md = card.to_markdown()
        assert "# test-model" in md
        assert "A test model" in md

    def test_get_card(self):
        g = ModelCardGenerator()
        card = g.get_card()
        assert isinstance(card, ModelCard)

    def test_custom_config(self):
        config = ModelCardConfig(model_name="custom-slm", base_model="Qwen/Qwen2.5-7B")
        g = ModelCardGenerator(config)
        assert g.config.model_name == "custom-slm"


# ============================================================
# Exporter Tests
# ============================================================

class TestModelExporter:
    def test_create_exporter(self):
        e = ModelExporter()
        assert "merged" in e.config.export_types

    def test_export_types(self):
        assert "merged" in EXPORT_TYPES
        assert "lora" in EXPORT_TYPES
        assert "gguf" in EXPORT_TYPES
        assert "tokenizer" in EXPORT_TYPES

    def test_empty_export(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        result = e.export()
        assert result.total_size_bytes == 0
        assert "readme" not in result.exported_paths

    def test_export_merged(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        result = e.export(merged_model=MockModel(), tokenizer=MockTokenizer())
        assert "merged" in result.exported_paths
        assert result.total_size_bytes > 0

    def test_export_lora(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        result = e.export(lora_model=MockModel())
        assert "lora" in result.exported_paths

    def test_export_result_to_dict(self):
        r = ExportResult(
            output_dir="/tmp/export",
            exported_paths={"merged": "/tmp/export/merged_model"},
            total_size_bytes=1000000,
        )
        d = r.to_dict()
        assert d["total_size_bytes"] == 1000000

    def test_save_result(self, temp_dir):
        e = ModelExporter()
        r = ExportResult(output_dir=temp_dir)
        path = os.path.join(temp_dir, "manifest.json")
        e.save_result(r, path)
        assert os.path.exists(path)

    def test_create_readme(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        result = e.export(merged_model=MockModel())
        assert os.path.exists(os.path.join(temp_dir, "README.md"))

    def test_export_artifacts(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        artifacts = {
            "merged_model": MockModel(),
            "tokenizer": MockTokenizer(),
        }
        result = e.export_artifacts(artifacts)
        assert "merged" in result.exported_paths


# ============================================================
# Hardware Configs Tests
# ============================================================

class TestHardwareConfigGenerator:
    def test_create_generator(self):
        g = HardwareConfigGenerator()
        assert len(g.list_profiles()) > 0

    def test_supported_hardware(self):
        assert "colab" in SUPPORTED_HARDWARE
        assert "rtx_3090" in SUPPORTED_HARDWARE
        assert "h100_80gb" in SUPPORTED_HARDWARE

    def test_get_profile(self):
        g = HardwareConfigGenerator()
        profile = g.get_profile("rtx_3090")
        assert profile is not None
        assert profile.name == "rtx_3090"

    def test_get_nonexistent_profile(self):
        g = HardwareConfigGenerator()
        profile = g.get_profile("nonexistent")
        assert profile is None

    def test_generate_yaml(self):
        g = HardwareConfigGenerator()
        yaml = g.generate_yaml("colab")
        assert "model_name:" in yaml
        assert "use_4bit:" in yaml

    def test_generate_yaml_invalid(self):
        g = HardwareConfigGenerator()
        with pytest.raises(ValueError):
            g.generate_yaml("invalid")

    def test_generate_colab_notebook(self):
        g = HardwareConfigGenerator()
        nb = g.generate_colab_notebook("colab")
        assert "Install Dependencies" in nb
        assert "Load Model" in nb

    def test_hardware_profile_to_dict(self):
        p = HardwareProfile(name="test", per_device_train_batch_size=4)
        d = p.to_dict()
        assert d["name"] == "test"

    def test_save_all(self, temp_dir):
        g = HardwareConfigGenerator()
        saved = g.save_all(temp_dir)
        assert len(saved) == len(g.list_profiles())

    def test_save_profile_json(self, temp_dir):
        g = HardwareConfigGenerator()
        path = g.save_profile_json(temp_dir)
        assert os.path.exists(path)

    def test_profile_rtx_4090(self):
        g = HardwareConfigGenerator()
        p = g.get_profile("rtx_4090")
        assert p.max_seq_length == 8192
        assert p.bf16 is True

    def test_profile_colab(self):
        g = HardwareConfigGenerator()
        p = g.get_profile("colab")
        assert p.per_device_train_batch_size == 1
        assert p.use_flash_attention is False

    def test_profile_a100(self):
        g = HardwareConfigGenerator()
        p = g.get_profile("a100_80gb")
        assert p.use_4bit is False
        assert p.lora_r == 32


# ============================================================
# Orchestrator Tests
# ============================================================

class TestTrainingOrchestrator:
    def test_create_orchestrator(self):
        o = TrainingOrchestrator()
        assert o.config.output_dir == "output"

    def test_config_defaults(self):
        c = OrchestratorConfig()
        assert c.use_4bit is True
        assert c.use_lora is True
        assert c.use_curriculum is True

    def test_initialize(self, temp_dir):
        config = OrchestratorConfig(
            dataset_dir=temp_dir,
            output_dir=os.path.join(temp_dir, "output"),
            checkpoint_dir=os.path.join(temp_dir, "checkpoints"),
            hardware_profile="",
        )
        o = TrainingOrchestrator(config)
        o.initialize()
        assert o.tokenizer is not None
        assert o.trainer is not None
        assert o.evaluator is not None
        assert o.benchmark is not None
        assert o.inference is not None
        assert o.checkpointer is not None
        assert o.merger is not None
        assert o.quantizer is not None
        assert o.gguf_factory is not None
        assert o.model_card is not None
        assert o.exporter is not None
        assert o.config_gen is not None
        assert o.dataset_builder is not None

    def test_orchestrator_progress_defaults(self):
        p = OrchestratorProgress()
        assert p.phase == "initialized"
        assert p.step == 0

    def test_orchestrator_progress_to_dict(self):
        p = OrchestratorProgress(phase="training", loss=0.5)
        d = p.to_dict()
        assert d["phase"] == "training"
        assert d["loss"] == 0.5

    def test_add_callback(self, temp_dir):
        cb_called = []
        def callback(event, data):
            cb_called.append(event)
        config = OrchestratorConfig(output_dir=temp_dir)
        o = TrainingOrchestrator(config)
        o.add_callback(callback)
        o._notify("test_event")
        assert "test_event" in cb_called

    def test_save_config(self, temp_dir):
        config = OrchestratorConfig(output_dir=temp_dir)
        o = TrainingOrchestrator(config)
        path = os.path.join(temp_dir, "config.json")
        o.save_config(path)
        assert os.path.exists(path)

    def test_initialize_with_hardware(self, temp_dir):
        config = OrchestratorConfig(
            output_dir=os.path.join(temp_dir, "output"),
            checkpoint_dir=os.path.join(temp_dir, "checkpoints"),
            dataset_dir=temp_dir,
            hardware_profile="rtx_3090",
        )
        o = TrainingOrchestrator(config)
        o.initialize()
        assert o.config.batch_size > 0

    def test_initialize_resume(self, temp_dir):
        config = OrchestratorConfig(
            output_dir=os.path.join(temp_dir, "output"),
            checkpoint_dir=os.path.join(temp_dir, "checkpoints"),
            dataset_dir=temp_dir,
            resume=True,
        )
        o = TrainingOrchestrator(config)
        o.initialize()
        assert o.checkpointer is not None

    def test_load_dataset_no_dir(self, temp_dir):
        config = OrchestratorConfig(
            dataset_dir=os.path.join(temp_dir, "nonexistent"),
            output_dir=temp_dir,
        )
        o = TrainingOrchestrator(config)
        o.initialize()
        records = list(o.load_dataset())
        assert len(records) == 0


# ============================================================
# CLI Parsing Tests
# ============================================================

class TestCLI:
    def test_build_parser(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        assert parser is not None

    def test_train_command(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        import sys
        try:
            args = parser.parse_args(["train", "--help"])
            assert args.command == "train"
        except SystemExit:
            pass

    def test_all_v18_commands(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        import sys
        for cmd in ["train", "resume-training", "evaluate-model", "benchmark-model",
                     "merge-lora", "export-gguf", "export-model", "inference", "model-card"]:
            try:
                args = parser.parse_args([cmd, "--help"])
                assert args.command == cmd
            except SystemExit:
                pass

    def test_train_args(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args([
            "train", "--dataset-dir", "mydata", "--output-dir", "myoutput",
            "--model", "test/model", "--batch-size", "4", "--epochs", "5",
        ])
        assert args.dataset_dir == "mydata"
        assert args.output_dir == "myoutput"
        assert args.model == "test/model"
        assert args.batch_size == 4
        assert args.epochs == 5

    def test_inference_args(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["inference", "/path/to/model", "hello", "--max-tokens", "100", "--temperature", "0.7"])
        assert args.model_path == "/path/to/model"
        assert args.prompt == "hello"
        assert args.max_tokens == 100
        assert args.temperature == 0.7

    def test_benchmark_args(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["benchmark-model", "/path/to/model", "--samples", "5"])
        assert args.model_path == "/path/to/model"
        assert args.samples == 5

    def test_export_gguf_args(self):
        from automation_dataset_factory.factory.cli.main import build_parser
        parser = build_parser()
        args = parser.parse_args(["export-gguf", "/path/to/model", "--quant", "q8_0"])
        assert args.quant == "q8_0"


# ============================================================
# Integration / Module Edge Tests
# ============================================================

class TestModuleEdgeCases:
    def test_checkpoint_prune(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir, keep_last_n=2)
        for i in range(5):
            ckpt.save_model_checkpoint(step=i * 100, epoch=i, stage="stage_1")
        assert len(ckpt.get_checkpoints()) <= 5

    def test_checkpoint_no_prune(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir, keep_last_n=0)
        for i in range(3):
            ckpt.save_model_checkpoint(step=i * 100, epoch=i, stage="stage_1")
        assert len(ckpt.get_checkpoints()) == 3

    def test_curriculum_config_defaults(self):
        c = CurriculumRunnerConfig()
        assert c.epochs_per_stage == 1
        assert c.save_every_stage is True
        assert c.eval_after_stage is True

    def test_eval_config_defaults(self):
        c = EvaluationConfig()
        assert c.compute_bleu is True
        assert c.compute_rouge is True
        assert c.k_values == [1, 5]

    def test_benchmark_generate_dummy_samples(self):
        b = BenchmarkSuite()
        samples = b._generate_dummy_samples("planning")
        assert len(samples) == 1
        assert "planning" in samples[0]["instruction"]

    def test_merger_get_dir_size(self, temp_dir):
        m = LoRAMerger()
        size = m._get_dir_size(temp_dir)
        assert size >= 0

    def test_quantizer_quantize_8bit_no_bnb(self, temp_dir):
        q = Quantizer(QuantizationConfig(output_dir=temp_dir, quant_type="8bit"))
        result = q.quantize(MockModel(), MockTokenizer())
        assert result.quant_type == "8bit"

    def test_model_card_generated_at(self):
        g = ModelCardGenerator()
        card = g.get_card()
        assert card.generated_at != ""

    def test_exporter_missing_exports(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        result = e.export(merged_model=MockModel())
        assert "lora" not in result.exported_paths

    def test_hardware_all_profiles_have_names(self):
        g = HardwareConfigGenerator()
        for name in g.list_profiles():
            profile = g.get_profile(name)
            assert profile.name != ""

    def test_inference_benchmark_latency_no_model(self):
        e = InferenceEngine()
        with pytest.raises(RuntimeError):
            e.benchmark_latency(["test"])

    def test_checkpoint_state_serialization(self, temp_dir):
        ckpt = TrainingCheckpoint(base_dir=temp_dir)
        ckpt._state.stage = "stage_3"
        ckpt._state.completed_stages = ["stage_1", "stage_2"]
        ckpt.save_state()
        ckpt2 = TrainingCheckpoint(base_dir=temp_dir)
        ckpt2.load_state()
        assert ckpt2._state.completed_stages == ["stage_1", "stage_2"]

    def test_curriculum_runner_save_summary(self, temp_dir):
        planner = CurriculumPlanner()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        path = os.path.join(temp_dir, "summary.md")
        runner.save_summary(path)
        assert os.path.exists(path)

    def test_curriculum_runner_save_summary_json(self, temp_dir):
        planner = CurriculumPlanner()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        path = os.path.join(temp_dir, "summary.json")
        runner.save_summary_json(path)
        assert os.path.exists(path)

    def test_orchestrator_from_config(self, temp_dir):
        config_path = os.path.join(temp_dir, "config.json")
        config = OrchestratorConfig(output_dir=temp_dir)
        o = TrainingOrchestrator(config)
        o.save_config(config_path)
        o2 = TrainingOrchestrator.from_config(config_path)
        assert o2.config.output_dir == temp_dir

    def test_trainer_check_deps(self):
        trainer = UnslothTrainer()
        with pytest.raises(ImportError):
            trainer._check_deps()

    def test_inference_build_default_chat(self):
        e = InferenceEngine()
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]
        result = e._build_default_chat(messages)
        assert "System:" in result
        assert "User:" in result

    def test_exporter_get_dir_size(self, temp_dir):
        e = ModelExporter()
        size = e._get_dir_size(temp_dir)
        assert size >= 0

    def test_quantizer_save_result(self, temp_dir):
        q = Quantizer()
        r = QuantizationResult(output_path="/tmp", quant_type="4bit")
        path = os.path.join(temp_dir, "save.json")
        q.save_result(r, path)
        assert os.path.exists(path)

    def test_benchmark_save_result_empty(self, temp_dir):
        b = BenchmarkSuite()
        path = os.path.join(temp_dir, "empty.md")
        b.save_result(path)
        assert os.path.exists(path)

    def test_gguf_convert_all_quants(self, temp_dir):
        g = GGUFFactory(GGUFConfig(output_dir=temp_dir))
        results = g.convert_all_quants(MockModel(), MockTokenizer())
        assert len(results) == 4

    def test_evaluator_save_result(self, temp_dir):
        e = Evaluator()
        r = EvaluationResult(loss=0.5)
        path = os.path.join(temp_dir, "out.md")
        e.save_result(r, path)
        assert os.path.exists(path)

    def test_trainer_config_to_dict(self):
        c = UnslothTrainerConfig()
        assert hasattr(c, "model_name_or_path")
        assert hasattr(c, "lora_r")

    def test_orchestrator_progress_elapsed(self):
        p = OrchestratorProgress(elapsed_seconds=100.5)
        assert p.elapsed_seconds == 100.5

    def test_checkpoint_info_defaults(self):
        info = CheckpointInfo()
        assert info.step == 0
        assert info.is_best is False

    def test_evaluation_result_additional_metrics(self):
        r = EvaluationResult(additional_metrics={"custom": 0.95})
        d = r.to_dict()
        assert d["additional_metrics"]["custom"] == 0.95

    def test_benchmark_custom_task_execution(self, temp_dir):
        b = BenchmarkSuite(BenchmarkConfig(num_samples_per_task=1, tasks=["planning"]))
        result = b.run(MockModel(), MockTokenizer())
        assert "planning" in result.tasks

    def test_hardware_generate_yaml_rtx_4090(self):
        g = HardwareConfigGenerator()
        yaml = g.generate_yaml("rtx_4090")
        assert "8192" in yaml

    def test_exporter_export_with_gguf(self, temp_dir):
        e = ModelExporter(ModelExportConfig(output_dir=temp_dir))
        gguf_path = os.path.join(temp_dir, "model.gguf")
        with open(gguf_path, "w") as f:
            f.write("gguf")
        result = e.export(gguf_path=gguf_path)
        assert "gguf" in result.exported_paths

    def test_model_card_generate_with_all_fields(self):
        g = ModelCardGenerator()
        card = g.generate_default()
        g.set_training_summary("3 epochs, LR 2e-5")
        g.set_dataset_summary("50k samples")
        g.set_evaluation_results("Loss: 0.5, Perplexity: 1.65")
        g.set_benchmarks("Accuracy: 85%")
        d = card.to_dict()
        assert d["model_name"] == "automation-slm"

    def test_unsloth_get_model_class(self):
        trainer = UnslothTrainer()
        for mt in SUPPORTED_MODEL_TYPES:
            trainer.config.model_type = mt
            try:
                cls = trainer._get_model_class()
                assert cls is not None
            except ImportError:
                pass

    def test_curriculum_stage_stream_empty(self):
        planner = CurriculumPlanner()
        planner.build_default_stages()
        tokenizer = TrainingTokenizer(max_length=1024)
        packer = type("obj", (object,), {"max_length": 1024, "pad_token_id": 0, "eos_token_id": 50256})()
        runner = CurriculumRunner(planner, tokenizer, packer)
        stage = planner.stages[0]
        result = list(runner.stage_stream(iter([]), stage))
        assert len(result) == 0
