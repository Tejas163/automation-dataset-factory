import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Callable

from ..training.tokenizer import TrainingTokenizer
from ..training.curriculum import CurriculumPlanner, CurriculumStage
from ..training.sequence_builder import SequenceBuilder, TrainingSequence
from ..training.packing import SequencePacker, PackedSequence
from ..training.dataset_builder import DatasetBuilder, DatasetBuilderConfig
from ..training.validation import TrainingValidator
from ..training.statistics import TrainingStatistics
from ..ir.models import SFTRecord

from .unsloth_trainer import UnslothTrainer, UnslothTrainerConfig, TrainerProgress
from .curriculum_runner import CurriculumRunner, CurriculumRunnerConfig, CurriculumSummary, StageResult
from .evaluation import Evaluator, EvaluationConfig, EvaluationResult
from .benchmark import BenchmarkSuite, BenchmarkConfig, BenchmarkResult
from .inference import InferenceEngine, InferenceConfig
from .checkpoint import TrainingCheckpoint, CheckpointState, CheckpointInfo
from .merger import LoRAMerger, MergerConfig, MergeResult
from .quantization import Quantizer, QuantizationConfig, QuantizationResult
from .gguf import GGUFFactory, GGUFConfig, GGUFResult
from .model_card import ModelCardGenerator, ModelCardConfig, ModelCard
from .exporter import ModelExporter, ModelExportConfig
from .configs import HardwareConfigGenerator


@dataclass
class OrchestratorConfig:
    """Configuration for the TrainingOrchestrator pipeline."""
    dataset_dir: str = "dataset"
    output_dir: str = "output"
    checkpoint_dir: str = "checkpoints/trainer"
    model_name_or_path: str = "unsloth/Qwen2.5-7B-bnb-4bit"
    model_type: str = "Qwen2.5"
    max_seq_length: int = 8192
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    use_4bit: bool = True
    use_lora: bool = True
    use_flash_attention: bool = True
    use_curriculum: bool = True
    lora_r: int = 16
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    sequence_format: str = "chat"
    validate: bool = True
    deduplicate: bool = True
    hardware_profile: str = ""
    export_merged: bool = True
    export_lora: bool = True
    export_gguf: bool = True
    export_model_card: bool = True
    run_evaluation: bool = True
    run_benchmark: bool = True
    resume: bool = False


@dataclass
class OrchestratorProgress:
    """Tracks the current progress of the training pipeline."""

    phase: str = "initialized"
    stage: str = ""
    epoch: int = 0
    step: int = 0
    records_processed: int = 0
    loss: float = 0.0
    accuracy: float = 0.0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert progress state to a serializable dictionary."""
        return {
            "phase": self.phase,
            "stage": self.stage,
            "epoch": self.epoch,
            "step": self.step,
            "records_processed": self.records_processed,
            "loss": round(self.loss, 4),
            "accuracy": round(self.accuracy, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


class TrainingOrchestrator:
    """Orchestrates the full training pipeline.

    Manages model loading, dataset building, curriculum training, evaluation,
    benchmarking, merging, quantization, GGUF export, model card generation,
    and final export of all artifacts.
    """

    def __init__(self, config: Optional[OrchestratorConfig] = None):
        """Initialize the orchestrator with an optional configuration.

        Args:
            config: Configuration for the training pipeline. Uses defaults if None.
        """
        self.config = config or OrchestratorConfig()
        self.progress = OrchestratorProgress()

        self.tokenizer: Optional[TrainingTokenizer] = None
        self.trainer: Optional[UnslothTrainer] = None
        self.curriculum: Optional[CurriculumRunner] = None
        self.evaluator: Optional[Evaluator] = None
        self.benchmark: Optional[BenchmarkSuite] = None
        self.inference: Optional[InferenceEngine] = None
        self.checkpointer: Optional[TrainingCheckpoint] = None
        self.merger: Optional[LoRAMerger] = None
        self.quantizer: Optional[Quantizer] = None
        self.gguf_factory: Optional[GGUFFactory] = None
        self.model_card: Optional[ModelCardGenerator] = None
        self.exporter: Optional[ModelExporter] = None
        self.config_gen: Optional[HardwareConfigGenerator] = None
        self.dataset_builder: Optional[DatasetBuilder] = None
        self.statistics: Optional[TrainingStatistics] = None

        self._model = None
        self._hf_tokenizer = None
        self._start_time: float = 0.0
        self._callbacks: List[Callable] = []

    def initialize(self):
        """Set up all pipeline components including model, trainer, and utilities."""
        self._start_time = time.time()
        hw_config = HardwareConfigGenerator()

        if self.config.hardware_profile:
            profile = hw_config.get_profile(self.config.hardware_profile)
            if profile:
                self.config.batch_size = profile.per_device_train_batch_size
                self.config.gradient_accumulation_steps = profile.gradient_accumulation_steps
                self.config.max_seq_length = profile.max_seq_length

        self.tokenizer = TrainingTokenizer(
            model_name_or_path=self.config.model_name_or_path,
            max_length=self.config.max_seq_length,
        )

        self.checkpointer = TrainingCheckpoint(
            base_dir=self.config.checkpoint_dir,
        )

        if self.config.resume:
            state = self.checkpointer.load_state()
            if state:
                self.progress.stage = state.stage
                self.progress.epoch = state.epoch
                self.progress.step = state.global_step

        trainer_config = UnslothTrainerConfig(
            model_name_or_path=self.config.model_name_or_path,
            model_type=self.config.model_type,
            output_dir=os.path.join(self.config.output_dir, "training"),
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            max_seq_length=self.config.max_seq_length,
            learning_rate=self.config.learning_rate,
            use_lora=self.config.use_lora,
            lora_r=self.config.lora_r,
            lora_target_modules=self.config.lora_target_modules,
            use_4bit=self.config.use_4bit,
            use_flash_attention=self.config.use_flash_attention,
            use_qlora=self.config.use_4bit,
            resume_from_checkpoint=self.checkpointer.get_latest_checkpoint() if self.config.resume else None,
        )
        self.trainer = UnslothTrainer(trainer_config)

        curriculum_planner = CurriculumPlanner()
        packer = SequencePacker(
            max_length=self.config.max_seq_length,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            eos_token_id=self.tokenizer.eos_token_id or 50256,
        )
        curriculum_config = CurriculumRunnerConfig(
            sequence_lengths=[1024, 2048, 4096, 8192],
            epochs_per_stage=self.config.num_train_epochs,
        )
        self.curriculum = CurriculumRunner(curriculum_planner, self.tokenizer, packer, curriculum_config)

        self.evaluator = Evaluator(EvaluationConfig(max_samples=100))
        self.benchmark = BenchmarkSuite(BenchmarkConfig(num_samples_per_task=10))
        self.inference = InferenceEngine(InferenceConfig(max_length=self.config.max_seq_length))
        self.merger = LoRAMerger(MergerConfig(output_dir=os.path.join(self.config.output_dir, "merged")))
        self.quantizer = Quantizer(QuantizationConfig(output_dir=os.path.join(self.config.output_dir, "quantized")))
        self.gguf_factory = GGUFFactory(GGUFConfig(output_dir=os.path.join(self.config.output_dir, "gguf")))
        self.model_card = ModelCardGenerator(ModelCardConfig(output_dir=os.path.join(self.config.output_dir, "model_card")))
        self.exporter = ModelExporter(ModelExportConfig(output_dir=os.path.join(self.config.output_dir, "export")))
        self.config_gen = HardwareConfigGenerator()
        self.statistics = TrainingStatistics()

        dataset_config = DatasetBuilderConfig(
            dataset_dir=self.config.dataset_dir,
            validate=self.config.validate,
            deduplicate=self.config.deduplicate,
            checkpoint_path=os.path.join(self.config.checkpoint_dir, "dataset"),
        )
        self.dataset_builder = DatasetBuilder(dataset_config)

        self._setup_output_dirs()

    def _setup_output_dirs(self):
        """Create output subdirectories for all pipeline artifacts."""
        for subdir in ["training", "merged", "quantized", "gguf", "model_card", "export", "configs", "evaluation", "benchmark"]:
            os.makedirs(os.path.join(self.config.output_dir, subdir), exist_ok=True)

    def add_callback(self, callback: Callable):
        """Register a progress callback function.

        Args:
            callback: Function called with (event, data) on phase transitions.
        """
        self._callbacks.append(callback)

    def _notify(self, event: str, data: Optional[Dict] = None):
        """Notify all registered callbacks of a pipeline event.

        Args:
            event: Event name string.
            data: Optional dictionary of event data.
        """
        for cb in self._callbacks:
            try:
                cb(event, data or {})
            except Exception:
                pass

    def load_dataset(self) -> Iterator[SFTRecord]:
        """Build and stream the training dataset from the configured directory.

        Returns:
            An iterator of SFTRecord instances.
        """
        self.progress.phase = "loading_dataset"
        self._notify("phase_start", {"phase": "loading_dataset"})
        return self.dataset_builder.build_stream()

    def load_model(self):
        """Load the base model and tokenizer via the UnslothTrainer."""
        self.progress.phase = "loading_model"
        self._notify("phase_start", {"phase": "loading_model"})
        model, hf_tokenizer = self.trainer.load_model()
        self._model = model
        self._hf_tokenizer = hf_tokenizer
        self.inference.load(model, hf_tokenizer)

    def run_curriculum(self, records: Iterator[SFTRecord]) -> CurriculumSummary:
        """Run curriculum learning stages on the provided records.

        Args:
            records: Iterator of SFTRecord instances to process.

        Returns:
            A CurriculumSummary with results across all stages.
        """
        self.progress.phase = "curriculum"
        self._notify("phase_start", {"phase": "curriculum"})

        if self.config.use_curriculum:
            self.curriculum.build_auto_stages()

            records_by_difficulty: Dict[str, List[SFTRecord]] = {
                "BEGINNER": [], "INTERMEDIATE": [], "ADVANCED": [], "EXPERT": [],
            }
            all_records = []
            for record in records:
                all_records.append(record)
                diff = record.difficulty or "INTERMEDIATE"
                if diff in records_by_difficulty:
                    records_by_difficulty[diff].append(record)
                else:
                    records_by_difficulty.setdefault("INTERMEDIATE", []).append(record)

            summary = self.curriculum.run_all_stages(records_by_difficulty, self.config.sequence_format)
            self.progress.records_processed = summary.total_records
            return summary
        else:
            builder = SequenceBuilder(self.tokenizer, format=self.config.sequence_format, max_length=self.config.max_seq_length)
            packer = SequencePacker(
                max_length=self.config.max_seq_length,
                pad_token_id=self.tokenizer.pad_token_id or 0,
                eos_token_id=self.tokenizer.eos_token_id or 50256,
            )
            count = 0
            for record in records:
                seq = builder.build(record)
                if seq is not None:
                    for _ in packer.pack(iter([seq])):
                        count += 1
            return CurriculumSummary(
                stages=[StageResult(
                    stage_name="single_stage",
                    sequence_length=self.config.max_seq_length,
                    records_processed=count,
                    sequences_generated=count,
                    packed_sequences=count,
                    total_tokens=count * self.config.max_seq_length,
                    completed=True,
                )],
                total_records=count,
                total_sequences=count,
                total_tokens=count * self.config.max_seq_length,
            )

    def train(self, train_dataset, eval_dataset=None):
        """Run model training with the given datasets.

        Args:
            train_dataset: Training dataset for the model.
            eval_dataset: Optional evaluation dataset.

        Returns:
            Training result dictionary with loss and step information.
        """
        self.progress.phase = "training"
        self._notify("phase_start", {"phase": "training"})

        result = self.trainer.train(train_dataset, eval_dataset=eval_dataset)

        if result:
            self.progress.loss = result.get("training_loss", 0.0)
            self.progress.step = result.get("global_step", 0)

            self.checkpointer.save_model_checkpoint(
                step=result.get("global_step", 0),
                epoch=self.progress.epoch,
                stage=self.progress.stage or "stage_1",
                loss=result.get("training_loss"),
            )

        self._notify("phase_complete", {"phase": "training", "result": result})
        return result

    def evaluate(self, eval_dataset) -> EvaluationResult:
        """Evaluate the trained model on the evaluation dataset.

        Args:
            eval_dataset: Dataset to evaluate against.

        Returns:
            EvaluationResult with loss, perplexity, accuracy, and other metrics.
        """
        self.progress.phase = "evaluation"
        self._notify("phase_start", {"phase": "evaluation"})

        result = self.evaluator.evaluate(self._model, self._hf_tokenizer, eval_dataset)
        self.progress.accuracy = result.accuracy

        eval_dir = os.path.join(self.config.output_dir, "evaluation")
        self.evaluator.save_result(result, os.path.join(eval_dir, "evaluation_report.md"))
        self.evaluator.save_result_json(result, os.path.join(eval_dir, "evaluation_results.json"))

        self._notify("phase_complete", {"phase": "evaluation", "result": result.to_dict()})
        return result

    def benchmark(self, task_data: Optional[Dict[str, List[Dict]]] = None) -> BenchmarkResult:
        """Run benchmark tasks against the trained model.

        Args:
            task_data: Optional dict mapping task names to sample data lists.

        Returns:
            BenchmarkResult with per-task and overall metrics.
        """
        self.progress.phase = "benchmark"
        self._notify("phase_start", {"phase": "benchmark"})

        result = self.benchmark.run(self._model, self._hf_tokenizer, task_data=task_data)

        bench_dir = os.path.join(self.config.output_dir, "benchmark")
        self.benchmark.save_result(os.path.join(bench_dir, "benchmark_report.md"))
        self.benchmark.save_result_json(os.path.join(bench_dir, "benchmark_results.json"))

        self._notify("phase_complete", {"phase": "benchmark", "result": result.to_dict()})
        return result

    def merge(self) -> MergeResult:
        """Merge LoRA adapters into the base model.

        Returns:
            MergeResult with output path and merge details.
        """
        self.progress.phase = "merging"
        self._notify("phase_start", {"phase": "merging"})

        result = self.merger.merge(self._model, self._hf_tokenizer)

        self._notify("phase_complete", {"phase": "merging", "result": result.to_dict()})
        return result

    def quantize(self) -> QuantizationResult:
        """Quantize the merged model to a lower precision.

        Returns:
            QuantizationResult with output path and compression details.
        """
        self.progress.phase = "quantization"
        self._notify("phase_start", {"phase": "quantization"})

        merged_model = self._model.merge_and_unload() if hasattr(self._model, "merge_and_unload") else self._model
        result = self.quantizer.quantize(merged_model, self._hf_tokenizer)

        self._notify("phase_complete", {"phase": "quantization", "result": result.to_dict()})
        return result

    def export_gguf(self) -> GGUFResult:
        """Export the model to GGUF format for use with llama.cpp.

        Returns:
            GGUFResult with output path and conversion details.
        """
        self.progress.phase = "gguf_export"
        self._notify("phase_start", {"phase": "gguf_export"})

        merged_model = self._model.merge_and_unload() if hasattr(self._model, "merge_and_unload") else self._model
        result = self.gguf_factory.convert(merged_model, self._hf_tokenizer)

        self._notify("phase_complete", {"phase": "gguf_export", "result": result.to_dict()})
        return result

    def generate_model_card(
        self,
        training_summary: str = "",
        dataset_summary: str = "",
        eval_summary: str = "",
        benchmark_summary: str = "",
    ) -> ModelCard:
        """Generate a model card with training, evaluation, and benchmark summaries.

        Args:
            training_summary: Text summary of training results.
            dataset_summary: Text summary of the dataset.
            eval_summary: Text summary of evaluation results.
            benchmark_summary: Text summary of benchmark results.

        Returns:
            The generated ModelCard instance.
        """
        self.progress.phase = "model_card"
        self._notify("phase_start", {"phase": "model_card"})

        card = self.model_card.generate_default()
        if training_summary:
            card.training_summary = training_summary
        if dataset_summary:
            card.dataset_summary = dataset_summary
        if eval_summary:
            card.evaluation_results = eval_summary
        if benchmark_summary:
            card.benchmarks = benchmark_summary
        self.model_card.save()

        self._notify("phase_complete", {"phase": "model_card"})
        return card

    def export_model(self) -> "ExportResult":
        """Export all model artifacts including configs, benchmark, and evaluation results.

        Returns:
            ExportResult with paths of all exported artifacts.
        """
        from .exporter import ExportResult
        self.progress.phase = "export"
        self._notify("phase_start", {"phase": "export"})

        configs_dir = os.path.join(self.config.output_dir, "configs")
        self.config_gen.save_all(configs_dir)
        benchmark_json = os.path.join(self.config.output_dir, "benchmark", "benchmark_results.json")
        eval_json = os.path.join(self.config.output_dir, "evaluation", "evaluation_results.json")
        model_card_dir = os.path.join(self.config.output_dir, "model_card")
        model_card_readme = os.path.join(model_card_dir, "README.md")

        lora_model = self._model if self.config.export_lora else None

        result = self.exporter.export(
            merged_model=self._model.merge_and_unload() if hasattr(self._model, "merge_and_unload") and self.config.export_merged else None,
            lora_model=lora_model,
            tokenizer=self._hf_tokenizer,
            configs_dir=configs_dir,
            benchmark_path=benchmark_json if os.path.exists(benchmark_json) else None,
            evaluation_path=eval_json if os.path.exists(eval_json) else None,
            model_card_path=model_card_readme if os.path.exists(model_card_readme) else None,
        )
        self.exporter.save_result(result, os.path.join(self.config.output_dir, "export", "export_manifest.json"))

        self._notify("phase_complete", {"phase": "export", "result": result.to_dict()})
        return result

    def run_pipeline(
        self,
        train_dataset=None,
        eval_dataset=None,
        benchmark_data: Optional[Dict[str, List[Dict]]] = None,
    ) -> Dict[str, Any]:
        """Run the complete training pipeline end-to-end.

        Args:
            train_dataset: Optional training dataset. If None, training is skipped.
            eval_dataset: Optional evaluation dataset.
            benchmark_data: Optional dict of benchmark task data.

        Returns:
            Dictionary of all pipeline stage results.
        """
        self._start_time = time.time()
        results: Dict[str, Any] = {}

        self.initialize()

        if train_dataset is not None:
            train_result = self.train(train_dataset, eval_dataset)
            results["training"] = train_result

        if eval_dataset is not None and self.config.run_evaluation:
            eval_result = self.evaluate(eval_dataset)
            results["evaluation"] = eval_result.to_dict()

        if self.config.run_benchmark:
            bench_result = self.benchmark(benchmark_data)
            results["benchmark"] = bench_result.to_dict()

        if self.config.export_lora:
            merge_result = self.merge()
            results["merge"] = merge_result.to_dict()

        if self.config.export_gguf:
            gguf_result = self.export_gguf()
            results["gguf"] = gguf_result.to_dict()

        if self.config.export_model_card:
            eval_str = results.get("evaluation", {}).get("perplexity", "")
            eval_summary = f"Perplexity: {eval_str}" if eval_str else ""
            self.generate_model_card(eval_summary=eval_summary)
            results["model_card"] = "generated"

        export_result = self.export_model()
        results["export"] = export_result.to_dict()

        self.progress.elapsed_seconds = time.time() - self._start_time
        results["elapsed_seconds"] = self.progress.elapsed_seconds

        return results

    def get_progress(self) -> OrchestratorProgress:
        """Get the current pipeline progress snapshot.

        Returns:
            OrchestratorProgress with current phase, loss, accuracy, and timing.
        """
        self.progress.elapsed_seconds = time.time() - self._start_time
        return self.progress

    def get_checkpointer(self) -> TrainingCheckpoint:
        """Get the training checkpoint manager.

        Returns:
            The TrainingCheckpoint instance used by the pipeline.
        """
        return self.checkpointer

    def save_config(self, path: str):
        """Save the pipeline configuration to a JSON file.

        Args:
            path: File path for the JSON configuration output.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.config.__dict__, f, indent=2, default=str)

    @classmethod
    def from_config(cls, config_path: str) -> "TrainingOrchestrator":
        """Create an orchestrator instance from a JSON config file.

        Args:
            config_path: Path to the JSON configuration file.

        Returns:
            A TrainingOrchestrator initialized with the loaded config.
        """
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = OrchestratorConfig(**data)
        return cls(cfg)
