"""Public API for the trainer package.

Provides all core training, evaluation, benchmark, inference, checkpointing,
merging, quantization, GGUF conversion, model card generation, export,
and hardware configuration classes.
"""

from .orchestrator import TrainingOrchestrator, OrchestratorConfig, OrchestratorProgress
from .unsloth_trainer import UnslothTrainer, UnslothTrainerConfig, TrainerProgress, SUPPORTED_MODEL_TYPES
from .curriculum_runner import CurriculumRunner, CurriculumRunnerConfig, StageResult, CurriculumSummary
from .evaluation import Evaluator, EvaluationConfig, EvaluationResult, MetricResult
from .benchmark import BenchmarkSuite, BenchmarkConfig, BenchmarkResult, TaskBenchmark
from .inference import InferenceEngine, InferenceConfig, GenerationResult
from .checkpoint import TrainingCheckpoint, CheckpointInfo, CheckpointState
from .merger import LoRAMerger, MergerConfig, MergeResult
from .quantization import Quantizer, QuantizationConfig, QuantizationResult
from .gguf import GGUFFactory, GGUFConfig, GGUFResult
from .model_card import ModelCardGenerator, ModelCardConfig, ModelCard
from .exporter import ModelExporter, ModelExportConfig, ExportResult
from .configs import HardwareConfigGenerator, HardwareProfile, SUPPORTED_HARDWARE
