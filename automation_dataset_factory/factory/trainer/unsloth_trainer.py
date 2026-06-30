import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Iterator

from ..training.tokenizer import TrainingTokenizer

SUPPORTED_MODEL_TYPES = [
    "Qwen3", "Qwen2.5", "Llama3", "Mistral", "Phi", "Gemma",
]


@dataclass
class TrainerProgress:
    """Tracks training progress metrics including loss, learning rate, and throughput."""

    current_epoch: int = 0
    current_step: int = 0
    total_steps: int = 0
    loss: float = 0.0
    learning_rate: float = 0.0
    epoch_progress: float = 0.0
    elapsed_seconds: float = 0.0
    tokens_per_second: float = 0.0
    samples_per_second: float = 0.0
    grad_norm: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert progress to a serializable dictionary."""
        return {
            "current_epoch": self.current_epoch,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "loss": round(self.loss, 4),
            "learning_rate": round(self.learning_rate, 8),
            "epoch_progress": round(self.epoch_progress, 3),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "tokens_per_second": round(self.tokens_per_second, 1),
            "samples_per_second": round(self.samples_per_second, 1),
            "grad_norm": round(self.grad_norm, 4),
        }

    def to_markdown(self) -> str:
        """Render progress as a Markdown string."""
        lines = ["## Trainer Progress\n"]
        lines.append(f"- **Epoch:** {self.current_epoch}")
        lines.append(f"- **Step:** {self.current_step}/{self.total_steps}")
        lines.append(f"- **Loss:** {self.loss:.4f}")
        lines.append(f"- **Learning Rate:** {self.learning_rate:.2e}")
        lines.append(f"- **Tokens/s:** {self.tokens_per_second:.1f}")
        lines.append(f"- **Samples/s:** {self.samples_per_second:.1f}")
        lines.append(f"- **Grad Norm:** {self.grad_norm:.4f}")
        lines.append(f"- **Elapsed:** {self.elapsed_seconds:.1f}s")
        return "\n".join(lines)


@dataclass
class UnslothTrainerConfig:
    """Configuration for the UnslothTrainer including model, training, and LoRA settings."""
    model_name_or_path: str = "unsloth/Qwen2.5-7B-bnb-4bit"
    model_type: str = "Qwen2.5"
    output_dir: str = "output"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    learning_rate: float = 2e-5
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    use_4bit: bool = True
    use_flash_attention: bool = True
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    packing: bool = True
    optim: str = "adamw_8bit"
    weight_decay: float = 0.01
    use_qlora: bool = True
    resume_from_checkpoint: Optional[str] = None
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    seed: int = 42


class UnslothTrainer:
    """Wrapper around Unsloth's FastLanguageModel for efficient fine-tuning."""

    def __init__(self, config: Optional[UnslothTrainerConfig] = None):
        """Initialize the trainer with an optional configuration.

        Args:
            config: Trainer configuration. Uses defaults if None.
        """
        self.config = config or UnslothTrainerConfig()
        self._model = None
        self._tokenizer = None
        self._trainer = None
        self._training_tokenizer = None
        self.progress = TrainerProgress()

    def _check_deps(self):
        """Verify that the unsloth package is installed."""
        try:
            import unsloth
        except ImportError:
            raise ImportError(
                "Unsloth is required. Install with: pip install unsloth"
            )

    def _get_model_class(self):
        """Get the appropriate FastLanguageModel class for the configured model type."""
        mt = self.config.model_type.lower()
        if mt == "qwen3":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "Qwen3ForCausalLM"
        elif mt == "qwen2.5":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "Qwen2.5ForCausalLM"
        elif mt == "llama3":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "LlamaForCausalLM"
        elif mt == "mistral":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "MistralForCausalLM"
        elif mt == "phi":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "PhiForCausalLM"
        elif mt == "gemma":
            from unsloth import FastLanguageModel
            return FastLanguageModel, "GemmaForCausalLM"
        else:
            from unsloth import FastLanguageModel
            return FastLanguageModel, None

    def load_model(self):
        """Load the base model and apply LoRA adapters if configured."""
        self._check_deps()
        from unsloth import FastLanguageModel
        import torch

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model_name_or_path,
            max_seq_length=self.config.max_seq_length,
            dtype=None,
            load_in_4bit=self.config.use_4bit,
            device_map="auto",
        )

        if self.config.use_lora:
            model = FastLanguageModel.get_peft_model(
                model,
                r=self.config.lora_r,
                target_modules=self.config.lora_target_modules,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                use_gradient_checkpointing=self.config.gradient_checkpointing,
                random_state=self.config.seed,
                use_rslora=False,
                loftq_config=None,
            )

        self._model = model
        self._tokenizer = tokenizer
        self._training_tokenizer = TrainingTokenizer(
            model_name_or_path=self.config.model_name_or_path,
            max_length=self.config.max_seq_length,
        )
        return model, tokenizer

    def _build_dataset(self, dataset):
        """Convert dataset to ShareGPT format if needed.

        Args:
            dataset: Input dataset in chat or other format.

        Returns:
            Dataset in ShareGPT format for SFTTrainer.
        """
        from unsloth import to_sharegpt
        if hasattr(dataset, "format") and dataset.format == "chat":
            return to_sharegpt(
                dataset,
                merged_prompt=True,
                instruction_part="instruction",
                output_part="output",
            )
        return dataset

    def train(
        self,
        train_dataset,
        eval_dataset=None,
        callbacks: Optional[List[Callable]] = None,
    ) -> Dict[str, Any]:
        """Run model training with the SFTTrainer.

        Args:
            train_dataset: Dataset for training.
            eval_dataset: Optional dataset for evaluation during training.
            callbacks: Optional list of callback functions.

        Returns:
            Dictionary with global_step, training_loss, elapsed_seconds, and metrics.
        """
        self._check_deps()
        from transformers import TrainingArguments
        from unsloth import is_bfloat16_supported
        from trl import SFTTrainer

        if self._model is None:
            self.load_model()

        args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            warmup_steps=self.config.warmup_steps,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps if eval_dataset is not None else None,
            evaluation_strategy="steps" if eval_dataset is not None else "no",
            learning_rate=self.config.learning_rate,
            optim=self.config.optim,
            weight_decay=self.config.weight_decay,
            bf16=self.config.bf16 and is_bfloat16_supported(),
            fp16=self.config.fp16,
            max_grad_norm=self.config.max_grad_norm,
            lr_scheduler_type=self.config.lr_scheduler_type,
            save_total_limit=3,
            load_best_model_at_end=eval_dataset is not None,
            metric_for_best_model="eval_loss" if eval_dataset is not None else None,
            report_to="none",
            seed=self.config.seed,
            ddp_find_unused_parameters=False,
            gradient_checkpointing=self.config.gradient_checkpointing,
            dataloader_num_workers=0,
            group_by_length=True,
        )

        trainer = SFTTrainer(
            model=self._model,
            tokenizer=self._tokenizer,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            max_seq_length=self.config.max_seq_length,
            dataset_num_proc=2,
            packing=self.config.packing,
        )

        self._trainer = trainer
        start = time.time()

        if self.config.resume_from_checkpoint:
            trainer.train(resume_from_checkpoint=self.config.resume_from_checkpoint)
        else:
            trainer.train()

        elapsed = time.time() - start
        train_result = trainer.train_result()

        self.progress = TrainerProgress(
            current_epoch=int(train_result.metrics.get("epoch", 0)),
            current_step=train_result.global_step,
            total_steps=train_result.global_step,
            loss=train_result.training_loss if hasattr(train_result, "training_loss") else 0.0,
            elapsed_seconds=elapsed,
        )

        result = {
            "global_step": train_result.global_step,
            "training_loss": train_result.training_loss if hasattr(train_result, "training_loss") else 0.0,
            "elapsed_seconds": elapsed,
            "metrics": train_result.metrics,
        }

        trainer.save_model(os.path.join(self.config.output_dir, "lora"))
        self._tokenizer.save_pretrained(os.path.join(self.config.output_dir, "lora"))

        return result

    def train_on_dataloader(self, dataloader_iterator: Iterator, total_steps: int) -> Dict[str, Any]:
        """Train using a dataloader iterator with a fixed number of steps.

        Args:
            dataloader_iterator: Iterator yielding training batches.
            total_steps: Maximum number of training steps.

        Returns:
            Dictionary with global_step, training_loss, elapsed_seconds, and metrics.
        """
        self._check_deps()
        from transformers import TrainingArguments
        from unsloth import is_bfloat16_supported
        from trl import SFTTrainer

        if self._model is None:
            self.load_model()

        max_steps = total_steps
        args = TrainingArguments(
            output_dir=self.config.output_dir,
            max_steps=max_steps,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            warmup_steps=self.config.warmup_steps,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            learning_rate=self.config.learning_rate,
            optim=self.config.optim,
            weight_decay=self.config.weight_decay,
            bf16=self.config.bf16,
            fp16=self.config.fp16,
            max_grad_norm=self.config.max_grad_norm,
            lr_scheduler_type=self.config.lr_scheduler_type,
            save_total_limit=3,
            report_to="none",
            seed=self.config.seed,
            ddp_find_unused_parameters=False,
            gradient_checkpointing=self.config.gradient_checkpointing,
            dataloader_num_workers=0,
            group_by_length=False,
        )

        trainer = SFTTrainer(
            model=self._model,
            tokenizer=self._tokenizer,
            args=args,
            train_dataset=dataloader_iterator,
            max_seq_length=self.config.max_seq_length,
            dataset_num_proc=2,
            packing=self.config.packing,
        )

        self._trainer = trainer
        start = time.time()
        trainer.train()
        elapsed = time.time() - start
        train_result = trainer.train_result()

        result = {
            "global_step": train_result.global_step,
            "training_loss": getattr(train_result, "training_loss", 0.0),
            "elapsed_seconds": elapsed,
            "metrics": train_result.metrics,
        }

        trainer.save_model(os.path.join(self.config.output_dir, "lora"))
        self._tokenizer.save_pretrained(os.path.join(self.config.output_dir, "lora"))

        return result

    def save_checkpoint(self, path: str):
        """Save model and tokenizer checkpoint to a directory.

        Args:
            path: Directory path to save the checkpoint.
        """
        if self._trainer is not None:
            self._trainer.save_model(path)
        elif self._model is not None:
            self._model.save_pretrained(path)
        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(path)

    def load_checkpoint(self, path: str):
        """Load a model and tokenizer from a checkpoint directory.

        Args:
            path: Directory path containing the checkpoint.
        """
        self._check_deps()
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=path,
            max_seq_length=self.config.max_seq_length,
            dtype=None,
            load_in_4bit=self.config.use_4bit,
            device_map="auto",
        )
        self._model = model
        self._tokenizer = tokenizer

    def get_model(self):
        """Get the loaded model instance.

        Returns:
            The underlying model or None if not loaded.
        """
        return self._model

    def get_tokenizer(self):
        """Get the loaded tokenizer instance.

        Returns:
            The underlying tokenizer or None if not loaded.
        """
        return self._tokenizer

    def get_training_tokenizer(self):
        """Get the TrainingTokenizer wrapper instance.

        Returns:
            TrainingTokenizer or None if not initialized.
        """
        return self._training_tokenizer

    @property
    def is_loaded(self) -> bool:
        """Check whether the model has been loaded."""
        return self._model is not None
