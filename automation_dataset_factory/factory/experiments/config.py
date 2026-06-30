import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentConfig:
    """Configuration for an experiment.

    Stores metadata and hyperparameter settings that define an experiment.

    Attributes:
        name: Human-readable experiment name.
        description: Free-text description of the experiment.
        tags: List of classification tags.
        base_model: Name or path of the base model used.
        dataset_id: Identifier for the dataset.
        dataset_path: Filesystem path to the dataset.
        hyperparameters: Dictionary of hyperparameter key-value pairs.
        notes: Free-text notes about the experiment.
    """

    name: str = ""
    description: str = ""
    tags: List[str] = field(default_factory=list)
    base_model: str = ""
    dataset_id: str = ""
    dataset_path: str = ""
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert the config to a dictionary.

        Returns:
            Dictionary representation of the config.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """Create an ExperimentConfig from a dictionary.

        Only recognized dataclass fields are extracted from the input.

        Args:
            d: Dictionary containing config fields.

        Returns:
            A new ExperimentConfig instance.
        """
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_json(self) -> str:
        """Serialize the config to a JSON string.

        Returns:
            JSON string representation.
        """
        return json.dumps(self.to_dict(), default=str)

    @classmethod
    def from_json(cls, s: str) -> "ExperimentConfig":
        """Create an ExperimentConfig from a JSON string.

        Args:
            s: JSON string containing config fields.

        Returns:
            A new ExperimentConfig instance.
        """
        return cls.from_dict(json.loads(s))


@dataclass
class RunConfig:
    """Configuration for a single training run.

    Specifies all training hyperparameters, model settings, and
    hardware profile for one experiment run.

    Attributes:
        experiment_id: Foreign key to the parent experiment.
        base_model: Name or path of the base model.
        model_type: Architecture type (e.g. Qwen2.5).
        max_seq_length: Maximum sequence length in tokens.
        batch_size: Per-device batch size.
        gradient_accumulation_steps: Number of gradient accumulation steps.
        learning_rate: Peak learning rate.
        num_train_epochs: Number of training epochs.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        lora_dropout: LoRA dropout probability.
        lora_target_modules: Module names to apply LoRA to.
        use_4bit: Whether to use 4-bit quantization.
        use_lora: Whether LoRA is enabled.
        use_flash_attention: Whether flash attention is enabled.
        use_curriculum: Whether curriculum learning is enabled.
        optimizer: Optimizer type (e.g. adamw_torch).
        scheduler: Learning rate scheduler type.
        warmup_ratio: Fraction of steps used for warmup.
        weight_decay: Weight decay coefficient.
        dataset_id: Identifier for the dataset.
        dataset_dir: Filesystem path to the dataset directory.
        sequence_format: Format for sequences (e.g. chat).
        hardware_profile: Name of the hardware profile.
        seed: Random seed for reproducibility.
        extra: Additional arbitrary configuration keys.
    """

    experiment_id: str = ""
    base_model: str = ""
    model_type: str = "Qwen2.5"
    max_seq_length: int = 8192
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    num_train_epochs: int = 3
    lora_r: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    use_4bit: bool = True
    use_lora: bool = True
    use_flash_attention: bool = True
    use_curriculum: bool = True
    optimizer: str = "adamw_torch"
    scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    dataset_id: str = ""
    dataset_dir: str = ""
    sequence_format: str = "chat"
    hardware_profile: str = ""
    seed: int = 42
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert the run config to a dictionary.

        Returns:
            Dictionary representation of the config.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunConfig":
        """Create a RunConfig from a dictionary.

        Only recognized dataclass fields are extracted from the input.

        Args:
            d: Dictionary containing config fields.

        Returns:
            A new RunConfig instance.
        """
        valid = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_json(self) -> str:
        """Serialize the run config to a JSON string.

        Returns:
            JSON string representation.
        """
        return json.dumps(self.to_dict(), default=str)

    @classmethod
    def from_json(cls, s: str) -> "RunConfig":
        """Create a RunConfig from a JSON string.

        Args:
            s: JSON string containing config fields.

        Returns:
            A new RunConfig instance.
        """
        return cls.from_dict(json.loads(s))
