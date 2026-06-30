# Training

Training configuration management for model fine-tuning. Provides configuration generation, parameter management, and hardware-specific optimization for training runs.

## Major Classes

- **TrainingConfig**: Dataclass holding all training parameters (model_name, learning_rate, batch_size, num_epochs, lora_r, lora_alpha, etc.)
- **ConfigGenerator**: Generates optimized training configurations based on hardware detection, dataset size, and training objectives
- **HardwareProfile**: Dataclass describing available hardware (GPU count, VRAM, CPU cores, RAM)

## Extension Points

- New hardware profiles can be registered for custom hardware configurations
- ConfigGenerator strategies can be extended for different optimization objectives

## Design Notes

- TrainingConfig covers all parameters needed by the Trainer, HuggingFace Transformers, and Unsloth
- ConfigGenerator produces configurations optimized for the detected hardware
- Supports configuration presets for different training modes (fast, quality, balanced)
- Configurations are serializable for experiment tracking and reproducibility
