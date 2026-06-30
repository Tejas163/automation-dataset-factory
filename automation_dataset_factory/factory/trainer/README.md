# Trainer

Model training orchestration for fine-tuning language models on generated SFT datasets. Integrates with Unsloth for efficient training with 11 sub-components covering the full training lifecycle.

## Major Sub-Components

- **orchestrator.py**: TrainingOrchestrator — main coordinator for the 11-stage training workflow
- **unsloth**: Unsloth integration for memory-efficient LoRA/QLoRA training
- **curriculum_runner**: Curriculum-aware training loop with progressive difficulty
- **evaluation**: Training-time evaluation on held-out benchmarks
- **benchmark**: Post-training benchmark execution
- **inference**: Model inference utilities for validation
- **checkpoint**: Training checkpoint management with resume support
- **merger**: LoRA weight merging into base model
- **quantization**: Model quantization (GPTQ, AWQ, GGUF)
- **gguf**: GGUF format export for local inference
- **model_card**: Model card generation and metadata creation
- **exporter**: Multi-format model export (SafeTensors, ONNX, GGUF)
- **hardware_config**: Automatic hardware detection and optimization

## Extension Points

- Training sub-components can be replaced with custom implementations
- Additional training frameworks can be integrated alongside Unsloth
- Custom evaluation and benchmark hooks can be registered in the orchestrator

## Design Notes

- Orchestrator manages the full training lifecycle from data loading through model export
- Curriculum-aware training schedules examples by difficulty for progressive learning
- Supports both full fine-tuning and parameter-efficient methods (LoRA, QLoRA)
- All sub-components are independently configurable for flexible training setups
