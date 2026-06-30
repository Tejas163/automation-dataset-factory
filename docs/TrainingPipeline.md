# Training Pipeline

## Overview

The V18 Training Orchestrator provides a complete pipeline from dataset to deployed model. It integrates with the dataset builders to consume SFT records, applies curriculum learning during training, supports LoRA/QLoRA fine-tuning via Unsloth, evaluates and benchmarks the trained model, exports to multiple formats including GGUF, and generates comprehensive model cards.

## Pipeline Flow

```
Dataset Directory (from V16/V21 builders)
    |
    v
TrainingOrchestrator.run()
    |
    +-- Load dataset ----------------------- reads sharded SFT records
    |       |
    +-- Validate dataset ------------------- checks records, tokenizes sample
    |       |
    +-- Prepare curriculum ------------------- if enabled, plan stages
    |       |
    +-- Train model ------------------------ LoRA/QLoRA fine-tuning
    |       |
    +-- Evaluate model --------------------- run evaluation benchmarks
    |       |
    +-- Benchmark model -------------------- run performance benchmarks
    |       |
    +-- Merge LoRA adapters ---------------- optional, merge into base
    |       |
    +-- Export to GGUF --------------------- optional, quantize for inference
    |       |
    +-- Generate model card ----------------- documentation and metadata
    |       |
    +-- Export model artifacts -------------- save all outputs
```

## V18 Training Orchestrator

The `TrainingOrchestrator` class coordinates the entire training workflow. It accepts an `OrchestratorConfig` with all training parameters.

### Configuration

```yaml
# Training Configuration
dataset_dir: dataset                    # Dataset directory from V16
output_dir: output                      # Output directory
checkpoint_dir: checkpoints/trainer     # Checkpoint directory
model_name_or_path: unsloth/Qwen2.5-7B-bnb-4bit  # Base model
model_type: Qwen2.5                     # Model architecture
max_seq_length: 8192                    # Maximum sequence length
batch_size: 2                           # Per-device batch size
gradient_accumulation_steps: 4         # Gradient accumulation
learning_rate: 2e-5                     # Learning rate
num_train_epochs: 3                     # Number of epochs
use_4bit: true                          # Use 4-bit quantization
use_lora: true                          # Use LoRA adapters
use_flash_attention: true               # Use flash attention
use_curriculum: true                    # Enable curriculum learning
lora_r: 16                              # LoRA rank
lora_target_modules:                    # LoRA target modules
  - q_proj
  - k_proj
  - v_proj
  - o_proj
sequence_format: chat                   # chat or instruct
hardware_profile: ""                     # Auto-detect or specify
export_merged: true                      # Export merged model
export_lora: true                        # Export LoRA adapters
export_gguf: true                        # Export GGUF format
export_model_card: true                  # Generate model card
run_evaluation: true                     # Run evaluation
run_benchmark: true                      # Run benchmarks
```

### Hardware Profiles

Pre-configured hardware profiles optimize batch size, gradient accumulation, and other parameters:

| Profile | GPU | VRAM | Batch Size | Grad Accum | Max Seq Len |
|---------|-----|------|------------|------------|-------------|
| colab | T4 | 16 GB | 1 | 8 | 4096 |
| rtx_3060 | RTX 3060 | 12 GB | 1 | 8 | 8192 |
| rtx_3090 | RTX 3090 | 24 GB | 2 | 4 | 8192 |
| rtx_4090 | RTX 4090 | 24 GB | 4 | 2 | 8192 |
| a100_80gb | A100 | 80 GB | 8 | 2 | 16384 |
| h100_80gb | H100 | 80 GB | 16 | 1 | 16384 |

## Supported Model Architectures

| Architecture | Model IDs | Default Model | Notes |
|-------------|-----------|---------------|-------|
| Qwen2.5 | Qwen2.5-0.5B through Qwen2.5-72B | unsloth/Qwen2.5-7B-bnb-4bit | Strong general performance |
| Qwen3 | Qwen3-4B through Qwen3-235B | unsloth/Qwen3-8B-bnb-4bit | Latest generation |
| Llama3 | Llama-3.2-1B, 3B, Llama-3.1-8B | unsluth/Llama-3.2-3B-bnb-4bit | Good for deployment |
| Mistral | Mistral-7B-v0.3, Mixtral | unsloth/mistral-7b-bnb-4bit | Efficient inference |
| Phi | Phi-3.5-mini, Phi-3-medium | unsloth/phi-3-mini-bnb-4bit | Small footprint |
| Gemma | Gemma-2B, Gemma-7B | unsloth/gemma-2b-bnb-4bit | Google architecture |

## LoRA/QLoRA Fine-Tuning with Unsloth

The `UnslothTrainer` wraps the Unsloth library for optimized fine-tuning:

### Standard LoRA

- Uses low-rank adapters (rank 4-64) for efficient fine-tuning.
- Target modules: q_proj, k_proj, v_proj, o_proj (configurable).
- Adapters can be merged into the base model after training.

### QLoRA (4-bit)

- Combines 4-bit base model quantization with LoRA adapters.
- Reduces memory by 4x compared to full fine-tuning.
- Default mode for most training runs.
- Can be disabled with `--no-4bit`.

### Training Features

- **Flash attention 2**: Faster training and lower memory.
- **Gradient checkpointing**: Trade compute for memory.
- **Mixed precision training**: bfloat16 or float16.
- **WandB integration**: Optional experiment logging.
- **HuggingFace integration**: Push models to Hub.

## Curriculum Learning During Training

The `CurriculumRunner` manages staged training from simple to complex examples:

### Curriculum Stages

```
Stage 1: BEGINNER     (Epoch 0) -- Simple sequences, basic patterns
Stage 2: INTERMEDIATE (Epoch 1) -- Conditions, error handling
Stage 3: ADVANCED     (Epoch 2) -- Parallel execution, loops
Stage 4: EXPERT       (Epoch 3+) -- Complex orchestration, multi-agent
```

### Configuration

```yaml
# Curriculum Configuration
curriculum_stages:
  - level: BEGINNER
    epochs: 1
    learning_rate_multiplier: 1.0
  - level: INTERMEDIATE
    epochs: 1
    learning_rate_multiplier: 0.8
  - level: ADVANCED
    epochs: 1
    learning_rate_multiplier: 0.6
  - level: EXPERT
    epochs: 0  # mixed with ADVANCED
```

Each stage filters the dataset to records matching the curriculum level and trains for the specified number of epochs with an optional learning rate adjustment.

## Evaluation and Benchmarking

### Evaluation

The `Evaluator` class evaluates trained models on held-out datasets:

- **Backend-specific evaluation**: Tests each supported backend.
- **Metric collection**: Tracks accuracy, syntax validity, completion rate.
- **Per-difficulty breakdown**: Shows performance by curriculum level.
- **Per-domain breakdown**: Shows performance by domain.
- **Detailed error logging**: Captures generated code for analysis.

### Benchmarking

The `BenchmarkSuite` runs standardized benchmarks:

- **Generation accuracy**: Exact match, semantic similarity.
- **Syntax validity**: Percentage of valid backend code.
- **Following rate**: How well instructions are followed.
- **Diversity**: Variety in generated outputs.
- **Latency**: Generation time per sample.

## Model Export

### LoRA Merging

The `LoRAMerger` combines LoRA adapters with the base model:

```bash
adf merge-lora output/checkpoint-1000 -o merged/
```

Options:
- `--half`: Use half precision (float16) for smaller model size.
- Supports both merged and unmerged adapter export.

### GGUF Quantization

The `GGUFFactory` converts models to GGUF format for efficient inference:

```bash
adf export-gguf merged/ -o gguf/ --quant q4_k_m
```

Quantization options:

| Method | Bits | Size Reduction | Quality Impact |
|--------|------|----------------|----------------|
| q4_k_m | 4-bit | ~4x | Minimal |
| q5_k_m | 5-bit | ~3.5x | Very minimal |
| q6_k | 6-bit | ~3x | Negligible |
| q8_0 | 8-bit | ~2x | None |

### HuggingFace Hub

Models can be published to the HuggingFace Hub:

```bash
adf publish output/ --run-id <run_id>
```

### Model Card Generation

The `ModelCardGenerator` creates comprehensive model documentation:

- Model description and intended use.
- Training configuration and hyperparameters.
- Dataset description with statistics.
- Evaluation results and benchmark scores.
- Limitations and biases.
- Usage examples for inference.
- Citation information.

## Checkpoint/Resume for Training

Training checkpoints are saved at each epoch and configurable intervals:

### Checkpoint Contents

- Model weights (LoRA adapters or full model).
- Optimizer state.
- Training step counter.
- Curriculum stage progress.
- Random seed state.

### Resume

```bash
# Resume from the latest checkpoint
adf resume-training --checkpoint-dir checkpoints/trainer
```

The `TrainingCheckpoint` class manages saving and loading:

```python
checkpoint = TrainingCheckpoint(checkpoint_dir)
state = checkpoint.load_latest()
if state:
    model.load_state(state.model)
    optimizer.load_state(state.optimizer)
    start_step = state.step
```

## V20 Experiment Tracking

The V20 infrastructure provides experiment tracking for reproducible research.

### Experiment Database

SQLite-backed database for tracking experiments and runs:

```bash
adf experiment create --name "qwen-curriculum-ablation"
adf run start --experiment-id <id> --run-id <run_id>
adf run finish --experiment-id <id> --run-id <run_id>
```

Schema:

- **experiments**: id, name, description, tags, created_at, status.
- **runs**: id, experiment_id, status, base_model, config, start_time, end_time.
- **metrics**: run_id, step, key, value.
- **losses**: run_id, step, loss.
- **eval_results**: run_id, step, metric, value.
- **checkpoints**: run_id, step, path.
- **artifacts**: run_id, name, path, type.

### Run Management

Each run captures:

- Hyperparameters and configuration.
- Training and validation loss curves.
- Evaluation metrics per step.
- Checkpoint paths.
- Output artifacts (model files, logs, reports).

```bash
adf run log-metric --run-id <id> --metric "accuracy=0.89"
adf run log-loss --run-id <id> --loss 0.023 --step 100
adf run log-eval --run-id <id> --metric "f1=0.92" --step 200
adf run log-artifact --run-id <id> --path "output/model.safetensors"
```

### Artifact Tracking

Artifacts include:

- Model weights (merged, LoRA, GGUF).
- Training configuration files.
- Evaluation results.
- Generated model cards.
- Dataset statistics.
- Log files.

### Run Comparison

```bash
adf compare <run_id_1> <run_id_2> -o comparison.md --format markdown
```

Comparison reports include:

- Side-by-side hyperparameters.
- Loss curve overlays.
- Evaluation metric tables.
- Benchmark score differences.
- Inference speed comparison.

### Model Zoo

The model zoo registers and tags trained models:

```bash
adf register-model my-model --path output/ \
  --run-id <run_id> --tags "qwen2.5" "curriculum" "production"
adf models --tag "production"
```

Models are organized with:

- Name and description.
- Base model reference.
- Training configuration.
- Evaluation metrics.
- Tags for search and filtering.
- Export artifacts.

## Leaderboard

The leaderboard tracks model performance across 13 ranking categories:

### Categories

1. `best_overall` -- Average across all categories.
2. `best_cloudslang` -- CloudSlang generation accuracy.
3. `best_uipath` -- UiPath generation accuracy.
4. `best_langgraph` -- LangGraph generation accuracy.
5. `best_camunda` -- Camunda generation accuracy.
6. `best_temporal` -- Temporal generation accuracy.
7. `best_crewai` -- CrewAI generation accuracy.
8. `best_openai_agents` -- OpenAI Agents SDK accuracy.
9. `best_beginner` -- Performance on BEGINNER tasks.
10. `best_intermediate` -- Performance on INTERMEDIATE tasks.
11. `best_advanced` -- Performance on ADVANCED tasks.
12. `best_expert` -- Performance on EXPERT tasks.
13. `best_latency` -- Fastest inference.

### Automatic Rankings

```bash
adf leaderboard init
adf leaderboard add --model my-model --score 0.89
adf leaderboard show --top-k 10
adf leaderboard export -o leaderboard --format html
```

### Leaderboard Integration

The leaderboard is automatically updated when:

- A training run completes with evaluation results.
- A benchmark suite finishes.
- A model is registered with metrics.

## Report Generation

### Experiment Reports

```bash
adf reports generate experiment --run-id <id> -o experiment_report.md
```

### Training Reports

Generated after each training run:

- Configuration summary.
- Dataset statistics.
- Curriculum stage results.
- Learning curves.
- Evaluation results.
- Benchmark scores.
- Model card preview.

### Evaluation Reports

```bash
adf reports generate evaluation --run-id <id> -o eval_report.md
```

Includes:

- Per-backend accuracy breakdown.
- Per-difficulty performance.
- Error type distribution.
- Sample generations with analysis.
- Comparison with previous runs.

## End-to-End Example

```bash
# 1. Generate dataset
adf generate -n 100000 -o dataset/raw.jsonl

# 2. Build production dataset
adf build-production manifest.yaml -o dataset/

# 3. Train model
adf train --dataset-dir dataset/ -o output/ \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --batch-size 2 --grad-accum 4 \
  --lr 2e-5 --epochs 3

# 4. Evaluate
adf evaluate-model output/checkpoint-1000 -o evaluation/

# 5. Export for inference
adf merge-lora output/checkpoint-1000 -o merged/
adf export-gguf merged/ -o gguf/ --quant q4_k_m

# 6. Run inference
adf inference gguf/automation-slm.Q4_K_M.gguf "Create a workflow..."
```
