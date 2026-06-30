# Example: Train an SLM on Automation Workflows

This guide walks through the complete training pipeline: from raw workflow generation through SFT dataset building, training, evaluation, GGUF export, and inference.

## Prerequisites

Ensure the package is installed with training extras:

```bash
pip install automation-dataset-factory
pip install unsloth[colab-new] torch xformers trl peft accelerate bitsandbytes
```

## Step 1: Generate a Workflow Dataset

Create 100,000 workflow IR records as the raw material:

```bash
adf generate -n 100000 -o datasets/workflows.jsonl \
  --strategy balanced --seed 42
```

Expected output:

```
Generating 100000 workflows (strategy=balanced, seed=42)...
Generated 100000 workflows in 16.72s (5980 wf/s)
  Valid: 99534, Repaired: 433, Failed: 33
  Deduped: 0
  Output: datasets/workflows.jsonl
```

## Step 2: Build SFT Records

Convert the workflow IR into instruction-tuning SFT records:

```bash
adf build-sft -i datasets/workflows.jsonl -n 100000 \
  -o datasets/sft_records.jsonl \
  --quality-threshold 0.4 \
  --curriculum --deduplication --balancing
```

Expected output:

```
Building SFTDatasetBuilder dataset: 100000 workflows
  Quality threshold: 0.4
  Curriculum: True, Dedup: True, Balance: False
  Checkpoint: checkpoints/datasets, Resume: False
  Output: datasets/sft_records.jsonl

Build complete!
  Records emitted: 487323
  Filtered (quality): 12456
  Deduplicated: 2341
  Balanced out: 0
  Skipped (curriculum): 0
  Records/second: 28543.1
  Elapsed: 17.08s
  Output: datasets/sft_records.jsonl
```

## Step 3: Run Quality Pipeline

Apply quality scoring, curriculum assignment, and balancing:

```bash
# Curriculum assignment
adf curriculum datasets/sft_records.jsonl -o datasets/curriculum.jsonl

# Quality filtering
adf quality datasets/curriculum.jsonl -o datasets/quality.jsonl --threshold 0.5

# Deduplication
adf deduplicate datasets/quality.jsonl -o datasets/deduped.jsonl

# Class balancing
adf balance datasets/deduped.jsonl -o datasets/balanced.jsonl \
  --dimensions domain difficulty task_family \
  --target-per-class 20000
```

Expected output for curriculum:

```
Curriculum assigned: 487323/487323 records written to datasets/curriculum.jsonl
  Levels: {'BEGINNER': 0, 'INTERMEDIATE': 0, 'ADVANCED': 0, 'EXPERT': 0} -> check output for distribution
```

Expected output for quality:

```
Quality scoring: 465231/487323 passed (threshold=0.5)
```

Expected output for deduplication:

```
Deduplication: 462890/465231 kept, 2341 removed
```

Expected output for balancing:

```
Balancing: 462890 -> 320000
  Dropped: 142890, Duplicated: 0
  Balanced classes: 24
    BEGINNER:cloud_compute: 13333
    BEGINNER:cloud_networking: 13333
    INTERMEDIATE:devops_pipeline: 13333
    ...
```

## Step 4: Create Train/Validation/Test Splits

```bash
adf split datasets/balanced.jsonl -o dataset \
  --train-ratio 0.8 --val-ratio 0.1 --seed 42 --shard-size 10000
```

Expected output:

```
Splitting: datasets/balanced.jsonl
  Ratios: train=80%, val=10%, test=10%
  Processed 10000 records...
  ...
  Processed 320000 records...

Split complete: 320000 records
  train: 256000 records in 26 shards
  validation: 32000 records in 4 shards
  test: 32000 records in 4 shards
  Total shards: 34
  Output: dataset/
```

## Step 5: Train the Model

Launch training with the production orchestrator:

```bash
adf train --dataset-dir dataset \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --model-type Qwen2.5 \
  --max-seq-length 8192 \
  --batch-size 2 \
  --grad-accum 4 \
  --lr 2e-5 \
  --epochs 3 \
  --lora-r 16 \
  -o output \
  --checkpoint-dir checkpoints/trainer
```

Expected output during training:

```
V18 Training Orchestrator
  Model: unsloth/Qwen2.5-7B-bnb-4bit
  Dataset: dataset/
  Output: output/
  Max Seq Length: 8192
  Batch: 2, Grad Accum: 4
  Epochs: 3, LR: 2e-5

Loading model...
Loading dataset...
Running curriculum...
  Records: 256000
  Stages: 4
Training...
  Epoch 1/3: loss=0.4321, accuracy=0.7234
  Epoch 2/3: loss=0.3215, accuracy=0.8012
  Epoch 3/3: loss=0.2876, accuracy=0.8345
  Steps: 48000
  Training time: 842.3s

Evaluating...
  Perplexity: 1.2345
  Accuracy: 0.8321

Benchmarking...
  Overall Accuracy: 81.23%

Merging LoRA...
  Output: output/merged

Exporting GGUF...
  Quant: q4_k_m
  Output: output/gguf
  Size: 3.9 GB

Generating model card...
Exporting model...
  Export paths: ['merged', 'lora', 'gguf', 'model_card']

Training complete! Output: C:/models/output
```

## Step 6: Monitor Training Progress

View checkpoint state during training:

```bash
adf checkpoint show --checkpoint checkpoints/trainer
```

Expected output:

```
Checkpoint: checkpoints/trainer
  Version: 1
  Timestamp: 2026-06-30T12:34:56
  Completed stages: ['stage_0_BEGINNER', 'stage_1_INTERMEDIATE']
  Current stage: stage_2_ADVANCED
  Global step: 32000
  Best loss: 0.3215
```

## Step 7: Evaluate the Trained Model

```bash
adf evaluate-model output/merged --dataset dataset/test --o evaluation
```

Expected output:

```
Evaluation Results:
  Loss: 0.2876
  Perplexity: 1.3321
  Accuracy: 0.8345
  BLEU: 0.7214
  ROUGE-L: 0.8123
  Exact Match: 0.6543
  pass@1: 0.7821
  Token Accuracy: 0.8921
  Output: evaluation/
```

## Step 8: Benchmark

```bash
adf benchmark-model output/merged --samples 50 -o benchmark
```

Expected output:

```
Benchmark Results:
  Overall Accuracy: 81.23%
  Tasks: 8
  planning: acc=85.23%, latency=142.3ms
  repair: acc=78.45%, latency=156.7ms
  translation: acc=82.10%, latency=138.9ms
  optimization: acc=79.87%, latency=151.2ms
  execution: acc=83.45%, latency=145.6ms
  failure: acc=80.12%, latency=149.8ms
  tool_selection: acc=81.67%, latency=140.1ms
  graph_reasoning: acc=77.89%, latency=162.4ms
  Output: benchmark/
```

## Step 9: Export to GGUF

```bash
adf export-gguf output/merged -o output/gguf --quant q4_k_m
```

Expected output:

```
GGUF Export complete!
  Quant: q4_k_m
  Output: output/gguf/automation-slm-q4_k_m.gguf
  Size: 3984.6 MB
```

## Step 10: Run Inference

Single prompt:

```bash
adf inference output/gguf/automation-slm-q4_k_m.gguf \
  "Generate a CloudSlang workflow to deploy an EC2 instance with security group"
```

Expected output:

```
Prompt: Generate a CloudSlang workflow to deploy an EC2 instance with security group
Response: 
namespace: example.deployment
workflow:
  name: deploy_ec2_with_security_group
  inputs:
    - ami_id
    - instance_type: t3.micro
    - security_group_name
  tasks:
    - create_security_group:
        do:
          ec2.create_security_group:
            group_name: ${ security_group_name }
            description: "Security group for EC2 deployment"
        publish:
          - group_id: ${ response.group_id }
    - launch_instance:
        do:
          ec2.run_instances:
            image_id: ${ ami_id }
            instance_type: ${ instance_type }
            security_group_ids:
              - ${ group_id }
[Tokens: 187, 45.2 tok/s]
```

Interactive mode:

```bash
adf inference output/gguf/automation-slm-q4_k_m.gguf --interactive
```

Chat mode:

```bash
adf inference output/gguf/automation-slm-q4_k_m.gguf "Convert this to Terraform" --chat
```

## Full Automated Pipeline

For a fully automated end-to-end run:

```bash
adf generate -n 100000 -o datasets/workflows.jsonl && \
adf build-sft -i datasets/workflows.jsonl -n 100000 -o datasets/sft.jsonl && \
adf curriculum datasets/sft.jsonl -o datasets/curriculum.jsonl && \
adf quality datasets/curriculum.jsonl -o datasets/quality.jsonl --threshold 0.5 && \
adf deduplicate datasets/quality.jsonl -o datasets/deduped.jsonl && \
adf balance datasets/deduped.jsonl -o datasets/balanced.jsonl && \
adf split datasets/balanced.jsonl -o dataset --train-ratio 0.8 --val-ratio 0.1 && \
adf train --dataset-dir dataset -o output
```
