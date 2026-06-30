# Examples

This page provides 10 practical walkthroughs demonstrating the Automation Dataset Factory's capabilities. Each example covers a real-world use case from data generation through model deployment.

## Example 1: Generate a 10K Workflow Dataset

Generate a balanced dataset of 10,000 synthetic automation workflows for general use.

```bash
# Step 1: Generate 10,000 workflows with default settings
adf generate -n 10000 -o datasets/training.jsonl

# Expected output:
# Generating 10000 workflows (strategy=balanced, seed=42)...
# Generated 10000 workflows in 19.23s (520 wf/s)
#   Valid: 9520, Repaired: 420, Failed: 60
#   Deduped: 180
#   Output: datasets/training.jsonl
```

**Explanation:**
- The `balanced` strategy mixes template-based, mutation-based, and planning-based generation for diversity.
- Default domains cover cloud, devops, security, and monitoring.
- Validation and repair are enabled by default to ensure quality.
- Deduplication removes identical workflow signatures.

```bash
# Step 2: View statistics
adf stats datasets/training.jsonl

# Step 3: Preview a workflow
adf preview datasets/training.jsonl --format mermaid
```

**Result:** `datasets/training.jsonl` contains 10,000 IR workflow records suitable for downstream dataset building.

## Example 2: Build an SFT Dataset from Generated Workflows

Convert the generated workflows into instruction fine-tuning records.

```bash
# Step 1: Generate workflows (if not already done)
adf generate -n 10000 -o datasets/raw.jsonl

# Step 2: Run the full V13 pipeline
adf curriculum datasets/raw.jsonl -o datasets/curriculum_assigned.jsonl
adf quality datasets/curriculum_assigned.jsonl -o datasets/quality_filtered.jsonl \
  --threshold 0.4
adf deduplicate datasets/quality_filtered.jsonl -o datasets/deduped.jsonl
adf balance datasets/deduped.jsonl -o datasets/sft_balanced.jsonl \
  --dimensions domain difficulty

# Or use V21 builder for single command
adf build-sft -i datasets/raw.jsonl -o datasets/sft.jsonl \
  --quality-threshold 0.4 --curriculum --balancing \
  --target-per-class 500
```

**Explanation:**
- Curriculum assignment tags each record with BEGINNER through EXPERT levels.
- Quality scoring filters low-quality records below the threshold.
- Deduplication removes redundant instruction-output pairs.
- Balancing ensures even coverage across domains and difficulty levels.
- The V21 builder combines all steps into one command.

**Result:** `datasets/sft.jsonl` contains instruction-input-output tuples for supervised fine-tuning.

## Example 3: Ingest a GitHub Repository and Extract Knowledge

Extract automation knowledge from a real repository and convert to SFT records.

```bash
# Step 1: Ingest the repository (streaming)
adf ingest https://github.com/CloudSlang/cloud-slang-content.git \
  -o datasets/corpus_sft.jsonl -w 4

# Expected output:
# Processing 1 repositories with 4 workers...
# [1/1] https://github.com/CloudSlang/cloud-slang-content.git
#   Fetched in 12.3s
#   Scanned 342 files
#   Detected: cloudslang (0.95)
#   Extracted 23 workflows
#   Generated 156 SFT records
#   Stored: 3.2 MB
#   Cleaned up
# Total: 156 records in 18.7s (8.3 rec/s)
```

```bash
# Step 2: Extract knowledge from the same repo
adf extract-knowledge /path/to/cloned/repo \
  -o datasets/knowledge_sft.jsonl \
  --max-apis 50 --max-errors 100

# Expected output:
# Extraction complete:
#   APIs found: 28
#   Patterns found: 15
#   Errors found: 42
#   Configs found: 12
#   Documentation sections: 35
#   Examples found: 8
#   Total SFT records: 140
```

```bash
# Step 3: Build ontology
adf build-ontology /path/to/cloned/repo -o ontology.yaml
```

**Explanation:**
- The corpus builder detects automation technologies automatically.
- Workflow extraction finds existing workflow definitions in the repository.
- Knowledge extraction analyzes source code for API calls, patterns, error handling, and documentation.
- The ontology builder creates a domain-specific action/entity model.

**Result:** Corpus SFT records from real automation code plus structured knowledge for training.

## Example 4: Train a Model with Curriculum Learning

Fine-tune a Qwen2.5-7B model using curriculum learning from simple to complex examples.

```bash
# Step 1: Prepare the dataset
adf build-sft -n 50000 -o datasets/sft.jsonl \
  --curriculum --quality-threshold 0.5

# Step 2: Train with curriculum learning
adf train --dataset-dir datasets/ -o output/ \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --max-seq-length 8192 \
  --batch-size 2 --grad-accum 4 \
  --lr 2e-5 --epochs 3 \
  --hardware rtx_4090
```

**Training Progress (expected):**

```
Epoch 1/3 (BEGINNER):
  Train Loss: 0.4523
  Val Loss: 0.3987
  Accuracy: 0.842

Epoch 2/3 (INTERMEDIATE + ADVANCED):
  Train Loss: 0.3121
  Val Loss: 0.2876
  Accuracy: 0.891

Epoch 3/3 (ADVANCED + EXPERT):
  Train Loss: 0.2345
  Val Loss: 0.2213
  Accuracy: 0.923
```

```bash
# Step 3: Evaluate
adf evaluate-model output/checkpoint-1000 -o evaluation/

# Step 4: Export for inference
adf merge-lora output/checkpoint-1000 -o merged/
adf export-gguf merged/ -o gguf/ --quant q4_k_m
```

**Explanation:**
- Curriculum learning trains on easier examples first, then harder ones.
- This improves convergence and final accuracy compared to random order.
- The Unsloth trainer handles LoRA/QLoRA configuration automatically.
- Hardware profiles auto-configure batch sizes for optimal GPU utilization.

**Result:** A fine-tuned automation model ready for inference and deployment.

## Example 5: Run the Evaluation Flywheel

Improve model quality through automated evaluation, error analysis, and regeneration.

```bash
# Step 1: Run initial evaluation
adf evaluate --model-path output/merged \
  --dataset eval.jsonl \
  -o flywheel/iteration_1/evaluation

# Step 2: Analyze errors
adf analyze-errors flywheel/iteration_1/evaluation/results.json \
  -o flywheel/iteration_1/error_analysis

# Step 3: Mine hard examples
adf hard-examples flywheel/iteration_1/evaluation/results.json \
  -o flywheel/iteration_1/hard_examples

# Step 4: Regenerate data targeting weaknesses
adf regenerate flywheel/iteration_1/error_analysis \
  --dataset train.jsonl \
  -o flywheel/iteration_1/regenerated

# Step 5: Retrain
adf train --dataset-dir flywheel/iteration_1/regenerated/ \
  -o flywheel/iteration_1/model

# Or run the full automated flywheel
adf flywheel --model-path output/merged \
  --eval-dataset eval.jsonl \
  --train-dataset train.jsonl \
  -o flywheel/ --max-iterations 5
```

**Expected Iteration Progress:**

```
Iteration 1: Accuracy 82.3%
Iteration 2: Accuracy 85.1% (+2.8%)
Iteration 3: Accuracy 86.4% (+1.3%)
Iteration 4: Accuracy 86.9% (+0.5%)
Iteration 5: Accuracy 87.1% (+0.2%) -- converged
```

**Explanation:**
- The flywheel automatically identifies model weaknesses from evaluation.
- Error analysis categorizes failure types (e.g., missing error handling, wrong syntax).
- Hard example mining extracts the most informative failures.
- Regeneration creates new training data targeting the identified weaknesses.
- The cycle repeats until improvement plateaus.

**Result:** Continuously improving model accuracy through automated data augmentation.

## Example 6: Build a DPO Preference Dataset

Create a preference dataset for Direct Preference Optimization training.

```bash
# Step 1: Generate base workflows
adf generate -n 5000 -o datasets/base_workflows.jsonl

# Step 2: Build DPO dataset
adf build-dpo -i datasets/base_workflows.jsonl \
  -o datasets/dpo.jsonl \
  --quality-threshold 0.6
```

**Record structure (from DPO dataset):**

```json
{
  "id": "a1b2c3d4",
  "task": "Generate workflow for cloud provisioning",
  "difficulty": "INTERMEDIATE",
  "domain": "cloud",
  "chosen": "<correct CloudSlang YAML with retry logic>",
  "rejected": "<incorrect CloudSlang YAML without error handling>",
  "instruction": "Create an automation workflow that provisions an EC2 instance with retry on failure",
  "metadata": {
    "backend": "cloudslang",
    "rejection_reason": "missing_error_handling",
    "complexity": 0.55
  }
}
```

**Explanation:**
- The DPO builder generates pairs of correct and incorrect solutions for the same task.
- Rejection reasons are tagged for analysis (missing error handling, wrong syntax, etc.).
- Chosen solutions pass all validation; rejected ones fail specific checks.
- The resulting dataset trains models to prefer correct over incorrect outputs.

**Result:** A preference dataset for DPO training with 5,000 chosen/rejected pairs.

## Example 7: Compare Experiment Runs

Track and compare multiple training experiments.

```bash
# Step 1: Create experiments
adf experiment create --name "lora-rank-ablation" \
  --description "Compare LoRA rank 8 vs 16 vs 32"
adf experiment create --name "curriculum-ablation" \
  --description "Compare with and without curriculum learning"

# Step 2: Start runs for experiment 1
EXPERIMENT_ID=$(adf experiment list | grep "lora-rank-ablation" | awk '{print $1}')

# Run 1: LoRA rank 8
adf run start --experiment-id $EXPERIMENT_ID \
  --run-id "lora-r8" --base-model "Qwen2.5-7B" \
  --config '{"lora_r": 8, "batch_size": 2, "lr": 2e-5}'
adf train --dataset-dir datasets/ -o runs/lora-r8/ \
  --lora-r 8 --no-curriculum --no-gguf
adf run finish --experiment-id $EXPERIMENT_ID --run-id "lora-r8"
adf run log-metric --run-id "lora-r8" --metric "accuracy=0.85"

# Run 2: LoRA rank 16
adf run start --experiment-id $EXPERIMENT_ID \
  --run-id "lora-r16" --base-model "Qwen2.5-7B" \
  --config '{"lora_r": 16, "batch_size": 2, "lr": 2e-5}'
adf train --dataset-dir datasets/ -o runs/lora-r16/ \
  --lora-r 16 --no-curriculum --no-gguf
adf run finish --experiment-id $EXPERIMENT_ID --run-id "lora-r16"
adf run log-metric --run-id "lora-r16" --metric "accuracy=0.89"

# Run 3: LoRA rank 32
adf run start --experiment-id $EXPERIMENT_ID \
  --run-id "lora-r32" --base-model "Qwen2.5-7B" \
  --config '{"lora_r": 32, "batch_size": 2, "lr": 2e-5}'
adf train --dataset-dir datasets/ -o runs/lora-r32/ \
  --lora-r 32 --no-curriculum --no-gguf
adf run finish --experiment-id $EXPERIMENT_ID --run-id "lora-r32"
adf run log-metric --run-id "lora-r32" --metric "accuracy=0.91"

# Step 3: Compare results
adf compare lora-r8 lora-r16 lora-r32 -o comparison.md

# Expected comparison output:
# | Metric               | lora-r8 | lora-r16 | lora-r32 |
# |----------------------|---------|----------|----------|
# | Accuracy             | 0.85    | 0.89     | 0.91     |
# | Training Time (min)  | 45      | 52       | 68       |
# | GPU Memory (GB)      | 6.2     | 6.8      | 8.1      |
# | Model Size (MB)      | 32      | 64       | 128      |
```

**Explanation:**
- Experiments group related runs for organized comparison.
- Each run logs hyperparameters, metrics, loss curves, and artifacts.
- The compare command generates side-by-side reports.
- The leaderboard automatically ranks runs by performance.

**Result:** A comparison report showing the trade-off between LoRA rank, accuracy, and resource usage.

## Example 8: Export Model to GGUF and Run Inference

Export a trained model to GGUF format for efficient inference.

```bash
# Step 1: Merge LoRA adapters (if using LoRA)
adf merge-lora output/checkpoint-1000 -o merged/ --half

# Expected output:
# Merging LoRA adapters from output/checkpoint-1000...
# Base model: Qwen2.5-7B
# Adapter rank: 16
# Merged model saved to merged/
#   Size: 13.5 GB (16-bit)
```

```bash
# Step 2: Export to GGUF
adf export-gguf merged/ -o gguf/ --quant q4_k_m

# Expected output:
# Loading model from merged/...
# Quantizing to q4_k_m...
# GGUF model saved to gguf/automation-slm.Q4_K_M.gguf
#   Size: 4.2 GB
```

```bash
# Step 3: Run inference
# Single prompt
adf inference gguf/automation-slm.Q4_K_M.gguf \
  "Create a CloudSlang workflow to provision an EC2 instance"

# Interactive mode
adf inference gguf/automation-slm.Q4_K_M.gguf --interactive

# Chat mode
adf inference gguf/automation-slm.Q4_K_M.gguf --chat

# Benchmark latency
adf inference gguf/automation-slm.Q4_K_M.gguf \
  "Create a workflow" --benchmark-latency
```

**Example inference output:**

```yaml
namespace: automation.ec2

flow:
  name: provision_instance
  inputs:
    - instance_type: t2.micro
    - region: us-east-1
  workflow:
    - authenticate:
        do: aws.auth
    - validate_inputs:
        do: validate.params
    - create_instance:
        do: ec2.run_instances
        with:
          image_id: ami-0c55b159cbfafe1f0
          instance_type: ${instance_type}
          min_count: 1
          max_count: 1
    - wait_for_running:
        do: ec2.wait_until_running
```

**Explanation:**
- Merging LoRA adapters creates a single model file without separate adapters.
- GGUF quantization reduces model size by 4x with minimal quality loss.
- Multiple inference modes support batch, interactive, and chat use cases.
- The latency benchmark measures tokens/second for performance tuning.

**Result:** A 4.2 GB GGUF model file ready for deployment with llama.cpp or other GGUF-compatible runners.

## Example 9: Build a Production Dataset from Manifest

Process multiple repositories using a manifest file for production-scale builds.

```bash
# Step 1: Create a manifest file
cat > manifest.yaml << 'EOF'
repositories:
  - url: https://github.com/CloudSlang/cloud-slang-content.git
    source: git
    technologies:
      - cloudslang
    max_records: 500

  - url: https://github.com/user/uipath-workflows.git
    source: git
    technologies:
      - uipath
    max_records: 300

  - url: /data/local/automation-repos/ansible-playbooks
    source: local
    technologies:
      - ansible
    max_records: 400

output_dir: production_dataset
workspace: workspace/production
checkpoint_path: checkpoints/production
EOF
```

```bash
# Step 2: Build production dataset
adf build-production manifest.yaml -o production_dataset/ \
  --shard-size 5000 --quality-threshold 0.3 \
  --test-ratio 0.1 --val-ratio 0.1

# Expected output:
# Production build started (manifest: manifest.yaml)
# Processing 3 repositories...
# [1/3] cloud-slang-content (cloudslang): 412 records
# [2/3] uipath-workflows (uipath): 285 records
# [3/3] ansible-playbooks (ansible): 380 records
# Total: 1,077 records
# Deduplication: removed 23 duplicates
#
# Splitting: train=844, val=108, test=107
# Sharding (shard_size=5000):
#   train/: shard_00001.jsonl (844 records)
#   val/: shard_00001.jsonl (108 records)
#   test/: shard_00001.jsonl (107 records)
#
# Exporting: jsonl, parquet
# Verification: all shards valid
# Report: production_dataset/report.json
```

```bash
# Step 3: Verify and inspect
adf verify-production production_dataset/
adf report-production production_dataset/
adf stats production_dataset/train/train_shard_00001.jsonl
```

**Explanation:**
- Manifest files specify repository sources with per-repo configuration.
- The production pipeline processes repos in parallel and streams results.
- Sharding splits large datasets into manageable chunks.
- Train/val/test splits are stratified for representative evaluation.
- Multi-format export produces both JSONL (debugging) and Parquet (training).

**Result:** A production-ready, verified, split, and sharded dataset in multiple formats.

## Example 10: Custom Benchmark Evaluation

Create and run a custom evaluation benchmark targeting specific automation capabilities.

```bash
# Step 1: Generate custom benchmark datasets
adf build-benchmark -n 500 -o custom_benchmarks/ \
  --benchmarks planning repair execution \
  --domains kubernetes security

# Expected output:
# Generating benchmark datasets...
#   planning: 200 workflows
#   repair: 150 workflows
#   execution: 150 workflows
# Saved to custom_benchmarks/
```

```bash
# Step 2: Filter by specific criteria
# Extract only EXPERT difficulty Kubernetes benchmarks
adf curriculum custom_benchmarks/execution.jsonl \
  -o custom_benchmarks/expert_k8s.jsonl \
  --level EXPERT
```

```bash
# Step 3: Run custom evaluation
adf evaluate --model-path output/merged \
  --dataset custom_benchmarks/expert_k8s.jsonl \
  -o custom_eval/k8s_expert/

# Step 4: Analyze results
adf analyze-errors custom_eval/k8s_expert/results.json \
  -o custom_eval/k8s_expert/analysis/

# Step 5: Add to leaderboard
adf leaderboard add --model "my-model" \
  --score 0.78 --category best_expert
```

**Custom Evaluation Output:**

```
=== Custom Benchmark: Expert Kubernetes ===
Backend: CloudSlang
Samples: 150
Accuracy: 0.78 (117/150)
Syntax Validity: 0.95
Instruction Following: 0.82

Error Breakdown:
  Missing persistent volume claim: 12 cases (8.0%)
  Incorrect service type: 8 cases (5.3%)
  Missing namespace isolation: 7 cases (4.7%)
  Incorrect resource limits: 6 cases (4.0%)

Recommendations:
  - Add more k8s-specific training data for persistent volumes
  - Include service type examples in curriculum
  - Generate targeted regeneration for namespace patterns
```

**Explanation:**
- Custom benchmarks target specific domains, difficulties, or capabilities.
- The benchmark builder creates varied test sets for planning, repair, execution, and other tasks.
- Evaluation produces detailed breakdowns by error type.
- Results can be added to the leaderboard for tracking across experiments.
- Error analysis guides targeted dataset improvements.

**Result:** A custom benchmark evaluating expert-level Kubernetes workflow generation with actionable improvement recommendations.
