# Comprehensive CLI Examples

## Generation Commands

### Basic Generation

```bash
# Generate 10K workflows with default settings
adf generate -n 10000 -o dataset.jsonl

# Generate 50K workflows with specific seed
adf generate -n 50000 -o training.jsonl -s 1234

# Generate with custom batch size for memory-constrained environments
adf generate -n 50000 -o dataset.jsonl --batch 50
```

### Strategy Variants

```bash
# Balanced strategy (combines template, mutation, and planning)
adf generate -n 20000 -o balanced.jsonl --strategy balanced

# Template only (fastest, lowest diversity)
adf generate -n 20000 -o template_only.jsonl --strategy template_only

# Mutation only (starts from templates and mutates)
adf generate -n 20000 -o mutation_only.jsonl --strategy mutation_only

# Planning only (highest diversity, slowest)
adf generate -n 20000 -o planning_only.jsonl --strategy planning_only
```

### Domain-Specific Generation

```bash
# Single domain
adf generate -n 5000 -o kubernetes.jsonl --domains kubernetes

# Multiple domains
adf generate -n 10000 -o infra.jsonl --domains cloud_compute cloud_networking cloud_storage

# Security and monitoring
adf generate -n 5000 -o security.jsonl --domains security_operations monitoring_incident

# Database and FinOps
adf generate -n 5000 -o enterprise.jsonl --domains database finops itsm_servicenow
```

### Disable Validation/Repair/Dedup

```bash
# Fast generation without validation
adf generate -n 50000 -o fast.jsonl --no-validate

# Generate without repair
adf generate -n 50000 -o norepair.jsonl --no-repair

# Keep duplicates (for diversity analysis)
adf generate -n 50000 -o with_dupes.jsonl --no-dedup

# Minimal validation (disable all three)
adf generate -n 100000 -o raw.jsonl --no-validate --no-repair --no-dedup
```

### Output Format Options

```bash
# JSONL (default)
adf generate -n 10000 -o data.jsonl -f jsonl

# Parquet
adf generate -n 10000 -o data.parquet -f parquet

# CSV
adf generate -n 10000 -o data.csv -f csv

# SQLite
adf generate -n 10000 -o data.db -f sqlite
```

### Validation and Preview

```bash
# Validate a dataset
adf validate dataset.jsonl

# Preview a single record in different formats
adf preview dataset.jsonl --format text
adf preview dataset.jsonl --format mermaid
adf preview dataset.jsonl --format graphviz
```

### Sample and Benchmark

```bash
# Generate a small sample for testing
adf sample -n 100 -o sample.jsonl --strategy balanced

# Benchmark generation throughput
adf benchmark -n 10000
# Expected: Benchmark: 10000 workflows in 1.72s (5813 wf/s)
```

### Export and Conversion

```bash
# Export between formats
adf export data.jsonl -o data.parquet -f parquet
adf export data.parquet -o data.csv -f csv
adf export data.csv -o data.db -f sqlite

# Get dataset statistics
adf stats dataset.jsonl
adf stats sft_records.jsonl  # SFT-specific stats

# Visualize as Mermaid diagram
adf visualize dataset.jsonl -o workflow.mmd
```

## Pipeline Commands

### Dataset Builders

```bash
# Build SFT from workflow IR
adf build-sft -i workflows.jsonl -n 50000 -o sft.jsonl \
  --quality-threshold 0.5 --curriculum --deduplication

# Build DPO preference pairs
adf build-dpo -i workflows.jsonl -n 50000 -o dpo.jsonl \
  --quality-threshold 0.5

# Build ORPO dataset
adf build-orpo -i workflows.jsonl -n 50000 -o orpo.jsonl

# Build KTO dataset
adf build-kto -i workflows.jsonl -n 50000 -o kto.jsonl

# Build GRPO with group rewards
adf build-grpo -i workflows.jsonl -n 50000 -o grpo.jsonl \
  --quality-threshold 0.6

# Build RLVR reasoning dataset
adf build-rlvr -i workflows.jsonl -n 50000 -o rlvr.jsonl

# Build evaluation benchmark dataset
adf build-eval -i workflows.jsonl -n 10000 -o eval.jsonl
```

### Build Benchmarks

```bash
# Build all benchmark types
adf build-benchmark -n 200 -o benchmarks --benchmarks all

# Build specific benchmarks
adf build-benchmark -n 100 -o benchmarks/planning --benchmarks planning
adf build-benchmark -n 100 -o benchmarks/repair --benchmarks repair
adf build-benchmark -n 100 -o benchmarks/translation --benchmarks translation
adf build-benchmark -n 100 -o benchmarks/optimization --benchmarks optimization
adf build-benchmark -n 100 -o benchmarks/execution --benchmarks execution

# Build with domain constraints
adf build-benchmark -n 50 -o benchmarks/k8s --benchmarks planning execution \
  --domains kubernetes
```

### Curriculum, Quality, and Balancing

```bash
# Assign curriculum levels
adf curriculum input.jsonl -o curriculum.jsonl

# Filter to a single level
adf curriculum input.jsonl -o beginner.jsonl --level BEGINNER
adf curriculum input.jsonl -o advanced.jsonl --level ADVANCED

# Quality filter with thresholds
adf quality input.jsonl -o filtered.jsonl --threshold 0.5
adf quality input.jsonl -o strict.jsonl --threshold 0.8
adf quality input.jsonl -o filtered.jsonl --min-instruction-len 50 --max-instruction-len 1024

# Deduplication
adf deduplicate input.jsonl -o deduped.jsonl

# Balance across dimensions
adf balance input.jsonl -o balanced.jsonl \
  --dimensions domain difficulty task_family
adf balance input.jsonl -o balanced.jsonl --target-per-class 10000
```

### Packaging

```bash
# Package to multiple formats
adf package dataset.jsonl -o packaged --formats jsonl parquet sqlite duckdb arrow

# Split by metadata dimension
adf package dataset.jsonl -o split --split-by backend
adf package dataset.jsonl -o split --split-by domain
adf package dataset.jsonl -o split --split-by difficulty
```

## Corpus Commands

### Ingestion

```bash
# Ingest from repo list file
adf ingest repos.txt -o corpus.jsonl -w 8

# Ingest with config YAML
adf ingest repos.txt --config corpus_config.yaml

# Ingest single repo directly
adf ingest https://github.com/example/repo -o single.jsonl

# Ingest with technology filtering
adf ingest repos.txt --enabled-technologies cloudslang terraform kubernetes

# Ingest with disk limits
adf ingest repos.txt --max-size-gb 100 --max-repo-gb 5 --shallow 3
```

### Crawl Single Repository

```bash
# Print to stdout
adf crawl https://github.com/ansible/ansible-examples

# Save to file
adf crawl /path/to/local/repo --source local -o records.jsonl

# From ZIP file
adf crawl archive.zip --source zip -o records.jsonl --max-records 100
```

### Resume and Checkpoint

```bash
# Resume interrupted ingestion
adf resume repos.txt --checkpoint checkpoints/corpus

# View checkpoint status
adf checkpoint show --checkpoint checkpoints/corpus

# Clear checkpoint
adf checkpoint clear --checkpoint checkpoints/corpus

# Prune old checkpoints
adf checkpoint prune --checkpoint checkpoints/corpus --keep 5
```

### Analyze and Clean

```bash
# Analyze repository structure and technologies
adf analyze /path/to/repo
adf analyze /path/to/repo --technologies cloudslang terraform
adf analyze /path/to/repo --verbose

# Clean workspace
adf clean --workspace workspace/corpus
adf clean --workspace workspace/corpus --all

# Show storage stats
adf storage --workspace workspace/corpus
adf storage --workspace workspace/corpus --verbose
```

## Knowledge Commands

### Extraction

```bash
# Extract all knowledge types
adf extract-knowledge /path/to/repo -o knowledge.jsonl

# Extract with limits
adf extract-knowledge /path/to/repo -o knowledge.jsonl \
  --max-apis 200 --max-errors 500 --max-examples 100

# Skip specific extractors
adf extract-knowledge /path/to/repo -o knowledge.jsonl --no-api
adf extract-knowledge /path/to/repo -o knowledge.jsonl --no-patterns --no-errors
adf extract-knowledge /path/to/repo -o knowledge.jsonl --no-configs --no-docs --no-examples
```

### Individual Extractors

```bash
# Extract only APIs
adf extract-api /path/to/repo -o api.jsonl

# Extract only patterns
adf extract-patterns /path/to/repo -o patterns.jsonl

# Extract only errors
adf extract-errors /path/to/repo -o errors.jsonl
```

### Ontology Building

```bash
# Build as YAML
adf build-ontology /path/to/repo -o ontology.yaml

# Build as JSON
adf build-ontology /path/to/repo -o ontology.json --format json
```

### Production Builder

```bash
# Build production dataset from manifest
adf build-production manifest.yaml -o dataset \
  --shard-size 5000 --quality-threshold 0.4 --seed 42

# With format selection
adf build-production manifest.yaml -o dataset --format jsonl parquet

# Resume production build
adf resume-production manifest.yaml -o dataset --checkpoint checkpoints/production

# Verify production shards
adf verify-production dataset/

# Generate production report
adf report-production dataset/ --intermediate dataset/intermediate.jsonl
```

### Tokenize and Split

```bash
# Tokenize a file
adf tokenize dataset.jsonl -o stats.json

# Tokenize a sharded directory
adf tokenize dataset/train/

# Create train/val/test splits
adf split dataset.jsonl -o splits --train-ratio 0.8 --val-ratio 0.1

# Split with sharding
adf split dataset.jsonl -o splits --shard-size 5000
```

## Training Commands

### Orchestrated Training

```bash
# Full training pipeline
adf train --dataset-dir dataset -o output \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  --model-type Qwen2.5 \
  --max-seq-length 8192 \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 3e-5 \
  --epochs 3 \
  --lora-r 32

# Resume from checkpoint
adf train --dataset-dir dataset -o output --resume

# Disable curriculum, eval, benchmark, or GGUF
adf train --dataset-dir dataset -o output --no-curriculum
adf train --dataset-dir dataset -o output --no-eval
adf train --dataset-dir dataset -o output --no-benchmark
adf train --dataset-dir dataset -o output --no-gguf

# Full precision (no 4-bit)
adf train --dataset-dir dataset -o output --no-4bit

# Full fine-tuning (no LoRA)
adf train --dataset-dir dataset -o output --no-lora

# Hardware-specific profiles
adf train --dataset-dir dataset -o output --hardware colab
adf train --dataset-dir dataset -o output --hardware rtx_4090
adf train --dataset-dir dataset -o output --hardware a100_80gb

# Resume interrupted training
adf resume-training --checkpoint-dir checkpoints/trainer -o output

# Different model architectures
adf train --dataset-dir dataset -o output --model unsloth/Llama-3.2-3B-bnb-4bit --model-type Llama3
adf train --dataset-dir dataset -o output --model unsloth/Mistral-7B-bnb-4bit --model-type Mistral
adf train --dataset-dir dataset -o output --model unsloth/Phi-3-medium-4k-instruct-bnb-4bit --model-type Phi
adf train --dataset-dir dataset -o output --model unsloth/gemma-2-9b-bnb-4bit --model-type Gemma
```

### Evaluation and Benchmark

```bash
# Evaluate trained model
adf evaluate-model output/merged --dataset dataset/test -o evaluation

# Benchmark on automation tasks
adf benchmark-model output/merged -o benchmark --samples 100

# V19 multi-backend evaluation
adf evaluate --model-path output/merged --dataset eval_dataset.jsonl -o eval_v19 \
  --backends planning repair translation execution

# Analyze evaluation errors
adf analyze-errors eval_v19/evaluation_result.json -o error_analysis

# Mine hard examples
adf hard-examples eval_v19/evaluation_result.json -o hard_examples

# Targeted data regeneration
adf regenerate error_analysis/error_analysis.json --dataset dataset.jsonl -o regenerated
```

### Export and Inference

```bash
# Merge LoRA adapters
adf merge-lora output/lora -o output/merged --half

# Export to GGUF
adf export-gguf output/merged -o export --quant q4_k_m
adf export-gguf output/merged -o export --quant q8_0

# Full model export
adf export-model output/merged -o export --tokenizer output/tokenizer

# Generate model card
adf model-card -o model_card --name "automation-slm-v1" \
  --base-model "unsloth/Qwen2.5-7B-bnb-4bit" \
  --description "Fine-tuned for automation workflow generation"

# Run single inference
adf inference output/gguf/model.gguf "Generate a deployment workflow"

# Interactive inference
adf inference output/gguf/model.gguf --interactive

# Chat mode
adf inference output/gguf/model.gguf --chat --temperature 0.7

# Instruction mode
adf inference output/gguf/model.gguf "Create EC2 workflow" --instruction

# Latency benchmark
adf inference output/gguf/model.gguf --benchmark-latency
```

## Experiment Commands

### Experiment Management

```bash
# Create experiment
adf experiment create --name "lora-r16-vs-r32" \
  --description "Compare LoRA rank 16 vs 32 on Qwen2.5-7B" \
  --tags lora qwen2.5 comparison

# Show experiment details
adf experiment show --id <experiment-id>

# List all experiments
adf experiment list
adf experiments

# Update experiment
adf experiment update --id <experiment-id> --name "updated-name" \
  --tags lora qwen2.5 v2

# Archive/restore experiment
adf experiment archive --id <experiment-id>
adf experiment restore --id <experiment-id>
```

### Run Management

```bash
# Start a training run
adf run start --experiment-id <exp-id> \
  --base-model unsloth/Qwen2.5-7B-bnb-4bit \
  --config train_config.json

# Finish a run
adf run finish --run-id <run-id> --status completed

# List runs
adf run list --experiment-id <exp-id>

# Show run details
adf run show --run-id <run-id>

# Log metrics during training
adf run log-metric --run-id <run-id> --metric accuracy=0.8345 --step 48000
adf run log-loss --run-id <run-id> --loss 0.2876 --step 48000
adf run log-eval --run-id <run-id> --metric perplexity=1.2345,bleu=0.7214 --step 48000

# Log artifacts and checkpoints
adf run log-artifact --run-id <run-id> --path output/merged
adf run log-checkpoint --run-id <run-id> --path checkpoints/trainer/step_48000 --step 48000
```

### Comparison and Ranking

```bash
# Compare multiple runs
adf compare <run-id-1> <run-id-2> <run-id-3> \
  -o comparison.md --format markdown
adf compare <run-id-1> <run-id-2> -o comparison.html --format html
adf compare <run-id-1> <run-id-2> -o comparison.json --format json

# Leaderboard operations
adf leaderboard init
adf leaderboard add --model automation-slm-v1 --score 0.8345
adf leaderboard show
adf leaderboard rankings --category best_overall --top-k 10
adf leaderboard export -o leaderboard --format html
```

### Model and Dataset Registration

```bash
# Register a model in the zoo
adf register-model automation-slm-v1 \
  --path output/merged \
  --run-id <run-id> \
  --base-model unsloth/Qwen2.5-7B-bnb-4bit \
  --tags production v1 automation

# Register model with metrics
adf register-model automation-slm-v1 \
  --path output/merged \
  --metrics '{"accuracy": 0.8345, "perplexity": 1.3321}'

# Register dataset
adf register-dataset dataset/train/train_00000.jsonl --db datasets/index.db --scan

# List models
adf models --models-dir models
adf models --models-dir models --tag production
adf models --models-dir models --stats

# Publish model
adf publish automation-slm-v1 output/merged \
  --run-id <run-id> \
  --tags production v1
```

### V19 Automation Flywheel

```bash
# Run the data flywheel for iterative improvement
adf flywheel --model-path output/merged \
  --eval-dataset eval_data.jsonl \
  --train-dataset train_data.jsonl \
  -o flywheel \
  --max-iterations 10

# Resume flywheel from checkpoint
adf flywheel --model-path output/merged \
  -o flywheel \
  --resume checkpoints/flywheel
```

## Workflow Replay

```bash
# Record operations
adf replay record

# Export replay records
adf replay export

# Load replay records
adf replay load
```
