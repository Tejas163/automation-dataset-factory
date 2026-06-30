# CLI Reference

The `adf` command provides a unified interface to all Automation Dataset Factory functionality. Commands are organized by version, reflecting the layered architecture of the framework.

## Global Flags

| Flag | Description |
|------|-------------|
| `--help` | Show help message and exit |
| `--version` | Show version information |

## Configuration File Support

Many commands accept a `--config` flag pointing to a YAML configuration file. This file can specify any subset of command arguments:

```yaml
# config.yaml
num_workflows: 10000
seed: 42
strategy: balanced
domains:
  - cloud
  - devops
output: dataset.jsonl
```

Usage:

```bash
adf generate --config config.yaml
```

CLI arguments take precedence over config file values.

## V12 Core Commands

### generate

Generate synthetic workflow datasets using the V12 synthesis engine.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-n`, `--num` | int | 10000 | Number of workflows to generate |
| `-s`, `--seed` | int | 42 | Random seed for reproducibility |
| `-o`, `--output` | str | dataset.jsonl | Output file path |
| `-f`, `--format` | str | jsonl | Output format (jsonl, parquet, csv, sqlite) |
| `--strategy` | str | balanced | Generation strategy (balanced, template_only, mutation_only, planning_only) |
| `--domains` | str[] |  | Domains to generate for |
| `--no-validate` | flag |  | Skip validation |
| `--no-repair` | flag |  | Skip repair |
| `--no-dedup` | flag |  | Skip deduplication |
| `--batch` | int | 100 | Batch size for output |
| `--config` | str |  | Config file path |

**Examples:**

```bash
# Generate 10K workflows
adf generate -n 10000 -o dataset.jsonl

# Generate 1M workflows in Parquet format
adf generate -n 1000000 -o production.parquet -f parquet

# Generate with specific domains and strategy
adf generate -n 1000 --strategy balanced --domains cloud devops security
```

### validate

Validate workflow files against IR schema and graph rules.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input workflow file path (required) |

**Example:**

```bash
adf validate dataset.jsonl
```

### export

Convert datasets between formats.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input file path (required) |
| `-o`, `--output` | str |  | Output file path (required) |
| `-f`, `--format` | str | parquet | Output format (jsonl, parquet, csv, sqlite) |

**Example:**

```bash
adf export dataset.jsonl -o dataset.parquet -f parquet
```

### stats

Display dataset statistics.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input file path (required) |
| `--knowledge` | flag |  | Show knowledge-specific statistics |

**Example:**

```bash
adf stats dataset.jsonl
```

### preview

Preview a single workflow in text, Mermaid, or Graphviz format.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input file path (required) |
| `--format` | str | text | Output format (text, mermaid, graphviz) |

**Example:**

```bash
adf preview dataset.jsonl --format mermaid
```

### visualize

Generate workflow visualization image.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input file path (required) |
| `-o`, `--output` | str |  | Output image path |

**Example:**

```bash
adf visualize dataset.jsonl -o workflow.png
```

### benchmark

Benchmark generation speed.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-n`, `--num` | int | 1000 | Number of workflows |
| `-s`, `--seed` | int | 42 | Random seed |

**Example:**

```bash
adf benchmark -n 5000
```

### replay

Replay engine operations from recorded trace.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `action` | str |  | Action (record, export, load) |

**Example:**

```bash
adf replay record
adf replay export
```

### sample

Sample a small dataset.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-n`, `--num` | int | 10 | Number of samples |
| `-o`, `--output` | str | sample.jsonl | Output path |
| `--strategy` | str | balanced | Generation strategy |

**Example:**

```bash
adf sample -n 100 -o sample.jsonl
```

## V13 Pipeline Commands

### build-benchmark

Build held-out benchmark datasets.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-n`, `--num-workflows` | int | 100 | Number of workflows |
| `-o`, `--output-dir` | str | benchmarks | Output directory |
| `-s`, `--seed` | int | 42 | Random seed |
| `--domains` | str[] |  | Domains to include |
| `--benchmarks` | str[] | all | Benchmark types (planning, repair, translation, optimization, execution, failure, tool_selection, graph_reasoning) |

**Example:**

```bash
adf build-benchmark -n 500 -o benchmarks/ --benchmarks planning repair
```

### package

Package SFT dataset into multiple formats.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input SFT JSONL file (required) |
| `-o`, `--output-dir` | str | packaged | Output directory |
| `--formats` | str[] | [jsonl, parquet] | Output formats |
| `--split-by` | str |  | Split into per-class files (backend, task_family, difficulty, domain) |

**Example:**

```bash
adf package sft.jsonl -o packaged/ --formats jsonl parquet duckdb
```

### curriculum

Assign curriculum levels to SFT records.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input SFT JSONL file (required) |
| `-o`, `--output` | str |  | Output SFT JSONL path (required) |
| `--level` | str |  | Filter to single level (BEGINNER, INTERMEDIATE, ADVANCED, EXPERT) |

**Example:**

```bash
adf curriculum sft.jsonl -o sft_curriculum.jsonl
adf curriculum sft.jsonl -o beginner.jsonl --level BEGINNER
```

### quality

Score and filter SFT records by quality.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input SFT JSONL file (required) |
| `-o`, `--output` | str |  | Output SFT JSONL path (required) |
| `--threshold` | float | 0.3 | Minimum quality score (0-1) |
| `--min-instruction-len` | int | 10 | Minimum instruction length |
| `--max-instruction-len` | int | 2048 | Maximum instruction length |

**Example:**

```bash
adf quality sft.jsonl -o sft_filtered.jsonl --threshold 0.5
```

### deduplicate

Deduplicate SFT records.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input SFT JSONL file (required) |
| `-o`, `--output` | str |  | Output SFT JSONL path (required) |

**Example:**

```bash
adf deduplicate sft.jsonl -o sft_deduped.jsonl
```

### balance

Balance SFT dataset across specified dimensions.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input SFT JSONL file (required) |
| `-o`, `--output` | str |  | Output SFT JSONL path (required) |
| `--dimensions` | str[] | [domain, difficulty, task_family] | Dimensions to balance |
| `--target-per-class` | int | 0 | Target per class (0=auto) |

**Example:**

```bash
adf balance sft.jsonl -o sft_balanced.jsonl --dimensions domain difficulty
```

## V14 Corpus Commands

### ingest

Ingest repositories into SFT corpus (streaming).

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `sources` | str[] |  | Repository URLs, paths, ZIPs, or list files (required) |
| `-o`, `--output` | str | datasets/corpus_sft.jsonl | Output path |
| `-w`, `--workers` | int | 4 | Parallel workers |
| `--workspace` | str | workspace/corpus | Workspace directory |
| `--max-size-gb` | int | 20 | Max workspace size |
| `--max-repo-gb` | float | 2.0 | Max repo size |
| `--shallow` | int | 1 | Git shallow clone depth |
| `--format` | str | jsonl | Output format |
| `--quality-threshold` | float | 0.3 | Quality threshold |
| `--max-records` | int | 200 | Max records per repo |
| `--config` | str |  | Corpus config YAML path |
| `--enabled-technologies` | str[] |  | Technologies to enable |
| `--no-cleanup` | flag |  | Skip cleanup |
| `--checkpoint` | str | checkpoints/corpus | Checkpoint path |
| `--resume` | flag |  | Resume from checkpoint |

**Examples:**

```bash
# Ingest single repo
adf ingest https://github.com/user/repo.git -o corpus.jsonl

# Ingest multiple repos
adf ingest repo1.git repo2.git /local/repo.zip -o corpus.jsonl -w 8

# Ingest with config
adf ingest repos.txt -o corpus.jsonl --config corpus_config.yaml
```

### corpus

Process repository list file into SFT corpus.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `list` | str |  | File with repo URLs (one per line) (required) |
| `-o`, `--output` | str | datasets/corpus_sft.jsonl | Output path |
| `-w`, `--workers` | int | 4 | Parallel workers |
| `--config` | str |  | Corpus config YAML path |
| `--resume` | flag |  | Resume from checkpoint |

**Example:**

```bash
adf corpus repos.txt -o corpus.jsonl -w 8
```

### crawl

Crawl a single repository and generate SFT records.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `url` | str |  | Repository URL or path (required) |
| `--source` | str | git | Source type (git, local, zip) |
| `-o`, `--output` | str |  | Output path (stdout if empty) |
| `--max-records` | int | 50 | Maximum records |
| `--quality-threshold` | float | 0.3 | Quality threshold |

**Example:**

```bash
adf crawl https://github.com/user/repo.git -o crawl_output.jsonl
```

### resume

Resume interrupted corpus ingestion.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `sources` | str[] |  | Repository sources (required) |
| `-o`, `--output` | str | datasets/corpus_sft.jsonl | Output path |
| `--checkpoint` | str | checkpoints/corpus | Checkpoint path |
| `--config` | str |  | Corpus config YAML path |
| `-w`, `--workers` | int | 4 | Parallel workers |

**Example:**

```bash
adf resume repos.txt -o corpus.jsonl --checkpoint checkpoints/corpus
```

### checkpoint

View or manage corpus checkpoints.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `action` | str | show | Action (show, clear, prune) |
| `--checkpoint` | str | checkpoints/corpus | Checkpoint path |
| `--keep` | int | 5 | Checkpoints to keep when pruning |

**Examples:**

```bash
adf checkpoint show
adf checkpoint prune --keep 3
adf checkpoint clear
```

### clean

Clean up workspace and temporary files.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--workspace` | str | workspace/corpus | Workspace directory |
| `--all` | flag |  | Clean entire workspace |

**Example:**

```bash
adf clean --workspace workspace/corpus
adf clean --workspace workspace/corpus --all
```

### storage

Show storage statistics.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--workspace` | str | workspace/corpus | Workspace directory |
| `--verbose` | flag |  | Detailed storage info |

**Example:**

```bash
adf storage --workspace workspace/corpus --verbose
```

### analyze

Analyze a repository for technologies and workflows.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `--technologies` | str[] |  | Technologies to check |
| `--verbose` | flag |  | Show detailed analysis |

**Example:**

```bash
adf analyze /path/to/repo --verbose
```

## V15 Knowledge Commands

### extract-knowledge

Extract all knowledge types from a repository.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `-o`, `--output` | str | knowledge_sft.jsonl | Output path |
| `--max-apis` | int | 50 | Max API definitions |
| `--max-errors` | int | 100 | Max error records |
| `--max-examples` | int | 50 | Max examples |
| `--no-api` | flag |  | Skip API extraction |
| `--no-patterns` | flag |  | Skip pattern extraction |
| `--no-errors` | flag |  | Skip error extraction |
| `--no-configs` | flag |  | Skip config extraction |
| `--no-docs` | flag |  | Skip doc extraction |
| `--no-examples` | flag |  | Skip example extraction |

**Example:**

```bash
adf extract-knowledge /path/to/repo -o knowledge.jsonl --max-apis 100
```

### extract-api

Extract API calls and SDK usage.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `-o`, `--output` | str | api_sft.jsonl | Output path |

**Example:**

```bash
adf extract-api /path/to/repo -o api_records.jsonl
```

### extract-patterns

Extract automation patterns.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `-o`, `--output` | str | patterns_sft.jsonl | Output path |

**Example:**

```bash
adf extract-patterns /path/to/repo -o patterns.jsonl
```

### extract-errors

Extract errors, exceptions, and repair actions.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `-o`, `--output` | str | errors_sft.jsonl | Output path |

**Example:**

```bash
adf extract-errors /path/to/repo -o errors.jsonl
```

### build-ontology

Build enterprise ontology from repository.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Path to repository (required) |
| `-o`, `--output` | str | ontology.yaml | Output path |
| `--format` | str | yaml | Output format (yaml, json) |

**Example:**

```bash
adf build-ontology /path/to/repo -o ontology.yaml
```

## V16 Production Commands

### build-production

Build production dataset from manifest.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `manifest` | str |  | Manifest file path (required) |
| `-o`, `--output-dir` | str | dataset | Output directory |
| `-w`, `--workspace` | str | workspace/production | Workspace directory |
| `--checkpoint` | str | checkpoints/production | Checkpoint path |
| `--shard-size` | int | 10000 | Records per shard |
| `--quality-threshold` | float | 0.3 | Quality threshold |
| `--max-records` | int | 200 | Max records per repo |
| `--max-repos` | int | 0 | Max repos (0=all) |
| `--test-ratio` | float | 0.1 | Test split ratio |
| `--val-ratio` | float | 0.1 | Validation split ratio |
| `--seed` | int | 42 | Random seed |
| `--format` | str[] | [jsonl, parquet] | Output formats |
| `--enabled-technologies` | str[] |  | Technologies to enable |

**Example:**

```bash
adf build-production manifest.yaml -o production_dataset/
```

### resume-production

Resume interrupted production build.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `manifest` | str |  | Manifest file (required) |
| `-o`, `--output-dir` | str | dataset | Output directory |
| `--checkpoint` | str | checkpoints/production | Checkpoint path |
| `--workspace` | str | workspace/production | Workspace directory |
| `--shard-size` | int | 10000 | Records per shard |

**Example:**

```bash
adf resume-production manifest.yaml -o dataset/
```

### verify-production

Verify all output shards.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `dataset_dir` | str | dataset | Dataset directory |

**Example:**

```bash
adf verify-production dataset/
```

### report-production

Generate production dataset report.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `dataset_dir` | str | dataset | Dataset directory |
| `--intermediate` | str | dataset/intermediate.jsonl | Intermediate file |
| `--checkpoint` | str | checkpoints/production | Checkpoint path |

**Example:**

```bash
adf report-production dataset/
```

### tokenize

Tokenize and count tokens.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input JSONL or directory (required) |
| `-o`, `--output` | str |  | Output path for stats |

**Example:**

```bash
adf tokenize dataset/train.jsonl -o token_stats.json
```

### split

Create train/validation/test splits.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input JSONL file (required) |
| `-o`, `--output-dir` | str | dataset | Output directory |
| `--train-ratio` | float | 0.8 | Training split ratio |
| `--val-ratio` | float | 0.1 | Validation split ratio |
| `--seed` | int | 42 | Random seed |
| `--shard-size` | int | 10000 | Records per shard |

**Example:**

```bash
adf split dataset.jsonl -o dataset/ --train-ratio 0.8 --val-ratio 0.1
```

### production-package

Package dataset into sharded formats.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Input JSONL file (required) |
| `-o`, `--output-dir` | str | dataset | Output directory |
| `--formats` | str[] | [jsonl, parquet] | Output formats |
| `--shard-size` | int | 10000 | Records per shard |

**Example:**

```bash
adf production-package dataset.jsonl -o dataset/ --formats jsonl parquet
```

## V18 Training Commands

### train

Run full training pipeline.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dataset-dir` | str | dataset | Dataset directory |
| `-o`, `--output-dir` | str | output | Output directory |
| `--checkpoint-dir` | str | checkpoints/trainer | Checkpoint directory |
| `--model` | str | unsloth/Qwen2.5-7B-bnb-4bit | Model name or path |
| `--model-type` | str | Qwen2.5 | Model architecture |
| `--max-seq-length` | int | 8192 | Max sequence length |
| `--batch-size` | int | 2 | Per-device batch size |
| `--grad-accum` | int | 4 | Gradient accumulation steps |
| `--lr` | float | 2e-5 | Learning rate |
| `--epochs` | int | 3 | Number of epochs |
| `--lora-r` | int | 16 | LoRA rank |
| `--no-4bit` | flag |  | Disable 4-bit quantization |
| `--no-lora` | flag |  | Disable LoRA |
| `--no-curriculum` | flag |  | Disable curriculum learning |
| `--no-eval` | flag |  | Skip evaluation |
| `--no-benchmark` | flag |  | Skip benchmark |
| `--no-gguf` | flag |  | Skip GGUF export |
| `--hardware` | str |  | Hardware profile |
| `--resume` | flag |  | Resume from checkpoint |
| `--seed` | int | 42 | Random seed |

**Examples:**

```bash
# Train with defaults
adf train --dataset-dir dataset/ -o output/

# Train with specific model and hardware
adf train --model unsloth/Qwen2.5-7B-bnb-4bit \
  --batch-size 2 --grad-accum 4 --lr 2e-5 --epochs 3 \
  --hardware rtx_4090 -o output/
```

### resume-training

Resume interrupted training.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--checkpoint-dir` | str | checkpoints/trainer | Checkpoint directory |
| `-o`, `--output-dir` | str | output | Output directory |
| `--dataset-dir` | str | dataset | Dataset directory |
| `--model` | str | unsloth/Qwen2.5-7B-bnb-4bit | Model name or path |

**Example:**

```bash
adf resume-training --checkpoint-dir checkpoints/trainer -o output/
```

### evaluate-model

Evaluate a trained model.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `--dataset` | str |  | Evaluation dataset path |
| `-o`, `--output` | str | evaluation | Output directory |

**Example:**

```bash
adf evaluate-model output/merged -o evaluation/
```

### benchmark-model

Run benchmarks on trained model.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `-o`, `--output` | str | benchmark | Output directory |
| `--samples` | int | 10 | Samples per task |

**Example:**

```bash
adf benchmark-model output/merged -o benchmark/ --samples 20
```

### merge-lora

Merge LoRA adapters into base model.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `-o`, `--output` | str | merged | Output directory |
| `--half` | flag |  | Use half precision |

**Example:**

```bash
adf merge-lora output/checkpoint-1000 -o merged/ --half
```

### export-gguf

Export model to GGUF format.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `-o`, `--output` | str | gguf | Output directory |
| `--quant` | str | q4_k_m | Quantization method |

**Example:**

```bash
adf export-gguf merged/ -o gguf/ --quant q4_k_m
```

### export-model

Export model with all artifacts.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `-o`, `--output` | str | export | Output directory |
| `--tokenizer` | str |  | Tokenizer path |
| `--configs` | str |  | Training configs directory |

**Example:**

```bash
adf export-model output/merged -o export/
```

### inference

Run inference with trained model.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `model_path` | str |  | Path to model (required) |
| `prompt` | str |  | Input prompt |
| `--max-tokens` | int | 512 | Max new tokens |
| `--temperature` | float | 0.0 | Sampling temperature |
| `--chat` | flag |  | Chat mode |
| `--instruction` | flag |  | Instruction mode |
| `--benchmark-latency` | flag |  | Benchmark latency |
| `--interactive` | flag |  | Interactive mode |

**Examples:**

```bash
adf inference gguf/model.gguf "Create a workflow"
adf inference output/merged --interactive
adf inference output/merged --chat
```

### model-card

Generate model card.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-o`, `--output` | str | model_card | Output directory |
| `--name` | str | automation-slm | Model name |
| `--base-model` | str | unsloth/Qwen2.5-7B-bnb-4bit | Base model |
| `--description` | str |  | Model description |

**Example:**

```bash
adf model-card -o model_card/ --name "my-automation-model"
```

## V19 Flywheel Commands

### evaluate

Run V19 model evaluation across all backends.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-path` | str |  | Path to model |
| `--dataset` | str |  | Evaluation dataset |
| `-o`, `--output` | str | evaluation_v19 | Output directory |
| `--backends` | str[] | all | Backends to evaluate |
| `--batch-size` | int | 32 | Batch size |
| `--max-samples` | int | 0 | Max samples (0=all) |
| `--resume` | str |  | Resume checkpoint path |
| `--no-cache` | flag |  | Disable caching |

**Example:**

```bash
adf evaluate --model-path output/merged --dataset eval.jsonl -o evaluation/
```

### analyze-errors

Run error analysis on evaluation results.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Evaluation results (required) |
| `-o`, `--output` | str | error_analysis | Output directory |
| `--threshold` | float | 0.05 | Severity threshold |
| `--max-examples` | int | 10 | Max examples per category |

**Example:**

```bash
adf analyze-errors evaluation/results.json -o error_analysis/
```

### hard-examples

Mine hard examples from evaluation failures.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Evaluation results (required) |
| `-o`, `--output` | str | hard_examples | Output directory |
| `--max-per-type` | int | 100 | Max examples per type |
| `--confidence-threshold` | float | 0.3 | Confidence threshold |

**Example:**

```bash
adf hard-examples evaluation/results.json -o hard_examples/
```

### regenerate

Run targeted data regeneration.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `input` | str |  | Error analysis or eval results (required) |
| `--dataset` | str |  | Base dataset for regeneration |
| `-o`, `--output` | str | regenerated | Output directory |
| `--max-per-strategy` | int | 50 | Max samples per strategy |

**Example:**

```bash
adf regenerate error_analysis/ --dataset train.jsonl -o regenerated/
```

### flywheel

Run automated evaluation-to-regeneration flywheel.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-path` | str |  | Model path |
| `--eval-dataset` | str |  | Evaluation dataset |
| `--train-dataset` | str |  | Training dataset |
| `-o`, `--output` | str | flywheel | Output directory |
| `--max-iterations` | int | 5 | Max iterations |
| `--improvement-threshold` | float | 0.01 | Convergence threshold |
| `--resume` | str |  | Resume checkpoint path |

**Example:**

```bash
adf flywheel --model-path output/merged --eval-dataset eval.jsonl \
  --train-dataset train.jsonl -o flywheel/
```

## V20 Experiment Commands

### experiment

Create or manage experiments.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `action` | str | list | Action (create, show, list, update, archive, restore, delete) |
| `--name` | str |  | Experiment name |
| `--description` | str |  | Experiment description |
| `--tags` | str[] |  | Experiment tags |
| `--id` | str |  | Experiment ID |
| `--db` | str | experiments.db | Database path |

**Examples:**

```bash
adf experiment create --name "curriculum-ablation" --description "Compare with/without curriculum"
adf experiment list
adf experiment show --id <id>
```

### experiments

List all experiments.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--db` | str | experiments.db | Database path |
| `--include-archived` | flag |  | Include archived |

**Example:**

```bash
adf experiments --include-archived
```

### run

Start or manage experiment runs.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `action` | str |  | Action (start, finish, show, list, log-metric, log-loss, log-eval, log-checkpoint, log-artifact, delete) |
| `--experiment-id` | str |  | Experiment ID |
| `--run-id` | str |  | Run ID |
| `--status` | str | completed | Run status |
| `--metric` | str |  | Metric key=value |
| `--loss` | float | 0.0 | Loss value |
| `--step` | int | 0 | Step number |
| `--path` | str |  | Artifact path |
| `--db` | str | experiments.db | Database path |
| `--base-model` | str |  | Base model name |
| `--config` | str |  | Run config JSON file |

**Examples:**

```bash
adf run start --experiment-id <id> --run-id <run_id> --base-model Qwen2.5
adf run log-metric --run-id <id> --metric "accuracy=0.89"
adf run log-loss --run-id <id> --loss 0.023 --step 100
adf run finish --run-id <id>
```

### compare

Compare experiment runs.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `run_ids` | str[] |  | Run IDs to compare (required) |
| `--db` | str | experiments.db | Database path |
| `-o`, `--output` | str |  | Output path |
| `--format` | str | markdown | Output format (markdown, html, json, csv) |

**Example:**

```bash
adf compare <run_id_1> <run_id_2> -o comparison.md
```

### leaderboard

Enhanced V20 model leaderboard.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `action` | str | show | Action (show, rankings, add, remove, export, init) |
| `-i`, `--input` | str | leaderboard.json | Leaderboard JSON file |
| `-o`, `--output` | str | leaderboard | Output directory |
| `--model` | str |  | Model name |
| `--score` | float | 0.0 | Overall score |
| `--format` | str | html | Export format |
| `--top-k` | int | 10 | Top K entries |
| `--category` | str | best_overall | Ranking category |

**Examples:**

```bash
adf leaderboard init
adf leaderboard add --model my-model --score 0.89
adf leaderboard show --top-k 10
adf leaderboard export -o leaderboard/ --format html
```

### models

List models in the model zoo.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--models-dir` | str | models | Models directory |
| `--tag` | str |  | Filter by tag |
| `--stats` | flag |  | Show statistics |

**Example:**

```bash
adf models --tag production
adf models --stats
```

### register-model

Register a model in the model zoo.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `name` | str |  | Model name (required) |
| `--path` | str |  | Model source path |
| `--run-id` | str |  | Associated run ID |
| `--base-model` | str |  | Base model name |
| `--dataset-version` | str |  | Dataset version |
| `--description` | str |  | Model description |
| `--tags` | str[] |  | Model tags |
| `--metrics` | str |  | Metrics JSON |
| `--config` | str |  | Training config JSON |
| `--models-dir` | str | models | Models directory |
| `--export` | flag |  | Export artifacts |

**Example:**

```bash
adf register-model my-model --path output/ --run-id <id> --tags "qwen" "production"
```

### register-dataset

Register a dataset in the index.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `path` | str |  | Dataset JSONL path (required) |
| `--db` | str | datasets/index.db | Index database |
| `--scan` | flag |  | Stream-scan to compute stats |
| `--record-count` | int | 0 | Record count |
| `--token-count` | int | 0 | Token count |

**Example:**

```bash
adf register-dataset dataset.jsonl --scan
```

### archive

Archive an experiment run.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `run_id` | str |  | Run ID (required) |
| `--db` | str | experiments.db | Database path |

### restore

Restore an archived experiment run.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `run_id` | str |  | Run ID (required) |
| `--db` | str | experiments.db | Database path |

### publish

Publish a model to the model zoo.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `name` | str |  | Model name (required) |
| `source` | str |  | Source directory (required) |
| `--run-id` | str |  | Associated run ID |
| `--base-model` | str |  | Base model name |
| `--description` | str |  | Model description |
| `--tags` | str[] |  | Model tags |
| `--models-dir` | str | models | Models directory |
| `--metrics` | str |  | Metrics JSON |

## V21 Builder Commands

### build-sft

Build SFT dataset from workflow IR.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `-i`, `--input` | str |  | Input workflow JSONL |
| `-n`, `--num-workflows` | int | 100 | Workflows to generate |
| `-o`, `--output` | str | sft.jsonl | Output path |
| `-s`, `--seed` | int | 42 | Random seed |
| `--quality-threshold` | float | 0.5 | Quality threshold |
| `--curriculum` | flag | true | Enable curriculum |
| `--no-curriculum` | flag |  | Disable curriculum |
| `--deduplication` | flag | true | Enable dedup |
| `--no-dedup` | flag |  | Disable dedup |
| `--balancing` | flag | false | Enable balancing |
| `--target-per-class` | int | 0 | Target per class |
| `--checkpoint-dir` | str | checkpoints/datasets | Checkpoint dir |
| `--resume` | flag |  | Resume from checkpoint |
| `--max-records` | int | 0 | Max records |

**Example:**

```bash
adf build-sft -i workflows.jsonl -o sft.jsonl --quality-threshold 0.6
```

### build-dpo

Build DPO preference dataset.

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| Same as build-sft |  |  |  |

**Example:**

```bash
adf build-dpo -i workflows.jsonl -o dpo.jsonl
```

### build-orpo

Build ORPO preference dataset.

**Example:**

```bash
adf build-orpo -i workflows.jsonl -o orpo.jsonl
```

### build-kto

Build KTO dataset.

**Example:**

```bash
adf build-kto -i workflows.jsonl -o kto.jsonl
```

### build-grpo

Build GRPO dataset with group rewards.

**Example:**

```bash
adf build-grpo -i workflows.jsonl -o grpo.jsonl
```

### build-rlvr

Build RLVR reasoning dataset.

**Example:**

```bash
adf build-rlvr -i workflows.jsonl -o rlvr.jsonl
```

### build-eval

Build evaluation benchmark dataset.

**Example:**

```bash
adf build-eval -i workflows.jsonl -o eval.jsonl
```

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error (invalid arguments, file not found, etc.) |
| 2 | Generation failure (no valid workflows generated) |
| 3 | Validation failure (workflows failed validation) |
| 4 | Configuration error (invalid config file or format) |
| 5 | Checkpoint error (corrupted or incompatible checkpoint) |
| 6 | Disk error (out of space, write failure) |
| 7 | Network error (git clone failure, download failure) |
| 8 | Training error (OOM, CUDA error, model loading failure) |
