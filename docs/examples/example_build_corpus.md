# Example: Corpus Ingestion from Real-World Repositories

This guide walks through ingesting real-world automation repositories into a production-quality training corpus, with checkpointing, resume, quality filtering, and dataset splitting.

## Step 1: Create a Repository List File

Create `repos.txt` listing repositories to ingest (one per line, comments starting with #):

```text
# Automation repositories for corpus ingestion
# Cloud automation
https://github.com/cloudslang/cloud-slang-content
https://github.com/hashicorp/terraform-provider-aws
https://github.com/kubernetes/kubernetes

# CI/CD
https://github.com/actions/starter-workflows
https://github.com/github/codeql-action

# Infrastructure as Code
https://github.com/ansible/ansible-examples
https://github.com/pulumi/examples

# Workflow engines
https://github.com/temporalio/temporal
https://github.com/camunda/camunda-bpm-platform
https://github.com/apache/airflow

# Enterprise automation
https://github.com/StackStorm/st2
https://github.com/PrefectHQ/prefect
https://github.com/dagster-io/dagster
```

Or use a YAML manifest for more control:

```yaml
# manifest.yaml
repositories:
  - url: https://github.com/cloudslang/cloud-slang-content
    technologies: [cloudslang]
    max_records: 500
  - url: https://github.com/hashicorp/terraform-provider-aws
    technologies: [terraform]
    max_records: 300
  - url: https://github.com/kubernetes/kubernetes
    technologies: [kubernetes]
    max_records: 200
  - url: https://github.com/actions/starter-workflows
    technologies: [github_actions]
    max_records: 400
  - url: https://github.com/ansible/ansible-examples
    technologies: [ansible]
    max_records: 250
settings:
  max_workspace_gb: 50
  workers: 8
  quality_threshold: 0.4
  max_records_per_repo: 200
```

## Step 2: Run Corpus Ingestion

Ingest all repositories into a streaming SFT corpus:

```bash
adf ingest repos.txt \
  -o datasets/corpus_sft.jsonl \
  -w 8 \
  --workspace workspace/corpus \
  --max-size-gb 50 \
  --max-repo-gb 2 \
  --shallow 1 \
  --quality-threshold 0.4 \
  --max-records 200 \
  --checkpoint checkpoints/corpus
```

Expected output during ingestion:

```
Streaming Corpus Builder (V14)
  Sources: 14
  Workers: 8
  Output: datasets/corpus_sft.jsonl
  Workspace: workspace/corpus
  Max workspace: 50 GB
  Format: jsonl

[12:34:56] Processing repo 1/14: cloud-slang-content (31.2 MB)...
  Scanning files: 423 found, 8 workflow files detected
  Technology: cloudslang (0.92)
  Generating SFT records... 187 records written
  Quality rejected: 23, Deduped: 5
  Elapsed: 12.3s

[12:35:08] Processing repo 2/14: terraform-provider-aws (45.7 MB)...
  Scanning files: 1287 found, 34 workflow files detected
  Technology: terraform (0.85)
  Generating SFT records... 200 records written (max reached)
  Quality rejected: 41, Deduped: 12
  Elapsed: 28.7s

[12:35:37] Processing repo 3/14: kubernetes (87.2 MB)...
  Scanning files: 2104 found, 56 workflow files detected
  Technology: kubernetes (0.78)
  Generating SFT records... 200 records written (max reached)
  Quality rejected: 38, Deduped: 8
  Elapsed: 35.2s
...
```

Final output:

```
Ingest complete!
  Repos processed: 14
  Repos failed: 0
  Repos skipped: 0
  Workflows found: 2456
  Records written: 2847
  Quality rejected: 412
  Deduped: 89
  Records/second: 15.3
  Elapsed: 185.4s
```

## Step 3: Monitor Progress with Checkpoints

View the checkpoint state at any time:

```bash
adf checkpoint show --checkpoint checkpoints/corpus
```

Expected output:

```
Checkpoint: checkpoints/corpus
  Version: 1
  Timestamp: 2026-06-30T12:38:45
  Processed repos: 10
  Failed repos: 0
  Skipped repos: 0
  Dataset offset: 2103
  Stats:
    Repos processed: 10
    Repos failed: 0
    Workflows found: 1876
    Records generated: 2103
    Records written: 2103
  Failed URLs: (none)
```

## Step 4: Handle Interruptions with Resume

If the ingestion is interrupted (Ctrl+C, crash, etc.), resume from the last checkpoint:

```bash
adf resume repos.txt \
  -o datasets/corpus_sft.jsonl \
  --checkpoint checkpoints/corpus \
  -w 8
```

Expected output:

```
Resuming corpus ingestion from checkpoint: checkpoints/corpus
  Resuming from repo 11/14 (4 remaining)
  Previously processed: 10 repos (2103 records)

[12:40:12] Processing repo 11/14: camunda-bpm-platform (23.1 MB)...
  Scanning files: 312 found, 6 workflow files detected
  Technology: camunda (0.88)
  Generating SFT records... 142 records written
  Quality rejected: 18, Deduped: 3
  Elapsed: 8.9s

...

Resume complete!
  Repos processed: 4
  Records written: 744
  Elapsed: 32.5s
```

Checkpoint management commands:

```bash
# Show checkpoint
adf checkpoint show

# Prune old checkpoints (keep last 5)
adf checkpoint prune --keep 5

# Clear checkpoint (start fresh next time)
adf checkpoint clear
```

## Step 5: Crawl a Single Repository

For testing or targeted extraction:

```bash
adf crawl https://github.com/ansible/ansible-examples \
  --source git \
  --max-records 50 \
  --quality-threshold 0.3
```

Output to stdout:

```json
{"id": "...", "instruction": "Configure web server with Ansible", "output": "---\n- hosts: webservers\n  tasks:\n    - name: Install nginx\n      apt:\n        name: nginx\n        state: present", ...}
{"id": "...", "instruction": "Deploy database cluster", "output": "---\n- hosts: databases\n  tasks:\n    - name: Install postgresql\n      apt:\n        name: postgresql\n        state: present", ...}
```

Save to file:

```bash
adf crawl https://github.com/ansible/ansible-examples \
  -o samples/ansible.jsonl \
  --max-records 100
```

## Step 6: Apply Quality Filtering

Post-process the corpus with quality scoring:

```bash
adf quality datasets/corpus_sft.jsonl \
  -o datasets/corpus_filtered.jsonl \
  --threshold 0.5 \
  --min-instruction-len 20 \
  --max-instruction-len 2048
```

Expected output:

```
Quality scoring: 2135/2847 passed (threshold=0.5)
```

## Step 7: Build Production Dataset

Use the V16 production builder with a manifest for a multi-phase build:

```bash
adf build-production manifest.yaml \
  -o dataset \
  --workspace workspace/production \
  --checkpoint checkpoints/production \
  --shard-size 10000 \
  --quality-threshold 0.4 \
  --max-records 200 \
  --test-ratio 0.1 \
  --val-ratio 0.1 \
  --format jsonl parquet
```

Expected output:

```
Production Dataset Builder (V16)
  Manifest: manifest.yaml
  Output: dataset/
  Shard size: 10000
  Formats: jsonl, parquet
  Splits: train=80%, val=10%, test=10%

Phase 1: Build - Processing repositories...
  Processing 5 repositories...
  [1/5] cloud-slang-content: 500 records
  [2/5] terraform-provider-aws: 300 records
  [3/5] kubernetes: 200 records
  [4/5] actions/starter-workflows: 400 records
  [5/5] ansible-examples: 250 records
  Intermediate: 1650 records

Phase 2: Post-process - Dedup, tokenize, split, shard, package...
  Deduplicating... 1650 -> 1587 (63 removed)
  Tokenizing... done
  Splitting (80/10/10)... done
  Sharding (10000 records/shard)... 1 train, 1 val, 1 test
  Packaging to jsonl, parquet... done

Phase 3: Verify - Validating output shards...
  train_00000.jsonl: valid (1337 records)
  validation_00000.jsonl: valid (167 records)
  test_00000.jsonl: valid (166 records)
  train_00000.parquet: valid (1337 records)

Phase 4: Report - Generating dataset report and manifest...
  Report generated: dataset/reports/

Production build complete!
```

## Step 8: Create Train/Val/Test Splits

Alternatively, split an existing corpus file manually:

```bash
adf split datasets/corpus_filtered.jsonl \
  -o dataset \
  --train-ratio 0.85 \
  --val-ratio 0.10 \
  --seed 42 \
  --shard-size 5000
```

Expected output:

```
Splitting: datasets/corpus_filtered.jsonl
  Ratios: train=85%, val=10%, test=5%
  Processed 2135 records...

Split complete: 2135 records
  train: 1815 records in 1 shards
  validation: 213 records in 1 shards
  test: 107 records in 1 shards
  Total shards: 3
  Output: dataset/
```

Verify the split output:

```bash
ls dataset/
```

Expected:

```
train/  validation/  test/
```

## Step 9: Tokenize and Report

```bash
# Count tokens across the entire dataset
adf tokenize dataset/train/train_00000.jsonl -o stats/token_stats.json

# Generate a production report
adf report-production dataset/ --intermediate dataset/intermediate.jsonl
```

Expected output for tokenize:

```
Tokenizing: dataset/train/train_00000.jsonl

Token Statistics (1815 records):
  Total tokens: 1,823,447
  Avg tokens/record: 1004.6
  Max tokens: 8,192
  Min tokens: 128
  Token buckets:
    0-512: 234
    512-1024: 678
    1024-2048: 567
    2048-4096: 256
    4096-8192: 80

Token stats saved to: stats/token_stats.json
```

## Step 10: Storage Management

Check workspace disk usage:

```bash
adf storage --workspace workspace/corpus --verbose
```

Expected output:

```
Storage Statistics for: workspace/corpus
  Total:  238.47 GB
  Used:   42.15 GB
  Free:   196.32 GB
  Workspace: 3.21 GB
  Cache:  1.05 GB
  Active repos: 14

  Limits:
    Max workspace: 50.0 GB
    Max per repo:  2.0 GB
```

Clean up workspace after processing:

```bash
# Clean current repos only
adf clean --workspace workspace/corpus

# Clean entire workspace
adf clean --workspace workspace/corpus --all
```

## Full Production Pipeline

End-to-end from repo list to sharded production dataset:

```bash
# Ingest
adf ingest repos.txt -o datasets/raw_corpus.jsonl -w 8

# Quality filter
adf quality datasets/raw_corpus.jsonl -o datasets/filtered.jsonl --threshold 0.5

# Deduplicate
adf deduplicate datasets/filtered.jsonl -o datasets/deduped.jsonl

# Split into train/val/test
adf split datasets/deduped.jsonl -o production_dataset

# Package all splits to parquet
adf production-package production_dataset/train/train_00000.jsonl \
  -o production_dataset/train --formats jsonl parquet --shard-size 10000

# Verify
adf verify-production production_dataset/

# Generate report
adf report-production production_dataset/
```
