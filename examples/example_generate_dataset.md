# Example: Generate a 50K Workflow Dataset

This guide walks through generating a 50,000-record workflow dataset using the Automation Dataset Factory.

## Installation

```bash
pip install automation-dataset-factory
```

Verify the CLI is available:

```bash
adf --help
```

Expected output:

```
usage: adf [-h] {generate,validate,export,stats,preview,visualize,...}
Automation Dataset Factory V13 - Production Dataset Pipeline
```

## Basic Generation (50K Workflows)

Generate 50,000 workflow IR records with the default balanced strategy:

```bash
adf generate -n 50000 -o datasets/large_training.jsonl
```

Expected output during generation:

```
Generating 50000 workflows (strategy=balanced, seed=42)...
Generated 50000 workflows in 8.34s (5995 wf/s)
  Valid: 49812, Repaired: 177, Failed: 11
  Deduped: 0
  Output: datasets/large_training.jsonl
```

The output file contains one JSON object per line, each representing a workflow with nodes, edges, and metadata.

## Generation Strategies

### Balanced (default)

Mixes template generation, mutation, and planning:

```bash
adf generate -n 50000 -o datasets/balanced.jsonl --strategy balanced
```

### Template Only

Fastest strategy. Uses predefined workflow templates:

```bash
adf generate -n 50000 -o datasets/template_only.jsonl --strategy template_only
```

Expected performance:

```
Generating 50000 workflows (strategy=template_only, seed=42)...
Generated 50000 workflows in 2.15s (23255 wf/s)
```

### Mutation Only

Starts from base templates and applies random mutations:

```bash
adf generate -n 50000 -o datasets/mutation_only.jsonl --strategy mutation_only
```

### Planning Only

Uses the workflow planner for each record (slower but higher diversity):

```bash
adf generate -n 50000 -o datasets/planning_only.jsonl --strategy planning_only
```

## Domain-Specific Generation

Generate workflows for specific automation domains:

```bash
adf generate -n 10000 -o datasets/kubernetes.jsonl --domains kubernetes
adf generate -n 10000 -o datasets/finops.jsonl --domains finops
adf generate -n 10000 -o datasets/security.jsonl --domains security_operations
```

Combine multiple domains:

```bash
adf generate -n 20000 -o datasets/multi_domain.jsonl \
  --domains cloud_compute cloud_networking devops_pipeline
```

Available domains include: `cloud_compute`, `cloud_networking`, `cloud_storage`, `devops_pipeline`, `security_operations`, `monitoring_incident`, `database`, `kubernetes`, `itsm_servicenow`, `finops`.

## Validation

Validate the generated output to check structural integrity:

```bash
adf validate datasets/large_training.jsonl
```

Expected output:

```
Validated 50000 workflows: 49812 valid, 188 invalid
```

## Statistics

View dataset statistics after generation:

```bash
adf stats datasets/large_training.jsonl
```

Expected output:

```
Workflow Dataset Statistics:
  Total Workflows: 50000
  Avg Nodes: 7.3
  Avg Edges: 8.1
  Avg Complexity: 0.62
  Avg Depth: 3.2
  Avg Cyclomatic Complexity: 2.4
  Avg Tokens: 892
  Max Depth: 12
  Max Complexity: 0.95
  Domain Coverage: 8
  Retry: 34.2%
  Parallel: 18.7%
  Loop: 12.1%
  Approval: 8.5%
  Compensation: 5.3%
  Condition: 42.6%
```

## Export to Different Formats

### Parquet

```bash
adf export datasets/large_training.jsonl -o datasets/large_training.parquet -f parquet
```

### CSV

```bash
adf export datasets/large_training.jsonl -o datasets/large_training.csv -f csv
```

### SQLite

```bash
adf export datasets/large_training.jsonl -o datasets/large_training.db -f sqlite
```

## Package with Splits

Package into multiple formats with per-domain splits:

```bash
adf package datasets/large_training.jsonl -o packaged \
  --formats jsonl parquet sqlite \
  --split-by domain
```

Expected output:

```
Packaging datasets/large_training.jsonl into 3 formats in packaged/
  all:jsonl -> packaged/automation_sft.jsonl (50000 records)
  all:parquet -> packaged/automation_sft.parquet (50000 records)
  all:sqlite -> packaged/automation_sft.db (50000 records)
  cloud_compute:jsonl -> packaged/cloud_compute.jsonl (8243 records)
  cloud_networking:jsonl -> packaged/cloud_networking.jsonl (7156 records)
  ...
```

## Full Pipeline: Generate, Validate, Filter, Balance

Chain commands to produce a production-ready dataset:

```bash
# Step 1: Generate
adf generate -n 50000 -o datasets/raw.jsonl

# Step 2: Assign curriculum levels
adf curriculum datasets/raw.jsonl -o datasets/curriculum.jsonl

# Step 3: Quality filter
adf quality datasets/curriculum.jsonl -o datasets/quality.jsonl --threshold 0.5

# Step 4: Deduplicate
adf deduplicate datasets/quality.jsonl -o datasets/deduped.jsonl

# Step 5: Balance across domains
adf balance datasets/deduped.jsonl -o datasets/balanced.jsonl \
  --dimensions domain difficulty task_family

# Step 6: Preview a sample record
adf preview datasets/balanced.jsonl --format mermaid
```

## Cleanup

Remove intermediate files:

```bash
rm datasets/raw.jsonl datasets/curriculum.jsonl datasets/quality.jsonl datasets/deduped.jsonl
```

The final `datasets/balanced.jsonl` is ready for SFT dataset building and training.
