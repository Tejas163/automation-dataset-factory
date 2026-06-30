# Dataset Pipeline

## Overview

The Automation Dataset Factory provides multiple dataset generation pipelines organized across versions V12 through V21. Each pipeline builds on the previous, adding capabilities for scaling, quality, and different training objectives. All pipelines use streaming I/O for constant memory usage.

## V12 Synthetic Data Generator

The V12 core generation engine creates synthetic automation workflows as IR DAGs. It is the foundation for all downstream dataset types.

### Pipeline Flow

```
SynthesisConfig
    |
    v
SynthesisEngine.generate(count)
    |
    +-- build_strategy_sequence() ---- determines mix of strategies
    |       |
    |       +-- template_only: Use predefined workflow templates
    |       +-- mutation_only: Apply mutations to random workflows
    |       +-- planning_only: Generate from ontology-based planning
    |       +-- balanced: Mix of all strategies
    |
    +-- _generate_single(strategy, index) -- per-workflow generation
    |       |
    |       +-- template path: TemplateEngine.generate()
    |       +-- mutation path: generate base + MutationEngine.mutate()
    |       +-- planning path: WorkflowPlanner.plan()
    |
    +-- Validator.validate(workflow) ----- schema + graph + IR checks
    |       |
    |       +-- On failure with repair=True: _attempt_repair()
    |
    +-- Deduplication via signature hash
    |
    +-- Complexity scoring
    |
    +-- Token counting
    |
    +-- YIELD Workflow (streaming)
```

### Planning Strategies

The planner decomposes task descriptions into workflow steps using domain ontology:

| Strategy | Description | Best For |
|----------|-------------|----------|
| template_only | Picks templates from template library and fills parameters | Consistent, known patterns |
| mutation_only | Takes base workflows and applies random mutations | Maximum diversity |
| planning_only | Generates from scratch using ontology-driven decomposition | Novel workflows |
| balanced | Mixes all strategies in configured proportion | General purpose |

### Templates

10+ predefined workflow templates organized by category:

- Provisioning pipelines
- Incident response
- Data processing
- Approval workflows
- Monitoring and alerting
- Deployment automation
- Security remediation
- Compliance checking
- Backup and recovery
- Notification workflows

Each template includes a named node sequence with parameterized properties, default difficulty level, and domain association.

### Mutation System

10+ mutation types across 5 categories for generating diverse workflows:

**Structural Mutations:**
- `ADD_NODE`: Insert a new node at random position
- `REMOVE_NODE`: Delete a node (except critical path nodes)
- `REPLACE_NODE`: Swap a node type with another compatible type
- `REORDER_NODES`: Rearrange independent nodes

**Control Flow Mutations:**
- `ADD_CONDITION`: Add a conditional branch
- `ADD_LOOP`: Wrap a subgraph in a loop
- `ADD_PARALLEL`: Parallelize a sequence
- `ADD_RETRY`: Add retry configuration to a node

**Error Handling Mutations:**
- `ADD_ERROR_HANDLER`: Add try/catch around a subgraph
- `ADD_COMPENSATION`: Add rollback logic

**Complexity Mutations:**
- `MERGE_WORKFLOWS`: Combine two workflows
- `ADD_SUBFLOW`: Extract subgraph into a subflow
- `ADD_TIMEOUT`: Add timeout configuration

**Parameter Mutations:**
- `MODIFY_PARAMETER`: Change parameter values
- `ADD_PARAMETER`: Add new parameters

### Configuration

```yaml
# V12 Synthesis Configuration
num_workflows: 10000
batch_size: 100
seed: 42
strategy: balanced
domains:
  - cloud_compute
  - cloud_networking
  - cloud_storage
  - devops_pipeline
  - security_operations
  - monitoring_incident
  - database
  - finops
difficulty_distribution:
  BEGINNER: 0.2
  INTERMEDIATE: 0.4
  ADVANCED: 0.3
  EXPERT: 0.1
mutation_probability: 0.7
max_mutations_per_workflow: 5
validate: true
repair: true
deduplicate: true
checkpoint_frequency: 1000
output_path: dataset.jsonl
streaming: true
```

## V13 Production Pipeline

The V13 pipeline converts IR workflows into SFT records for instruction fine-tuning. It adds quality scoring, curriculum assignment, balancing, and deduplication.

### Pipeline Flow

```
PipelineConfig
    |
    v
PipelineEngine.run()
    |
    +-- SynthesisEngine.generate() --------- yields Workflow objects
    |       |
    +-- InstructionEngine.convert() -------- converts Workflow -> SFTRecord
    |       |        |
    |       |        +-- Task family detection
    |       |        +-- Instruction generation from workflow metadata
    |       |        +-- Input construction (serialized IR)
    |       |        +-- Output construction (generated code)
    |       |
    +-- QualityScorer.score() -------------- filters low-quality records
    |       |
    +-- CurriculumAssigner.assign() -------- sets curriculum level
    |       |
    +-- Deduplication ---------------------- removes duplicates by signature
    |       |
    +-- BalancerEngine.balance() ----------- balances classes
    |       |
    +-- YIELD List[SFTRecord] (batched streaming)
```

### Curriculum Level Assignment

Curriculum levels are determined by workflow complexity:

| Level | Complexity Range | Characteristics |
|-------|-----------------|-----------------|
| BEGINNER | 0.0 - 0.25 | Simple sequences, few nodes, no error handling |
| INTERMEDIATE | 0.25 - 0.50 | Moderate branching, conditions, basic error handling |
| ADVANCED | 0.50 - 0.75 | Parallel branches, loops, compensation, subflows |
| EXPERT | 0.75 - 1.0 | Complex orchestration, multiple patterns, state machines |

### Quality Scoring

Quality scores (0.0 - 1.0) combine:

- **Instruction quality**: Clarity, specificity, completeness of generated instructions.
- **Output quality**: Code structure, best practices, completeness.
- **IR quality**: Graph connectivity, node diversity, configuration richness.
- **Domain relevance**: How well the workflow matches its target domain.

Records below the quality threshold (default 0.3) are filtered out.

### Balancing

Balancing ensures the dataset has even coverage across:

- **Domain**: Cloud, DevOps, Kubernetes, Security, etc.
- **Difficulty**: BEGINNER through EXPERT.
- **Task family**: Provisioning, incident response, monitoring, etc.

### Configuration

```yaml
# V13 Pipeline Configuration
num_workflows: 10000
seed: 42
strategy: balanced
sft_output: automation_sft.jsonl
validate: true
repair: true
deduplicate: true
quality_threshold: 0.3
curriculum_enabled: true
balance_enabled: true
checkpoint_frequency: 1000
balance_dimensions:
  - domain
  - difficulty
  - task_family
stream_batch_size: 50
```

## V14 Streaming Corpus Builder

The V14 pipeline ingests real automation repositories and extracts SFT records from them. It supports git, local, and ZIP sources.

### Pipeline Flow

```
Repository URLs / Local Paths / ZIP Files
    |
    v
CorpusPipeline.ingest()
    |
    +-- RepositoryFetcher.fetch() -------- clone/download repository
    |       |
    +-- Scanner.scan() -------------------- list all repository files
    |       |
    +-- Detector.detect() ----------------- auto-detect technologies
    |       |
    +-- Workflow Extractor ---------------- extract workflows from files
    |       |
    +-- KnowledgeExtractionEngine --------- extract knowledge records
    |       |
    +-- QualityScorer.score() ------------- quality filter records
    |       |
    +-- CurriculumAssigner.assign() ------- set curriculum level
    |       |
    +-- StreamWriter.write() -------------- write to output
    |       |
    +-- RepositoryCleanup.clean() --------- clean up workspace
```

### Technology Detection

The detector analyzes repository contents to identify automation technologies:

- CloudSlang (.sl, .sl.yaml)
- UiPath (.xaml)
- LangGraph (.py with StateGraph)
- Camunda (.bpmn)
- Temporal (.py with @workflow.defn)
- CrewAI (.py with crew definitions)
- OpenAI Agents SDK (.py with Agent class)
- Ansible (.yml/.yaml with playbooks)
- Airflow (.py with DAG)
- Prefect (.py with @flow)
- Dagster (.py with @job)
- GitHub Actions (.yml in .github/workflows)
- GitLab CI (.gitlab-ci.yml)
- Jenkins (Jenkinsfile)
- Docker (Dockerfile)
- Docker Compose (docker-compose.yml)
- Kubernetes (deployment.yaml, service.yaml, etc.)
- Terraform (.tf)
- Azure DevOps (azure-pipelines.yml)
- StackStorm (.yaml with actions)
- Robocorp (.py with robot tasks)

### Configuration

```yaml
# V14 Corpus Configuration
workspace: workspace/corpus
max_size_gb: 20
max_repo_gb: 2.0
shallow_clone_depth: 1
output_format: jsonl
quality_threshold: 0.3
max_records_per_repo: 200
checkpoint_enabled: true
checkpoint_path: checkpoints/corpus
enabled_technologies: []
parallel_workers: 4
cleanup_after_processing: true
```

## V16 Production Dataset Builder

The V16 pipeline builds production-ready datasets from manifest files. It processes multiple repositories, generates SFT records at scale, and outputs sharded, split datasets.

### Pipeline Flow

```
Manifest File (YAML/JSON/TXT listing repository sources)
    |
    v
ProductionPipeline.build()
    |
    +-- Load manifest --- ProductionManifest.load()
    |       |
    +-- Create schedule -- ProductionScheduler.schedule()
    |       |
    +-- For each repo:
    |       +-- Fetch repository
    |       +-- Scan files
    |       +-- Detect technologies
    |       +-- Extract workflows
    |       +-- Extract knowledge
    |       +-- Quality filter
    |       +-- Write to intermediate file
    |       +-- Checkpoint progress
    |       +-- Cleanup repository
    |       |
    +-- After all repos:
    |       +-- Deduplicate intermediate records
    |       +-- Tokenize records
    |       +-- Shard records (split into files)
    |       +-- Create train/val/test splits
    |       +-- Write shards in requested formats
    |       +-- Verify shards
    |       +-- Generate dataset report
    |       +-- Package for distribution
```

### Manifest Format

```yaml
# production_manifest.yaml
repositories:
  - url: https://github.com/user/repo1.git
    source: git
    technologies:
      - cloudslang
      - ansible
    max_records: 100
  - url: /path/to/local/repo
    source: local
    technologies:
      - uipath
    max_records: 50
  - url: https://github.com/user/repo2.git
    source: git
    max_records: 200  # auto-detect technologies
```

### Sharding

Large datasets are split into shards of configurable size (default 10,000 records per shard). Each shard is independently verifiable and usable.

### Train/Val/Test Splits

The pipeline creates standard splits:

- **Training**: 80% of records (default)
- **Validation**: 10% of records (default)
- **Test**: 10% of records (default)

Splits are stratified by domain and difficulty when possible.

### Configuration

```yaml
# V16 Production Configuration
manifest_path: manifest.yaml
output_dir: dataset
workspace: workspace/production
checkpoint_path: checkpoints/production
shard_size: 10000
quality_threshold: 0.3
max_records_per_repo: 200
test_ratio: 0.1
val_ratio: 0.1
seed: 42
max_repos: 0  # 0 = process all
formats:
  - jsonl
  - parquet
```

## V21 Enterprise Dataset Builders

The V21 dataset builders produce specialized dataset types for different training paradigms. Each builder shares a common architecture with streaming, quality filtering, curriculum scheduling, deduplication, class balancing, and checkpoint/resume.

### Common Architecture

```
DatasetBuilder.build()
    |
    +-- Load workflows from input (or generate if empty)
    |       |
    +-- For each workflow (streaming):
    |       +-- Convert to target record format
    |       +-- Quality filter check
    |       +-- Curriculum level assignment
    |       +-- Deduplication check
    |       +-- Class balancing check
    |       +-- Write record to output
    |       +-- Checkpoint progress
    |       |
    +-- Finalize: verify, report, package
```

### SFT Builder

Builds standard supervised fine-tuning datasets with instruction-input-output tuples.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate workflow for cloud provisioning",
  "difficulty": "INTERMEDIATE",
  "domain": "cloud",
  "instruction": "Create an automation workflow that...",
  "input": "<serialized IR or context>",
  "output": "<generated backend code>",
  "metadata": {
    "backend": "cloudslang",
    "complexity": 0.45,
    "quality_score": 0.87,
    "curriculum_level": "INTERMEDIATE"
  }
}
```

### DPO Builder

Builds preference datasets with chosen/rejected pairs for Direct Preference Optimization.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate workflow for incident response",
  "difficulty": "ADVANCED",
  "domain": "monitoring",
  "chosen": "<correct workflow code>",
  "rejected": "<incorrect workflow code>",
  "instruction": "Create an incident response automation...",
  "metadata": {
    "backend": "temporal",
    "rejection_reason": "missing_error_handling",
    "complexity": 0.72
  }
}
```

### ORPO Builder

Builds odds-ratio preference datasets with chosen/rejected pairs and calibrated labels.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate deployment pipeline",
  "chosen": "<correct code>",
  "rejected": "<incorrect code>",
  "prompt": "Create a deployment automation...",
  "label": true,
  "metadata": {
    "backend": "cloudslang",
    "rejection_reason": "incorrect_ordering"
  }
}
```

### KTO Builder

Builds KTO (Kahneman-Tversky Optimization) datasets with binary outcome labels.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate backup automation",
  "input": "<serialized IR>",
  "output": "<generated code>",
  "label": true,
  "metadata": {
    "backend": "uipath",
    "quality_score": 0.91
  }
}
```

### GRPO Builder

Builds group-based reward datasets for Group Relative Policy Optimization with multiple candidate solutions and rewards.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate multi-step approval flow",
  "input": "<serialized IR>",
  "candidates": ["<candidate 1>", "<candidate 2>", "<candidate 3>"],
  "rewards": [0.95, 0.72, 0.48],
  "metadata": {
    "backend": "camunda",
    "num_candidates": 3,
    "best_reward": 0.95
  }
}
```

### RLVR Builder

Builds reasoning verification datasets for reinforcement learning with verifiable rewards, supporting step-by-step reasoning traces.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Debug and fix workflow failure",
  "input": "<serialized IR with error>",
  "reasoning": "<step-by-step reasoning trace>",
  "output": "<corrected workflow code>",
  "verifiable": true,
  "metadata": {
    "backend": "langgraph",
    "error_type": "missing_retry",
    "complexity": 0.68
  }
}
```

### Evaluation Builder

Builds evaluation benchmark datasets with ground-truth labels and task metadata for model evaluation.

**Record Format:**
```json
{
  "id": "uuid",
  "task": "Generate workflow for cloud provisioning",
  "input": "<serialized IR>",
  "expected_output": "<expected correct code>",
  "task_type": "code_generation",
  "metrics": ["exact_match", "semantic_similarity", "valid_syntax"],
  "metadata": {
    "backend": "cloudslang",
    "difficulty": "BEGINNER",
    "domain": "cloud"
  }
}
```

### Configuration Reference

```yaml
# V21 Builder Common Configuration
input: ""                          # Input workflow JSONL (empty = auto-generate)
num_workflows: 100                 # Workflows to generate if no input
output: dataset.jsonl              # Output path
seed: 42                           # Random seed
quality_threshold: 0.5             # Minimum quality score (0-1)
curriculum: true                   # Enable curriculum learning
deduplication: true                # Enable deduplication
balancing: false                   # Enable class balancing
target_per_class: 0                # Target records per class (0=auto)
checkpoint_dir: checkpoints/datasets  # Checkpoint directory
resume: false                      # Resume from checkpoint
max_records: 0                     # Max records (0=unlimited)
log_interval: 1000                 # Log every N records
```

## Pipeline Selection Guide

| Use Case | Pipeline | Command |
|----------|----------|---------|
| Generate raw workflows | V12 | `adf generate` |
| Build SFT training data | V13 | `adf curriculum` + `adf quality` + `adf balance` |
| Ingest real repositories | V14 | `adf ingest` |
| Extract knowledge from code | V15 | `adf extract-knowledge` |
| Production dataset from manifest | V16 | `adf build-production` |
| Build SFT dataset | V21 | `adf build-sft` |
| Build preference dataset | V21 | `adf build-dpo` |
| Build evaluation benchmark | V21 | `adf build-eval` |

## Streaming Guarantees

All pipelines provide:

- **Constant memory**: O(1) memory relative to total dataset size.
- **Early yield**: First records available before generation completes.
- **Graceful shutdown**: Checkpoints enable resume within seconds.
- **Progress reporting**: Real-time counters and throughput metrics.

## Checkpoint/Resume

All pipelines support checkpointing for interrupted operations:

1. Checkpoints are saved at configurable intervals (default every 1000 records).
2. Each checkpoint contains: completed count, random state, seen signatures, and current batch.
3. Resuming loads the latest checkpoint and continues from that point.
4. Checkpoints are stored in a configurable directory with automatic pruning of old checkpoints.
