# Python API Usage Examples

## 1. Synthesis: Generate Synthetic Workflow Dataset

```python
from automation_dataset_factory.factory.synthesis.engine import (
    SynthesisEngine,
    SynthesisConfig,
)
from automation_dataset_factory.factory.exporters.base import get_exporter

# Configure the generation
config = SynthesisConfig(
    num_workflows=10000,
    batch_size=100,
    seed=42,
    strategy="balanced",
    domains=[
        "cloud_compute",
        "cloud_networking",
        "devops_pipeline",
        "kubernetes",
        "security_operations",
    ],
    validate=True,
    repair=True,
    deduplicate=True,
    output_format="jsonl",
    output_path="datasets/generated.jsonl",
)

# Create engine and generate
engine = SynthesisEngine(config)
workflows = list(engine.generate())

print(f"Generated {len(workflows)} workflows")
stats = engine.get_stats()
print(f"Valid: {stats['validation_stats']['passed']}")
print(f"Repaired: {stats['validation_stats']['repaired']}")

# Export to file
exporter = get_exporter("jsonl")
path = exporter.export_batch(workflows, "datasets/generated.jsonl")
print(f"Exported to: {path}")

# Export to parquet
parquet_exporter = get_exporter("parquet")
path = parquet_exporter.export_batch(workflows, "datasets/generated.parquet")
print(f"Parquet exported to: {path}")
```

## 2. SFT Dataset Builder: Convert Workflows to Instruction Tuning Records

```python
from automation_dataset_factory.factory.synthesis.engine import (
    SynthesisEngine,
    SynthesisConfig,
)
from automation_dataset_factory.factory.datasets.sft.builder import (
    SFTDatasetBuilder,
)
from automation_dataset_factory.factory.datasets.base import BuilderConfig

# Generate source workflows
syn_config = SynthesisConfig(num_workflows=5000, seed=42)
engine = SynthesisEngine(syn_config)
workflows = list(engine.generate())

# Configure and build SFT dataset
builder_config = BuilderConfig(
    output="datasets/sft_records.jsonl",
    quality_threshold=0.4,
    curriculum=True,
    deduplication=True,
    balancing=False,
    log_interval=1000,
)
builder = SFTDatasetBuilder(builder_config)

# Process workflows into SFT records
for wf in workflows:
    for record in builder.workflow_to_records(wf):
        print(f"SFT record: {record.instruction[:60]}...")

# Build to file
count = builder.build_to_file(iter(workflows))
print(f"Built {count} SFT records")

# Get builder statistics
stats = builder.get_stats()
print(f"Emitted: {stats['emitted']}")
print(f"Quality filtered: {stats['filtered_by_quality']}")
print(f"Deduplicated: {stats['deduplicated']}")
```

## 3. DPO Dataset Builder: Preference Pairs

```python
from automation_dataset_factory.factory.synthesis.engine import (
    SynthesisEngine,
    SynthesisConfig,
)
from automation_dataset_factory.factory.datasets.dpo.builder import (
    DPODatasetBuilder,
)
from automation_dataset_factory.factory.datasets.base import BuilderConfig

syn_config = SynthesisConfig(num_workflows=2000, seed=42)
engine = SynthesisEngine(syn_config)
workflows = list(engine.generate())

config = BuilderConfig(output="datasets/dpo_records.jsonl", quality_threshold=0.5)
builder = DPODatasetBuilder(config)
count = builder.build_to_file(iter(workflows))
print(f"Built {count} DPO records")

# Each DPO record has chosen/rejected pairs
for wf in workflows:
    for record in builder.workflow_to_records(wf):
        print(f"Instruction: {record.instruction[:50]}...")
        print(f"Chosen: {record.chosen[:50]}...")
        print(f"Rejected: {record.rejected[:50]}...")
        print(f"Domain: {record.domain}, Difficulty: {record.difficulty}")
        break
    break
```

## 4. GRPO Dataset Builder: Group Reward Scores

```python
from automation_dataset_factory.factory.synthesis.engine import (
    SynthesisEngine,
    SynthesisConfig,
)
from automation_dataset_factory.factory.datasets.grpo.builder import (
    GRPODatasetBuilder,
)
from automation_dataset_factory.factory.datasets.base import BuilderConfig

syn_config = SynthesisConfig(num_workflows=1000, seed=42)
engine = SynthesisEngine(syn_config)
workflows = list(engine.generate())

config = BuilderConfig(output="datasets/grpo_records.jsonl", quality_threshold=0.5)
builder = GRPODatasetBuilder(config)

for wf in workflows:
    for record in builder.workflow_to_records(wf):
        print(f"Instruction: {record.instruction[:50]}...")
        print(f"Completions: {len(record.completions)}")
        print(f"Rewards: {record.rewards}")
        print(f"Advantages: {record.advantages}")
        break
    break
```

## 5. Knowledge Extraction: Extract from Repository

```python
import os
from automation_dataset_factory.factory.knowledge import (
    KnowledgeExtractionEngine,
)
from automation_dataset_factory.factory.ingest.scanner import (
    RepositoryScanner,
)
from automation_dataset_factory.factory.ingest.detector import (
    TechnologyDetector,
)

# Scan the repository
repo_path = "repos/enterprise-automation"
scanner = RepositoryScanner()
scan = scanner.scan(repo_path)

detector = TechnologyDetector()
technologies = detector.detect(repo_path, scan.all_files)

print(f"Repository: {repo_path}")
print(f"Files: {scan.total_files}")
print(f"Technologies: {list(technologies.keys())}")

# Extract all knowledge types
engine = KnowledgeExtractionEngine(
    max_apis=100,
    max_errors=200,
    max_examples=100,
)

records = []
for ctx in engine.extract_all(repo_path, scan.all_files, technologies, []):
    if hasattr(ctx, "to_dict"):
        records.append(ctx)

print(f"Extracted {len(records)} knowledge records")

# Use individual extractors
api_records = list(engine.extract_api(
    scan.all_files[0] if scan.all_files else "",
    technology="cloudslang",
))
print(f"API records from single file: {len(api_records)}")

error_records = list(engine.extract_errors(
    scan.all_files[:10],
    repo_path,
    technology="cloudslang",
))
print(f"Error records from 10 files: {len(error_records)}")
```

## 6. Ontology Builder: Build Enterprise Ontology

```python
from automation_dataset_factory.factory.knowledge.ontology_builder import (
    OntologyBuilder,
)
from automation_dataset_factory.factory.ingest.scanner import (
    RepositoryScanner,
)
from automation_dataset_factory.factory.ingest.detector import (
    TechnologyDetector,
)

repo_path = "repos/enterprise-automation"
scanner = RepositoryScanner()
scan = scanner.scan(repo_path)

detector = TechnologyDetector()
technologies = detector.detect(repo_path, scan.all_files)

builder = OntologyBuilder()
ontology = builder.build_from_repository(
    repo_path=repo_path,
    technologies=technologies,
    files=scan.all_files,
    workflows=[],
)

print(f"Services: {len(ontology.services)}")
for service in ontology.services:
    print(f"  {service.name} ({service.type}): {len(service.actions)} actions")

print(f"Actions: {len(ontology.actions)}")
for action in ontology.actions[:5]:
    print(f"  {action.name}: {len(action.inputs)} inputs -> {len(action.outputs)} outputs")

print(f"Roles: {len(ontology.roles)}")
for role in ontology.roles:
    print(f"  {role.name}: {len(role.permissions)} permissions")

# Export to file
path = builder.export_ontology(ontology, "ontology.yaml")
print(f"Ontology exported to: {path}")
```

## 7. Corpus Pipeline: Ingest Repositories

```python
from automation_dataset_factory.factory.corpus.pipeline import (
    CorpusPipeline,
)
from automation_dataset_factory.factory.corpus.config import (
    CorpusConfig,
    CorpusWorkspace,
    CorpusProcessing,
    CorpusDataset,
    CorpusTechnologies,
    CorpusFilters,
)

# Build configuration
config = CorpusConfig(
    workspace=CorpusWorkspace(
        path="workspace/corpus",
        max_size_gb=50,
        max_repo_size_gb=2,
        cleanup_on_exit=True,
    ),
    processing=CorpusProcessing(
        workers=8,
        max_retries_per_repo=3,
        shallow_clone_depth=1,
    ),
    dataset=CorpusDataset(
        format="jsonl",
        output="datasets/corpus_sft.jsonl",
        quality_threshold=0.4,
        max_records_per_repo=200,
    ),
    technologies=CorpusTechnologies(
        enabled=["cloudslang", "terraform", "kubernetes", "github_actions"],
    ),
    filters=CorpusFilters(
        exclude_patterns=[".git/", "node_modules/", "*.png"],
        max_file_size_mb=10,
    ),
)

# Create pipeline
pipeline = CorpusPipeline(config)

# Process repositories
repo_sources = [
    "https://github.com/cloudslang/cloud-slang-content",
    "https://github.com/hashicorp/terraform-provider-aws",
]

progress = pipeline.run(repo_sources)
print(f"Repos processed: {progress.repos_processed}")
print(f"Records written: {progress.records_written}")
print(f"Quality rejected: {progress.records_quality_rejected}")
print(f"Records/second: {progress.records_per_second:.1f}")

# Resume from checkpoint
resumed_progress = pipeline.resume(repo_sources)
print(f"Resumed: {resumed_progress.repos_processed} repos")

# Crawl a single repo
records = list(pipeline.generate_records_from_repo(
    "https://github.com/ansible/ansible-examples"
))
print(f"Generated {len(records)} records from single repo")
```

## 8. Training Orchestrator: Full Training Loop

```python
from automation_dataset_factory.factory.trainer.orchestrator import (
    TrainingOrchestrator,
    OrchestratorConfig,
)

# Configure training
config = OrchestratorConfig(
    dataset_dir="dataset",
    output_dir="output",
    checkpoint_dir="checkpoints/trainer",
    model_name_or_path="unsloth/Qwen2.5-7B-bnb-4bit",
    model_type="Qwen2.5",
    max_seq_length=8192,
    batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    num_train_epochs=3,
    use_4bit=True,
    use_lora=True,
    lora_r=16,
    use_curriculum=True,
    run_evaluation=True,
    run_benchmark=True,
    export_gguf=True,
    hardware_profile="",
)

# Initialize
orchestrator = TrainingOrchestrator(config)
print(f"Phase: {orchestrator.progress.phase}")

# Load model
orchestrator.initialize()
orchestrator.load_model()
print("Model loaded")

# Load dataset
records = orchestrator.load_dataset()
print(f"Loaded {len(records)} records")

# Run curriculum
curriculum_result = orchestrator.run_curriculum(records)
print(f"Curriculum stages: {len(curriculum_result.stages)}")

# Train
train_result = orchestrator.train(train_dataset=None)
if train_result:
    print(f"Training loss: {train_result.get('training_loss')}")
    print(f"Global steps: {train_result.get('global_step')}")

# Evaluate
if config.run_evaluation:
    eval_result = orchestrator.evaluate(eval_dataset=None)
    print(f"Perplexity: {eval_result.perplexity:.4f}")
    print(f"Accuracy: {eval_result.accuracy:.4f}")

# Benchmark
if config.run_benchmark:
    bench_result = orchestrator.benchmark()
    print(f"Benchmark accuracy: {bench_result.overall_accuracy:.2%}")

# Merge LoRA
merge_result = orchestrator.merge()
print(f"Merged model: {merge_result.output_path}")

# Export GGUF
if config.export_gguf:
    gguf_result = orchestrator.export_gguf()
    print(f"GGUF: {gguf_result.output_path} ({gguf_result.file_size_bytes / 1e6:.1f} MB)")

# Generate model card
orchestrator.generate_model_card()

# Export all artifacts
export_result = orchestrator.export_model()
print(f"Export paths: {list(export_result.exported_paths.keys())}")
```

## 9. Experiment Manager: Track Training Runs

```python
from automation_dataset_factory.factory.experiments.manager import (
    ExperimentManager,
)
from automation_dataset_factory.factory.experiments.config import (
    ExperimentConfig,
    RunConfig,
)

# Create experiment manager
mgr = ExperimentManager(db_path="experiments.db")

# Create an experiment
exp = mgr.create_experiment(
    name="lora-rank-comparison",
    description="Compare LoRA rank 16 vs 32 on Qwen2.5-7B",
    tags=["lora", "qwen2.5", "hyperparameter-search"],
)
print(f"Created experiment: {exp['id']}")

# List experiments
experiments = mgr.list_experiments()
print(f"Total experiments: {len(experiments)}")

# Start a training run
run_config = RunConfig(
    base_model="unsloth/Qwen2.5-7B-bnb-4bit",
    hyperparameters={
        "lora_r": 16,
        "learning_rate": 2e-5,
        "batch_size": 2,
    },
)
run = mgr.start_run(
    experiment_id=exp["id"],
    config=run_config,
)
print(f"Started run: {run.id}")

# Log training metrics
mgr.log_loss(run.id, loss=0.4321, step=1000)
mgr.log_loss(run.id, loss=0.3215, step=2000)
mgr.log_metric(run.id, "accuracy", 0.8345, step=48000)
mgr.log_eval(run.id, {"perplexity": 1.2345, "bleu": 0.7214}, step=48000)

# Log artifacts
mgr.log_checkpoint(run.id, "checkpoints/trainer/step_48000", step=48000)
mgr.log_artifact(run.id, "output/merged")

# Finish the run
from automation_dataset_factory.factory.experiments.run import RunStatus
mgr.finish_run(run.id, status=RunStatus.COMPLETED)

# Compare runs
run_ids = [run.id]
if len(run_ids) >= 2:
    comparison = mgr.compare_runs(run_ids[:2])
    report = comparison.generate_report("markdown")
    print(report)
```

## 10. Quality Pipeline: Filter and Balance

```python
from automation_dataset_factory.factory.quality.scorer import (
    QualityScorer,
    QualityConfig,
)
from automation_dataset_factory.factory.curriculum.assigner import (
    CurriculumAssigner,
)
from automation_dataset_factory.factory.balancer.engine import (
    BalancerEngine,
    BalancerConfig,
)
from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata

# Sample SFT records
records = [
    SFTRecord(
        id=f"rec-{i}",
        instruction=f"Deploy instance {i}",
        output=f"steps: [create_{i}, configure_{i}]" if i % 2 == 0 else "",
        task="deploy",
        domain=["cloud_compute", "kubernetes"][i % 2],
        difficulty="INTERMEDIATE",
        metadata=SFTMetadata(backend="cloudslang"),
    )
    for i in range(100)
]

# Quality scoring
qconfig = QualityConfig(min_instruction_length=10, max_instruction_length=2048)
scorer = QualityScorer(qconfig)

for rec in records:
    score = scorer.score_record(rec)
    rec.metadata.quality_score = score.overall
    acceptable = scorer.is_acceptable(score, threshold=0.5)
    if not acceptable:
        print(f"Rejected: {rec.id} (score={score.overall:.2f})")

# Curriculum assignment
assigner = CurriculumAssigner()
for rec in records:
    level = assigner.assign_record(rec)
    rec.metadata.curriculum_level = level.value
    print(f"{rec.id}: curriculum level = {level.value}")

# Class balancing
balancer = BalancerEngine(BalancerConfig(seed=42))
result = balancer.balance(records, dimensions=["domain"])
print(f"Before: {len(records)}, After: {len(result.records)}")
for cls, count in result.balanced_counts.items():
    print(f"  {cls}: {count}")
```
