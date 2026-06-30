# Frequently Asked Questions

## 1. What problem does Automation Dataset Factory solve?

Training small language models (SLMs) on enterprise automation tasks requires large volumes of high-quality, diverse training data. Real enterprise automation workflows are expensive to collect, often proprietary, narrow in coverage, and imbalanced toward common patterns. This framework solves these problems by generating validated, curriculum-tagged synthetic workflows at scale using a compiler pipeline architecture. It produces millions of diverse, platform-agnostic training examples that are validated for correctness and tagged with difficulty levels for curriculum learning.

## 2. How is this different from other dataset generators?

Most synthetic data generators either generate unstructured text or target a single platform. Automation Dataset Factory differs in several key ways:

- **IR-First Architecture**: All workflows pass through a canonical Intermediate Representation before platform code generation. This enables cross-platform training and simplifies adding new platforms.
- **Compiler Pipeline**: Generation follows staged compilation with planning, DAG construction, semantic analysis, code generation, validation, and repair.
- **Streaming by Default**: Maintains constant memory usage regardless of dataset size.
- **Built-in Validation**: Every workflow is validated for schema, graph structure, IR correctness, and platform-specific rules.
- **Curriculum Awareness**: Every record is tagged with a difficulty level (BEGINNER through EXPERT) for staged training.
- **Multiple Dataset Types**: Supports SFT, DPO, ORPO, KTO, GRPO, RLVR, and evaluation datasets from a single pipeline.
- **Checkpoint/Resume**: All operations can be interrupted and resumed without data loss.
- **End-to-End Pipeline**: Covers data generation, quality filtering, training, evaluation, and deployment.

## 3. What are the system requirements?

**Minimum:**
- Python 3.11 or higher
- 8 GB RAM
- 10 GB free disk space
- Any modern CPU

**Recommended for data generation:**
- Python 3.11+
- 32 GB RAM
- 100 GB SSD
- Multi-core CPU (8+ cores)

**Recommended for training:**
- Python 3.11+
- 64 GB RAM
- NVIDIA GPU with 8 GB+ VRAM (RTX 3060 minimum)
- 200 GB SSD
- CUDA 12.1+

**Supported operating systems:**
- Linux (Ubuntu 22.04+, RHEL 8+)
- macOS (12+)
- Windows (via WSL2; native support is experimental)

## 4. Can I use my own data?

Yes. The framework supports ingesting your own repositories through several mechanisms:

- **V14 Corpus Builder**: Ingest git repositories, local directories, and ZIP files. The system automatically detects automation technologies and extracts workflows and knowledge.
- **V16 Production Builder**: Process a manifest file listing multiple repositories with per-repo configuration.
- **Direct Input**: You can provide your own workflow JSONL files to any V21 dataset builder.

Ingested data is combined with synthetically generated data during quality scoring, curriculum assignment, and deduplication.

## 5. How do I add a new backend platform?

Adding a new backend requires creating a plugin in `automation_dataset_factory/factory/plugins/backends/<name>/`:

1. Create the directory structure: `backend.py`, `validator.py`, `templates/`.
2. Implement the `BackendPlugin` abstract class with `generate()` and `validate()` methods.
3. Create 5-10 workflow templates in the `templates/` directory.
4. The plugin is auto-discovered by the plugin manager.

No core framework changes are needed. The new backend immediately benefits from the entire generation pipeline, validation, curriculum assignment, and quality scoring.

See the [BackendPlugins](BackendPlugins.md) documentation for detailed instructions.

## 6. How do I add a new domain?

Domains are defined in the ontology YAML file. To add a new domain:

1. Edit `ontology.yaml` or create a custom ontology file.
2. Add your domain under the `domains` section with relevant actions, entities, and relationships.
3. Optionally, add domain-specific workflow templates in the templates directory.
4. Reference your domain when generating: `adf generate --domains my_new_domain`.

The ontology loader will incorporate the new domain's actions into the planner, enabling generation of domain-specific workflows.

## 7. How large of a dataset can I generate?

There is no upper limit. The framework uses streaming I/O to maintain constant memory usage regardless of dataset size. We have tested generation at scales up to 10 million records on a single machine with 16 GB RAM.

For production-scale builds:

- **Single machine**: Up to 10M+ records.
- **With checkpointing**: Unlimited; resume if interrupted.
- **Memory usage**: Approximately 50-100 MB regardless of dataset size.
- **Disk usage**: Depends on output format and compression.

Example throughput on consumer hardware:
- 10,000 workflows in approximately 30 seconds.
- 1,000,000 workflows in approximately 1 hour.
- 10,000,000 workflows in approximately 12 hours.

## 8. What are the hardware requirements for training?

Training requirements depend on model size and configuration:

| Model | Method | Min VRAM | Recommended GPU | Training Time (1M records) |
|-------|--------|----------|-----------------|---------------------------|
| Qwen2.5-0.5B | LoRA | 4 GB | RTX 3060 | 2-3 hours |
| Qwen2.5-1.5B | LoRA | 6 GB | RTX 3060 | 4-6 hours |
| Qwen2.5-7B | QLoRA (4-bit) | 8 GB | RTX 3090 | 8-12 hours |
| Qwen2.5-7B | LoRA | 16 GB | RTX 4090 | 6-10 hours |
| Qwen2.5-14B | QLoRA (4-bit) | 16 GB | RTX 4090 | 12-18 hours |
| Qwen2.5-32B | QLoRA (4-bit) | 24 GB | A100 80GB | 20-30 hours |
| Qwen2.5-72B | QLoRA (4-bit) | 48 GB | A100 80GB | 40-60 hours |

The `--hardware` flag auto-configures batch size and gradient accumulation for common GPU profiles.

## 9. What model architectures are supported?

The V18 Training Orchestrator supports these architectures:

- **Qwen2.5**: 0.5B, 1.5B, 3B, 7B, 14B, 32B, 72B (default: 7B)
- **Qwen3**: 4B, 8B, 14B, 32B, 72B, 235B
- **Llama3**: Llama-3.2 1B/3B, Llama-3.1 8B/70B/405B
- **Mistral**: Mistral-7B-v0.3, Mixtral-8x7B
- **Phi**: Phi-3.5-mini (3.8B), Phi-3-medium (14B)
- **Gemma**: Gemma-2 2B/7B, Gemma-2 27B

Unsloth provides optimized kernels for all supported architectures with 2x faster training and 50% less memory.

## 10. How do I resume interrupted operations?

All major operations support checkpointing and resume:

```bash
# Resume corpus ingestion
adf resume sources.txt --checkpoint checkpoints/corpus

# Resume production build
adf resume-production manifest.yaml --checkpoint checkpoints/production

# Resume training
adf resume-training --checkpoint-dir checkpoints/trainer

# Resume flywheel
adf flywheel ... --resume checkpoints/flywheel
```

When resuming, the system loads the latest checkpoint, skips completed work, and continues from where it left off. Checkpoints are saved at configurable intervals (default every 1000 records or every 10 repos).

## 11. How does checkpointing work?

Checkpoints capture the complete state needed to resume an operation:

- **Completed items**: Lists of successfully processed items (repos, workflows, batches).
- **Current progress**: Counts of records generated, validated, and written.
- **Random state**: Seeded RNG state for deterministic continuation.
- **Configuration**: Pipeline configuration at start time for compatibility checks.
- **Deduplication state**: Seen signatures to avoid reproducing duplicates.

Checkpoints are stored as JSON files in a configurable directory (default: `checkpoints/`). The system:

1. Saves checkpoints at configurable intervals (default every 1000 records).
2. Keeps the last N checkpoints (default 5).
3. Performs atomic writes to prevent corruption.
4. Validates checkpoint integrity on load.

## 12. What are the differences between output formats?

| Format | Compression | Query Performance | Human Readable | Use Case |
|--------|-------------|-------------------|----------------|----------|
| JSONL | None (gzip manually) | Sequential scan | Yes | Default, debug, streaming |
| Parquet | Snappy (built-in) | Columnar, fast | No | Production, analytics |
| CSV | None | Table-based | Yes | Excel, data science |
| SQLite | None | Indexed queries | Partial | Single-file storage |
| Arrow | None | Zero-copy, in-memory | No | ML pipelines, fast loading |
| DuckDB | None | Analytical SQL | No | Large dataset analysis |

**JSONL** is the default format. It is human-readable and supports streaming. Each line is a complete JSON object representing one record (workflow or SFT record).

**Parquet** is recommended for production use. It provides:
- 3-5x better compression than JSONL.
- Columnar access for fast queries on specific fields.
- Native integration with PyTorch, TensorFlow, and HuggingFace datasets.
- Schema enforcement.

## 13. How do I contribute?

Contributions are welcome. The project follows standard open-source practices:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-feature`.
3. Make your changes following the coding standards.
4. Write tests for new functionality.
5. Run the test suite: `pytest tests/`.
6. Submit a pull request.

**Areas for contribution:**
- New backend plugins for additional automation platforms.
- Additional domain ontologies.
- Performance optimizations for large-scale generation.
- New mutation types for increased data diversity.
- Additional parser implementations.
- Documentation improvements.
- Bug fixes and edge case handling.

## 14. What performance optimization tips are available?

**Data Generation:**
- Increase `--batch` size for higher throughput (start at 200, adjust based on available RAM).
- Use Parquet output for faster writes and smaller files.
- Adjust `difficulty_distribution` to match your training needs (skip levels you do not need).
- Disable validation with `--no-validate` if you trust the pipeline (not recommended for production).

**Corpus Ingestion:**
- Increase `--workers` to match CPU core count.
- Use shallow git clones (`--shallow 1`) for faster fetching.
- Set `--max-records` to a reasonable limit per repo.
- Monitor disk usage with `adf storage`.

**Training:**
- Use hardware profiles (`--hardware rtx_4090`) to auto-configure batch size and gradient accumulation.
- Enable flash attention 2 for 2-3x faster training.
- Use QLoRA (4-bit) to train larger models on limited hardware.
- Disable curriculum learning if your data is already structured for staged training.
- Use gradient checkpointing to trade compute for memory.

**General:**
- Enable checkpointing for all long-running operations.
- Use DuckDB format for analytical queries on large datasets.
- Stream results rather than collecting in memory.

## 15. How do I troubleshoot common issues?

**Generation produces no valid workflows:**
- Check that your domain is present in the ontology: `adf stats dataset.jsonl`.
- Reduce mutation probability if mutations produce invalid workflows.
- Enable repair mode if disabled: remove `--no-repair`.

**Corpus ingestion is slow:**
- Increase parallel workers: `-w 8` or `-w 16`.
- Reduce shallow clone depth: `--shallow 1`.
- Check network speed for git operations.
- Use local copies for repositories you have on disk.

**Training runs out of memory:**
- Reduce batch size: `--batch-size 1`.
- Enable 4-bit quantization (default).
- Reduce `--max-seq-length` to 4096 or 2048.
- Enable gradient checkpointing.
- Use a smaller model (Qwen2.5-1.5B instead of 7B).

**CLI command fails with "module not found":**
- Ensure all dependencies are installed: `pip install -e ".[all]"`.
- Check Python version: must be 3.11+.
- Check that you are running from the correct virtual environment.

**Checkpoint loading fails:**
- Checkpoints are version-specific. Ensure you are using the same version that created the checkpoint.
- Checkpoint files may be corrupted. Use `adf checkpoint prune` to clean old checkpoints.
- The checkpoint directory structure may have changed. Use `--checkpoint` to specify the correct path.

## 16. Can I generate datasets without an internet connection?

Yes, with some limitations:
- **Local generation** (V12) works fully offline for all workflow generation and dataset building.
- **Corpus ingestion** requires repositories to be available locally or in ZIP format.
- **Knowledge extraction** works on local directories without any network access.
- **Model training and inference** requires the model file to be downloaded first (can be done online, then used offline).
- **Ontology files** are loaded from the local filesystem and can be customized without internet access.

## 17. How does the framework handle deduplication?

Deduplication works at multiple levels:

1. **Signature-based**: A hash is computed from the workflow's node types, edge structure, and parameters. Identical hashes are considered duplicates.
2. **Semantic**: Workflows with different structure but equivalent semantics can be detected through graph isomorphism checks.
3. **Content**: For SFT records, the instruction-output pair is hashed for exact match detection.

Deduplication can be disabled with `--no-dedup` when you want to preserve duplicate patterns (e.g., for over-representing common cases).

## 18. What is the IR and why is it important?

The Intermediate Representation (IR) is a canonical DAG-based model for automation workflows. It has 33 node types (TASK, CONDITION, LOOP, PARALLEL, etc.) and 14 edge types (SEQUENCE, CONDITIONAL_TRUE, PARALLEL_FANOUT, etc.).

The IR matters because it:
- Decouples automation semantics from platform-specific syntax.
- Enables cross-platform training: a model trained on IR can generate code for any backend.
- Provides a single validation target that benefits all backends.
- Enables rich analysis: graph algorithms, complexity scoring, pattern detection.
- Supports curriculum assignment based on structural properties.

## 19. How do I integrate with HuggingFace?

Integration points:

- **Dataset loading**: Use `datasets.load_dataset()` with JSONL or Parquet files produced by the framework.
- **Model publishing**: Use `adf publish` or the HuggingFace Hub CLI to push trained models.
- **Model loading**: Use `--model` with any HuggingFace model ID (e.g., `unsloth/Qwen2.5-7B-bnb-4bit`).
- **Dataset publishing**: Use `adf register-dataset` and push to the Hub with the HuggingFace datasets library.

The framework produces datasets in standard formats compatible with the HuggingFace ecosystem.

## 20. What is the evaluation flywheel?

The V19 flywheel is an automated pipeline that closes the loop between evaluation and improvement:

1. **Evaluate**: Run the model on benchmark datasets across all backends.
2. **Analyze errors**: Identify patterns in model failures (missing error handling, wrong syntax, etc.).
3. **Mine hard examples**: Extract the most informative failure cases.
4. **Regenerate data**: Generate additional training data targeting the identified weaknesses.
5. **Retrain**: Train a new model on the augmented dataset.
6. **Repeat**: Continue until improvement plateaus.

This creates a virtuous cycle where the model continuously improves based on its own weaknesses. The flywheel is fully automated and can run headlessly for multiple iterations.
