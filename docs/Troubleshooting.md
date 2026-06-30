# Troubleshooting Guide

## Installation Problems

### Python Version Error

**Symptom:** `Python 3.10 or lower detected` or syntax errors on import.

**Solution:** Ensure Python 3.11+ is installed:

```bash
python --version
# If < 3.11, install from python.org or use pyenv
pyenv install 3.11
pyenv local 3.11
```

### Dependency Conflicts

**Symptom:** `pip install` fails with version conflicts.

**Solutions:**

```bash
# Use a fresh virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install with minimal dependencies
pip install -e ".[test]"

# Or install all dependencies
pip install -e ".[all]"

# If conflicts persist, use uv for faster resolution
pip install uv
uv pip install -e ".[all]"
```

### Platform-Specific Issues

**Windows:**
- WSL2 is recommended for production workloads.
- Native Windows support is experimental. File path handling may differ.
- Use `pip install torch --index-url https://download.pytorch.org/whl/cpu` if CUDA is not available.

**macOS:**
- Apple Silicon (M1/M2/M3) is supported for data generation.
- GPU training on Apple Silicon is not supported (use CPU or remote GPU).
- Install PyTorch for macOS: `pip install torch`.

**Linux:**
- Ubuntu 22.04+ and RHEL 8+ are fully supported.
- Ensure CUDA toolkit is installed for GPU training: `nvidia-smi`.

## Generation Failures

### No Valid Workflows Generated

**Symptom:** `adf generate` produces 0 valid workflows.

**Causes and Solutions:**

1. **Domain not in ontology**: Run `adf stats dataset.jsonl` to check domain coverage. Verify the domain exists in `ontology.yaml`.

2. **Mutation probability too high**: If workflows are invalid after mutation, reduce `mutation_probability` in config:
   ```yaml
   mutation_probability: 0.4  # Default is 0.7
   ```

3. **Repair mode disabled**: Ensure `--no-repair` is not set. Repair fixes common validation failures automatically.

4. **Templates exhausted**: When using `template_only` strategy, generate more templates or add domains.

5. **Seed collision**: Try a different seed: `-s 123` or `-s 456`.

### Generation Hangs or Never Completes

**Symptom:** Generation starts but does not make progress.

**Solutions:**

1. Check batch size: `--batch 200` may cause memory pressure. Reduce to 50 or 100.

2. Enable checkpointing to allow restart: add `checkpoint_frequency: 500` to config.

3. Check available disk space: `adf storage`.

4. For very large generations (1M+), use streaming output to Parquet format:
   ```bash
   adf generate -n 1000000 -o production.parquet -f parquet
   ```

### Generation Produces Low-Diversity Workflows

**Symptom:** All generated workflows look similar.

**Causes and Solutions:**

1. **Strategy too narrow**: Use `--strategy balanced` (default) instead of `template_only`.

2. **Few domains**: Add more domains: `--domains cloud devops security database monitoring`.

3. **Mutation disabled**: Ensure deduplication is on and mutation probability is reasonable.

4. **Too few templates**: Add custom templates for your domain in the templates directory.

## Validation Errors

### Schema Validation Failures

**Symptom:** Workflow fails JSON schema validation.

**Common Errors:**

- `Missing required field: metadata.name`: The workflow metadata lacks a name.
- `Missing required field: metadata.backend`: The backend must be specified.
- `Invalid node_type`: An unrecognized node type was used. Check `NodeType` enum values.

**Solution:** If validation errors occur on generated data, the issue is in the generation logic. Enable repair mode (`remove --no-repair`) or reduce mutation complexity.

### Graph Validation Failures

**Symptom:** Workflow fails DAG validation.

**Common Errors:**

- `Disconnected graph`: Not all nodes are reachable from START or can reach END.
- `Missing start node`: No START node exists in the workflow.
- `Multiple end nodes without merge`: Multiple terminal nodes exist without a MERGE node.
- `Cycle detected`: The graph contains an unintended cycle (loops are handled separately).
- `Invalid edge: source not found`: An edge references a non-existent source node.

**Solution:** These are typically caught and repaired by the repair engine. If they persist, disable mutation or use a simpler strategy.

### Platform Validation Failures

**Symptom:** Workflow is valid IR but invalid for the target platform.

**Common Errors by Backend:**

| Backend | Common Error | Cause |
|---------|-------------|-------|
| CloudSlang | `Missing namespace` | No namespace declaration |
| UiPath | `Invalid activity type` | Unsupported XAML activity |
| LangGraph | `Missing state schema` | No TypedDict state definition |
| Camunda | `Gateway mismatch` | Unbalanced split/join gateways |
| Temporal | `Missing @workflow.defn` | No decorator on workflow class |
| CrewAI | `Agent without role` | Agent has empty role string |
| OpenAI Agents | `Tool without docstring` | Function tool missing docstring |

**Solution:** These indicate that the backend generator needs improvement, or the specific IR pattern is not supported by the platform. Check the backend's supported features list.

## Corpus Ingestion Issues

### Disk Space Exceeded

**Symptom:** `DiskManager` warning or error about workspace size.

**Solutions:**

1. Increase workspace limit: `--max-size-gb 50` (default is 20).
2. Clean up workspace: `adf clean --workspace workspace/corpus`.
3. Set `--no-cleanup` to false (default) so repos are deleted after processing.
4. Reduce `--max-repo-gb 0.5` to skip large repositories.

### Git Clone Failures

**Symptom:** `RepositoryFetcher` error during git clone.

**Common Causes and Solutions:**

1. **Repository too large**: Set `--max-repo-gb 0.5` to skip large repos.
2. **Authentication required**: Use HTTPS URLs for public repos. For private repos, use SSH with configured keys or provide credentials via environment variables.
3. **Network timeout**: Increase git timeout or use local copies.
4. **Repository not found**: Verify the URL is correct and the repository is accessible.

```bash
# Test git access
git ls-remote https://github.com/user/repo.git
```

### Repository Too Large

**Symptom:** Repository is skipped with "exceeds max size" message.

**Solutions:**

1. Increase max repo size: `--max-repo-gb 5.0`.
2. Use local path instead of git URL to avoid cloning.
3. Create a ZIP file of only the relevant directories and use `--source zip`.

### No Workflows Found in Repository

**Symptom:** Repository is processed but produces 0 records.

**Causes and Solutions:**

1. **Technologies not detected**: Run `adf analyze /path/to/repo --verbose` to see what technologies are detected.
2. **Enable specific technologies**: `--enabled-technologies cloudslang ansible`.
3. **File patterns not matching**: Check supported file extensions. The repository may not contain automation files in recognized formats.
4. **Custom technologies**: Add custom parsers for unsupported technologies.

## Knowledge Extraction Problems

### No API Calls Detected

**Symptom:** `extract-api` produces zero records.

**Solutions:**

1. Check if the repository uses supported SDKs (boto3, google-cloud, azure-mgmt, kubernetes-client, requests).
2. Increase `--max-apis` if APIs exist but are being capped.
3. Run `adf analyze /path/to/repo --verbose` to see file analysis.

### No Patterns Extracted

**Symptom:** `extract-patterns` produces zero records.

**Solutions:**

1. The repository may not contain workflow definitions. Use `adf crawl` first to extract workflows.
2. Check that workflow files have the expected format and structure.
3. Patterns require workflows to analyze. If no workflows exist, no patterns can be extracted.

### Ontology Building Fails

**Symptom:** `build-ontology` errors.

**Solutions:**

1. Ensure the repository path exists and contains source files.
2. Check write permissions for the output directory.
3. Reduce the repository scope: use a specific subdirectory.

## Training Failures

### Out of Memory (OOM)

**Symptom:** CUDA out of memory error during training.

**Solutions:**

1. **Reduce batch size**: `--batch-size 1`.
2. **Reduce sequence length**: `--max-seq-length 4096` or `2048`.
3. **Enable 4-bit quantization**: This is enabled by default. Ensure `--no-4bit` is not set.
4. **Use gradient checkpointing**: The `UnslothTrainer` enables this by default. Disable `use_flash_attention: false` if flash attention uses too much memory.
5. **Use a smaller model**: Switch from 7B to 1.5B or 0.5B.
6. **Reduce LoRA rank**: `--lora-r 8` instead of 16.
7. **Use the hardware profile**: `--hardware rtx_3060` auto-configures for 12 GB VRAM.

```bash
# Example: Train Qwen2.5-1.5B on 8 GB GPU
adf train --model unsloth/Qwen2.5-1.5B-bnb-4bit \
  --batch-size 1 --grad-accum 8 \
  --max-seq-length 2048 --hardware rtx_3060
```

### CUDA Errors

**Symptom:** `CUDA error: device-side assert triggered`, `CUDA error: out of memory`, etc.

**Solutions:**

1. Verify CUDA installation: `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`.
2. Update drivers: `nvidia-smi` shows the driver version. Update to 525+ for CUDA 12.
3. Clear CUDA cache: `torch.cuda.empty_cache()` or restart the training process.
4. Use CPU-only mode for testing: set `CUDA_VISIBLE_DEVICES=""`.

```bash
# Test CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
```

### Checkpoint Corruption

**Symptom:** `Checkpoint load failed` or `Incompatible checkpoint state`.

**Solutions:**

1. Checkpoint format may have changed between versions. Use the same version to resume.
2. Delete the corrupted checkpoint and start fresh:
   ```bash
   rm -rf checkpoints/trainer/
   ```
3. Ensure sufficient disk space for checkpoint writes.
4. Checkpoint files are written atomically; if the process was killed during a write, the checkpoint may be incomplete. The system should detect this and fall back to the previous checkpoint.

### Training Produces Poor Results

**Symptom:** Model evaluation shows low accuracy after training.

**Solutions:**

1. **Check dataset quality**: Run `adf quality sft.jsonl --threshold 0.5` to ensure records meet quality standards.
2. **Verify curriculum**: Ensure curriculum learning is enabled: `--no-curriculum` should not be set.
3. **Check learning rate**: The default `2e-5` may be too high for some models. Try `1e-5` or `5e-6`.
4. **Increase epochs**: Default 3 epochs may not be enough for large datasets. Try 5-10 epochs.
5. **Check dataset size**: Ensure you have enough data. Aim for at least 10,000 records for meaningful fine-tuning.
6. **Check for data leakage**: Ensure training and evaluation sets do not overlap.
7. **Verify tokenization**: Check that `max_seq_length` is appropriate for your data.

## CLI Errors

### Missing Arguments

**Symptom:** `error: the following arguments are required: input`

**Solution:** Provide the required positional argument. Check the command help:

```bash
adf <command> --help
```

### Invalid Configuration File

**Symptom:** `Error loading config file` or `Invalid config format`.

**Solutions:**

1. Ensure the config file is valid YAML or JSON:
   ```bash
   python -c "import yaml; yaml.safe_load(open('config.yaml'))"
   ```
2. Check that config keys match expected parameter names.
3. Ensure the config file path is correct and readable.

### File Format Issues

**Symptom:** `Error reading file: invalid format`.

**Solutions:**

1. Verify the file is in the expected format (JSONL, Parquet, etc.).
2. For JSONL, check that each line is valid JSON:
   ```bash
   python -c "import json; [json.loads(l) for l in open('file.jsonl') if l.strip()]"
   ```
3. For Parquet, verify with `pyarrow`:
   ```bash
   python -c "import pyarrow.parquet as pq; print(pq.read_metadata('file.parquet'))"
   ```

## Plugin Loading Failures

### Plugin Not Found

**Symptom:** `Backend 'my_backend' not found` or `Plugin manager could not load backend`.

**Solutions:**

1. Verify the plugin directory exists under `plugins/backends/<name>/`.
2. Ensure the plugin directory has an `__init__.py` file.
3. Check that the plugin class is exported in `__init__.py`.
4. Verify the plugin class extends `BackendPlugin` and implements all abstract methods.

```bash
# List available backends
python -c "from automation_dataset_factory.factory.plugins.manager import PluginManager; pm = PluginManager(); print(pm.list_backends())"
```

### Import Error in Plugin

**Symptom:** `ImportError` when loading a plugin.

**Solutions:**

1. Check the plugin's import statements for correctness.
2. Ensure any plugin dependencies are installed.
3. Verify Python path includes the automation_dataset_factory package.

## Performance Issues

### Slow Generation

**Symptom:** Generation throughput is lower than expected.

**Solutions:**

1. **Increase batch size**: `--batch 500` or higher for larger throughput.
2. **Disable validation**: `--no-validate` (not recommended for production).
3. **Disable repair**: `--no-repair` (not recommended for production).
4. **Stream to Parquet**: Parquet writes are faster than JSONL for large datasets.
5. **Use multiple workers**: For corpus ingestion, increase `-w` to match CPU count.
6. **Profile generation**: Use `adf benchmark -n 5000` to measure baseline.

### Memory Leaks

**Symptom:** Memory usage grows continuously during generation.

**Solutions:**

1. Ensure streaming mode is enabled (default). Batch mode collects all records in memory.
2. Check for circular references in custom plugins or callbacks.
3. Reduce batch size to limit in-flight records.
4. Use `gc.collect()` periodically in custom code.

### I/O Bottlenecks

**Symptom:** Disk I/O is the limiting factor.

**Solutions:**

1. Use SSD instead of HDD for output directories.
2. Write to a different drive than input data.
3. Use Parquet format (less I/O due to compression and columnar layout).
4. Reduce checkpoint frequency: `checkpoint_frequency: 5000`.
5. For network-based sources, consider local caching.

## Debugging Techniques

### Enable Verbose Logging

Set the log level to DEBUG for detailed output:

```bash
# Environment variable
export ADF_LOG_LEVEL=DEBUG

# Or set in Python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Validate a Single Workflow

```bash
# Generate a small sample and validate
adf sample -n 5 -o sample.jsonl
adf validate sample.jsonl

# Preview a specific workflow
adf preview sample.jsonl --format mermaid
```

### Profile Generation

```bash
# Benchmark generation performance
adf benchmark -n 5000

# Monitor system resources during generation
# (in another terminal)
watch -n 1 nvidia-smi  # GPU monitoring
```

### Inspect Checkpoints

```bash
# View checkpoint state
adf checkpoint show --checkpoint checkpoints/corpus

# View checkpoint history
ls -la checkpoints/corpus/
```

### Test Backend Generation

```python
from automation_dataset_factory.factory.plugins.manager import PluginManager
from automation_dataset_factory.factory.ir.models import Workflow

pm = PluginManager()
backend = pm.get_backend("cloudslang")

# Create a simple workflow
workflow = Workflow()
# ... add nodes and edges ...

# Generate platform code
code = backend.generate(workflow)
print(code)
```

## Logging Configuration

Logging is configured via environment variables or a logging configuration file:

```yaml
# logging.yaml
version: 1
formatters:
  detailed:
    format: '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    formatter: detailed
  file:
    class: logging.FileHandler
    filename: adf.log
    level: DEBUG
    formatter: detailed
loggers:
  automation_dataset_factory:
    level: DEBUG
    handlers: [console, file]
```

Set the config file:

```bash
export ADF_LOG_CONFIG=/path/to/logging.yaml
```

## Getting Help

If you encounter issues not covered in this guide:

1. **Check the documentation**: Review `docs/` for detailed information on specific topics.
2. **GitHub Issues**: Open an issue at https://github.com/Tejas163/automation-dataset-factory/issues
3. **Check existing issues**: Search for similar problems before creating a new issue.
4. **Provide reproduction steps**: When reporting issues, include:
   - Command executed and full output.
   - Python version and platform.
   - Relevant configuration files.
   - Sample data that reproduces the issue.
   - Checkpoint files if the issue is resume-related.
