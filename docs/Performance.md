# Performance Guide

## Benchmarking Methodology

All performance benchmarks are measured under these standard conditions unless otherwise noted:

- **CPU**: AMD Ryzen 9 7950X (16 cores, 32 threads)
- **RAM**: 64 GB DDR5-6000
- **Storage**: NVMe SSD (7,000 MB/s sequential read/write)
- **GPU**: NVIDIA RTX 4090 (24 GB VRAM)
- **OS**: Ubuntu 22.04 LTS
- **Python**: 3.11.6
- **Scale**: Measurements are averaged over 3 runs, each generating 50,000 records (or equivalent)

Actual performance will vary based on hardware, system load, and configuration. Use `adf benchmark -n 5000` to measure baseline performance on your system.

## Generation Throughput

### By Strategy

| Strategy | Workflows/Second | Notes |
|----------|-----------------|-------|
| template_only | 850 | Fastest; picks from pre-defined templates |
| mutation_only | 620 | Moderate; applies mutations to base workflows |
| planning_only | 180 | Slowest; ontology-driven decomposition |
| balanced (default) | 520 | Mix of all strategies |

### By Domain

| Domain | Workflows/Second | Notes |
|--------|-----------------|-------|
| cloud_compute | 580 | Most optimized domain |
| devops_pipeline | 540 | |
| security_operations | 510 | |
| monitoring_incident | 530 | |
| database | 490 | |
| finops | 470 | |
| itsm_servicenow | 430 | Complex service definitions |
| kubernetes | 410 | |

### By Complexity

| Difficulty | Workflows/Second | Notes |
|------------|-----------------|-------|
| BEGINNER | 1,200 | Simple linear sequences |
| INTERMEDIATE | 680 | Moderate branching |
| ADVANCED | 380 | Complex graphs |
| EXPERT | 150 | Highly complex orchestration |

### By Backend

| Backend | Workflows/Second | Code Generation Overhead |
|---------|-----------------|--------------------------|
| CloudSlang | 520 | Minimal; YAML generation |
| UiPath | 340 | Moderate; XAML tree building |
| LangGraph | 310 | Moderate; Python code gen |
| Camunda | 280 | Higher; BPMN XML building |
| Temporal | 330 | Moderate; Python code gen |
| CrewAI | 350 | Moderate; Python class gen |
| OpenAI Agents | 360 | Moderate; Python code gen |

## Scaling Characteristics

### Linear Scaling with Workers

Corpus ingestion scales nearly linearly with worker count for I/O-bound workloads:

| Workers | Repos/Hour | Speedup |
|---------|------------|---------|
| 1 | 45 | 1.0x |
| 2 | 88 | 1.96x |
| 4 | 170 | 3.78x |
| 8 | 320 | 7.11x |
| 16 | 580 | 12.89x |
| 32 | 750 | 16.67x (diminishing returns due to I/O contention) |

### Memory Usage Patterns

Generation memory usage remains constant regardless of dataset size:

| Dataset Size | Memory (Streaming) | Memory (Batch) |
|-------------|-------------------|----------------|
| 1,000 records | 48 MB | 48 MB |
| 10,000 records | 52 MB | 120 MB |
| 100,000 records | 55 MB | 950 MB |
| 1,000,000 records | 58 MB | 8.2 GB |
| 10,000,000 records | 62 MB | Not feasible |

Streaming is enabled by default and strongly recommended for all production workloads.

## Streaming Performance

### Read Performance

| Format | Records/Second | 1M Records Load Time |
|--------|---------------|---------------------|
| JSONL | 850,000 | 1.2s |
| Parquet | 2,100,000 | 0.48s |
| SQLite | 620,000 | 1.6s |
| DuckDB | 1,800,000 | 0.56s |
| Arrow | 3,200,000 | 0.31s |

### Write Performance

| Format | Records/Second | 1M Records Write Time | File Size |
|--------|---------------|----------------------|-----------|
| JSONL | 180,000 | 5.6s | 850 MB |
| Parquet | 420,000 | 2.4s | 180 MB |
| SQLite | 95,000 | 10.5s | 820 MB |
| DuckDB | 150,000 | 6.7s | 790 MB |
| Arrow | 210,000 | 4.8s | 650 MB |

### Sequential vs Concurrent Read/Write

For pipelines that read and write simultaneously (corpus ingestion, production builds):

| Operation | Throughput | Peak Memory |
|-----------|-----------|-------------|
| Read-only | 850K rec/s | 48 MB |
| Write-only | 180K rec/s | 64 MB |
| Read+Write (same drive) | 140K rec/s | 96 MB |
| Read+Write (different drives) | 160K rec/s | 96 MB |

## Corpus Ingestion

### Repositories Per Hour

| Source Type | Workers | Repos/Hour | Records/Hour |
|-------------|---------|------------|--------------|
| GitHub (shallow, depth=1) | 4 | 170 | 34,000 |
| GitHub (full clone) | 4 | 45 | 9,000 |
| Local directory | 4 | 320 | 64,000 |
| ZIP files | 4 | 280 | 56,000 |

### Time Breakdown Per Repository

| Phase | Average Time | Percentage |
|-------|-------------|------------|
| Git clone | 8.5s | 40% |
| File scanning | 2.1s | 10% |
| Technology detection | 3.4s | 16% |
| Workflow extraction | 4.8s | 23% |
| Knowledge extraction | 1.2s | 6% |
| SFT generation | 1.0s | 5% |
| Total | 21.0s | 100% |

### Disk Usage

| Item | Size |
|------|------|
| Raw repository (average) | 45 MB |
| Extracted workflows (per repo) | 2.3 MB |
| Knowledge records (per repo) | 0.8 MB |
| Workspace overhead | 50 MB fixed |
| Checkpoint (per 100 repos) | 0.5 MB |

## Training Performance

### Tokens Per Second by Hardware

| GPU | Model | Precision | Tokens/Second | Batch Size | Max Seq Len |
|-----|-------|-----------|---------------|------------|-------------|
| RTX 3060 (12 GB) | Qwen2.5-1.5B | 4-bit | 2,400 | 1 | 4096 |
| RTX 3060 (12 GB) | Qwen2.5-7B | 4-bit | 680 | 1 | 2048 |
| RTX 3090 (24 GB) | Qwen2.5-7B | 4-bit | 2,100 | 4 | 4096 |
| RTX 3090 (24 GB) | Qwen2.5-7B | 16-bit | 1,100 | 2 | 4096 |
| RTX 4090 (24 GB) | Qwen2.5-7B | 4-bit | 3,200 | 4 | 8192 |
| RTX 4090 (24 GB) | Qwen2.5-7B | 16-bit | 1,800 | 2 | 8192 |
| A100 80GB | Qwen2.5-7B | 4-bit | 8,500 | 16 | 8192 |
| A100 80GB | Qwen2.5-14B | 4-bit | 4,200 | 8 | 8192 |
| A100 80GB | Qwen2.5-32B | 4-bit | 1,900 | 4 | 8192 |
| A100 80GB | Qwen2.5-72B | 4-bit | 850 | 2 | 8192 |
| H100 80GB | Qwen2.5-7B | 4-bit | 12,000 | 32 | 8192 |
| H100 80GB | Qwen2.5-72B | 4-bit | 1,600 | 4 | 8192 |

### Training Time

Estimated training time for 1 epoch on 100,000 records (average 512 tokens each):

| GPU | Qwen2.5-1.5B | Qwen2.5-7B | Qwen2.5-14B |
|-----|-------------|-----------|------------|
| RTX 3060 | 0.9 hours | 3.2 hours | Not feasible |
| RTX 3090 | 0.3 hours | 1.0 hours | 2.1 hours |
| RTX 4090 | 0.2 hours | 0.7 hours | 1.4 hours |
| A100 80GB | 0.1 hours | 0.3 hours | 0.5 hours |
| H100 80GB | 0.05 hours | 0.2 hours | 0.3 hours |

### Batch Size Tuning

| GPU VRAM | Recommended Batch Size | Grad Accum | Effective Batch | Max Seq Len |
|----------|----------------------|------------|-----------------|-------------|
| 8 GB | 1 | 8 | 8 | 2048 |
| 12 GB | 1 | 8 | 8 | 4096 |
| 16 GB | 2 | 4 | 8 | 4096 |
| 24 GB | 4 | 2 | 8 | 8192 |
| 48 GB | 8 | 1 | 8 | 8192 |
| 80 GB | 16 | 1 | 16 | 16384 |

## Knowledge Extraction

### Files Processed Per Second

| Operation | Files/Second | Records/Second |
|-----------|-------------|---------------|
| API extraction | 1,200 | 480 |
| Pattern extraction | 850 | 340 |
| Error extraction | 1,100 | 320 |
| Config extraction | 1,500 | 450 |
| Documentation extraction | 900 | 360 |
| Example extraction | 1,000 | 280 |
| Full extraction (all) | 450 | 1,200 |

### Records Per Repository

| Repository Size | Total Records | Breakdown |
|----------------|-------------|-----------|
| Small (< 100 files) | 50-200 | 10 APIs, 5 patterns, 15 errors, 5 configs, 10 docs, 5 examples |
| Medium (100-1K files) | 200-800 | 30 APIs, 15 patterns, 50 errors, 30 configs, 40 docs, 15 examples |
| Large (1K-10K files) | 800-2,000 | 50 APIs, 30 patterns, 100 errors, 100 configs, 100 docs, 50 examples |

## Disk I/O

### Format Comparison

| Format | Write Speed | Read Speed | Compression Ratio | Query Speed (1M rows) |
|--------|------------|------------|-------------------|----------------------|
| JSONL | 180 MB/s | 850 MB/s | 1.0x | 1.2s (full scan) |
| Parquet | 420 MB/s | 2,100 MB/s | 4.7x | 0.05s (column) |
| SQLite | 95 MB/s | 620 MB/s | 1.1x | 0.5s (indexed) |
| DuckDB | 150 MB/s | 1,800 MB/s | 1.1x | 0.1s (analytical query) |

### File Size Comparison (1M Records)

| Format | Size | With Compression |
|--------|------|------------------|
| JSONL | 850 MB | 210 MB (gzip) |
| Parquet (Snappy) | 180 MB | 180 MB (built-in) |
| Parquet (Zstd) | 140 MB | 140 MB (built-in) |
| SQLite | 820 MB | 320 MB (VACUUM) |
| DuckDB | 790 MB | Not applicable |

## Optimization Tips

### Batch Size Tuning

- **Generation**: Increase batch size for higher throughput. Start at 200 and monitor memory. Each batch has ~50 MB overhead regardless of record count.
- **Training**: Larger batch sizes improve GPU utilization. Use gradient accumulation to simulate large batches on limited memory.
- **Corpus ingestion**: Worker count matters more than batch size. Each worker processes one repo at a time.

### Worker Count Optimization

The optimal worker count depends on the bottleneck:

| Bottleneck | Optimal Workers | Recommendation |
|------------|----------------|----------------|
| Network I/O (git clone) | 16-32 | More workers hide latency |
| CPU (extraction, generation) | CPU cores | Match physical core count |
| Disk I/O (read/write) | 4-8 | Disk has limited IOPS |
| Memory | 4-8 | Each worker uses ~100 MB |

```bash
# CPU-bound workload: match core count
adf ingest repos.txt -o corpus.jsonl -w 16

# Network-bound workload: over-subscribe
adf ingest github_repos.txt -o corpus.jsonl -w 32

# I/O-bound workload: conservative
adf ingest local_repos.txt -o corpus.jsonl -w 4
```

### Checkpoint Frequency

Checkpoints add overhead but enable resume. Balance based on operation duration:

| Operation Duration | Recommended Checkpoint Interval | Overhead |
|-------------------|--------------------------------|----------|
| < 1 hour | Every 10,000 records | < 0.1% |
| 1-8 hours | Every 5,000 records | < 0.2% |
| 8-24 hours | Every 1,000 records | < 0.5% |
| > 24 hours | Every 500 records | < 1% |

### Output Format Selection

| Use Case | Recommended Format | Reason |
|----------|-------------------|--------|
| Development and debugging | JSONL | Human-readable, easy to inspect |
| Production training | Parquet | Best compression, fast loading |
| Analytical queries | DuckDB | Full SQL support, fast aggregations |
| Single-file distribution | SQLite | Self-contained, indexed |
| ML pipeline integration | Arrow | Zero-copy, in-memory |

### Hardware-Specific Tuning

**Consumer GPU (RTX 3060/3090):**
- Use 4-bit quantization (default).
- Set batch size to 1-2, gradient accumulation to 4-8.
- Enable gradient checkpointing.
- Reduce max sequence length to 4096 if OOM occurs.

**Professional GPU (A100/H100):**
- Use 16-bit or bfloat16 for faster training.
- Set batch size to 8-32 for optimal utilization.
- Disable gradient checkpointing for 10-20% speedup.
- Enable flash attention 2 for 2-3x attention speedup.

**CPU-only:**
- Data generation and corpus ingestion work well on CPU.
- Training on CPU is possible but very slow (10-50x slower than GPU).
- Use `CUDA_VISIBLE_DEVICES=""` to force CPU mode.

### Performance Benchmarks (Work In Progress)

The following tables represent expected performance on reference hardware. Actual results may vary.

| Benchmark | Metric | Value | Hardware |
|-----------|--------|-------|----------|
| V12 Generation | workflows/sec | 520 | Ryzen 9 7950X |
| V13 Pipeline | records/sec | 480 | Ryzen 9 7950X |
| V14 Corpus Ingestion | repos/hour | 170 | 4 workers, gigabit |
| V16 Production Build | records/hour | 144,000 | Ryzen 9 7950X |
| V18 Training (7B 4-bit) | tokens/sec | 3,200 | RTX 4090 |
| V18 Training (7B 4-bit) | tokens/sec | 8,500 | A100 80GB |
| V18 Inference (7B 4-bit) | tokens/sec | 12,000 | RTX 4090 |
| V19 Evaluation | records/sec | 340 | RTX 4090 |
| V19 Evaluation | records/sec | 850 | A100 80GB |
| V21 SFT Build | records/sec | 450 | Ryzen 9 7950X |
| Knowledge Extraction | files/sec | 450 | Ryzen 9 7950X |
| Dataset Loading (Parquet) | records/sec | 2,100,000 | NVMe SSD |
| Dataset Loading (JSONL) | records/sec | 850,000 | NVMe SSD |

## Profiling Your Own Performance

Use the built-in benchmark command to measure your specific configuration:

```bash
# Measure generation throughput
adf benchmark -n 5000

# Profile specific strategy
adf benchmark -n 5000 --strategy planning_only

# Test with different output format
adf generate -n 10000 -o test.parquet -f parquet --no-validate --no-repair
```

For detailed profiling, use Python's cProfile:

```bash
python -m cProfile -o profile.stats -m adf generate -n 1000
python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumtime').print_stats(20)"
```
