import argparse
import sys
import os
import time
import json
from typing import Any, Dict, List, Optional

from ..synthesis.engine import SynthesisEngine, SynthesisConfig
from ..validators.base import WorkflowValidator
from ..exporters.base import get_exporter, get_sft_exporter
from ..metrics.collector import MetricsCollector
from ..visualization.renderer import WorkflowRenderer
from ..replay.engine import ReplayEngine
from ..pipeline.engine import PipelineEngine, PipelineConfig
from ..instructions.generators import InstructionEngine
from ..instructions.base import TaskFamily
from ..curriculum.assigner import CurriculumAssigner, CurriculumConfig
from ..quality.scorer import QualityScorer, QualityConfig
from ..balancer.engine import BalancerEngine, BalancerConfig
from ..benchmarks.datasets import BenchmarkGenerator, BenchmarkConfig
from ..corpus.config import CorpusConfig
from ..corpus.pipeline import CorpusPipeline
from ..checkpoints.engine import CheckpointManager
from ..storage.manager import DiskManager
from ..repositories.fetcher import RepositoryFetcher, RepoSource
from ..cleanup.cleanup import RepositoryCleanup
from ..knowledge import KnowledgeExtractionEngine
from ..knowledge.ontology_builder import OntologyBuilder
from .config import FactoryConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adf", description="Automation Dataset Factory V13 - Production Dataset Pipeline")
    sp = p.add_subparsers(dest="command")

    # Existing commands
    gen = sp.add_parser("generate", help="Generate synthetic workflow dataset (V12)")
    gen.add_argument("-n", "--num", type=int, default=10000)
    gen.add_argument("-s", "--seed", type=int, default=42)
    gen.add_argument("-o", "--output", type=str, default="dataset.jsonl")
    gen.add_argument("-f", "--format", type=str, default="jsonl", choices=["jsonl", "parquet", "csv", "sqlite"])
    gen.add_argument("--strategy", type=str, default="balanced", choices=["balanced", "template_only", "mutation_only", "planning_only"])
    gen.add_argument("--domains", type=str, nargs="+")
    gen.add_argument("--no-validate", action="store_true")
    gen.add_argument("--no-repair", action="store_true")
    gen.add_argument("--no-dedup", action="store_true")
    gen.add_argument("--batch", type=int, default=100)
    gen.add_argument("--config", type=str)

    val = sp.add_parser("validate", help="Validate a workflow file")
    val.add_argument("input", type=str)

    exp = sp.add_parser("export", help="Export dataset to different format")
    exp.add_argument("input", type=str)
    exp.add_argument("-o", "--output", type=str, required=True)
    exp.add_argument("-f", "--format", type=str, default="parquet", choices=["jsonl", "parquet", "csv", "sqlite"])

    stats = sp.add_parser("stats", help="Show dataset statistics")
    stats.add_argument("input", type=str)
    stats.add_argument("--knowledge", action="store_true", help="Show knowledge-specific stats")

    preview = sp.add_parser("preview", help="Preview a single workflow")
    preview.add_argument("input", type=str)
    preview.add_argument("--format", type=str, default="text", choices=["text", "mermaid", "graphviz"])

    viz = sp.add_parser("visualize", help="Generate visualization")
    viz.add_argument("input", type=str)
    viz.add_argument("-o", "--output", type=str)

    bench = sp.add_parser("benchmark", help="Benchmark generation speed (V12)")
    bench.add_argument("-n", "--num", type=int, default=1000)
    bench.add_argument("-s", "--seed", type=int, default=42)

    replay = sp.add_parser("replay", help="Replay engine operations")
    replay.add_argument("action", type=str, choices=["record", "export", "load"])

    sample = sp.add_parser("sample", help="Sample a small dataset")
    sample.add_argument("-n", "--num", type=int, default=10)
    sample.add_argument("-o", "--output", type=str, default="sample.jsonl")
    sample.add_argument("--strategy", type=str, default="balanced")

    # ========== V13 Production Dataset Pipeline Commands ==========

    bsft = sp.add_parser("build-sft", help="Build SFT dataset from workflow generation pipeline")
    bsft.add_argument("-n", "--num-workflows", type=int, default=100, help="Number of workflows to generate")
    bsft.add_argument("-o", "--output", type=str, default="automation_sft.jsonl", help="Output SFT JSONL path")
    bsft.add_argument("-s", "--seed", type=int, default=42)
    bsft.add_argument("--strategy", type=str, default="balanced", choices=["balanced", "template_only", "mutation_only", "planning_only"])
    bsft.add_argument("--domains", type=str, nargs="+", help="Domains to use")
    bsft.add_argument("--no-validate", action="store_true")
    bsft.add_argument("--no-repair", action="store_true")
    bsft.add_argument("--no-dedup", action="store_true")
    bsft.add_argument("--no-curriculum", action="store_true")
    bsft.add_argument("--no-balance", action="store_true")
    bsft.add_argument("--quality-threshold", type=float, default=0.3)
    bsft.add_argument("--task-families", type=str, nargs="+", help="Task families to include")
    bsft.add_argument("--log-interval", type=int, default=10)
    bsft.add_argument("--batch-size", type=int, default=50)

    bbench = sp.add_parser("build-benchmark", help="Build held-out benchmark datasets")
    bbench.add_argument("-n", "--num-workflows", type=int, default=100)
    bbench.add_argument("-o", "--output-dir", type=str, default="benchmarks")
    bbench.add_argument("-s", "--seed", type=int, default=42)
    bbench.add_argument("--domains", type=str, nargs="+")
    bbench.add_argument("--benchmarks", type=str, nargs="+", default=["planning", "repair", "translation", "optimization", "execution", "failure", "tool_selection", "graph_reasoning"], choices=["planning", "repair", "translation", "optimization", "execution", "failure", "tool_selection", "graph_reasoning", "all"])

    pkg = sp.add_parser("package", help="Package SFT dataset into multiple formats")
    pkg.add_argument("input", type=str, help="Input SFT JSONL file")
    pkg.add_argument("-o", "--output-dir", type=str, default="packaged", help="Output directory")
    pkg.add_argument("--formats", type=str, nargs="+", default=["jsonl", "parquet", "sqlite", "duckdb", "arrow"], choices=["jsonl", "parquet", "sqlite", "duckdb", "arrow", "hf", "huggingface"])
    pkg.add_argument("--split-by", type=str, choices=["backend", "task_family", "difficulty", "domain"], help="Split dataset into per-class files")

    cur = sp.add_parser("curriculum", help="Assign curriculum levels to SFT records")
    cur.add_argument("input", type=str, help="Input SFT JSONL file")
    cur.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    cur.add_argument("--level", type=str, choices=["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"], help="Filter to single level")

    qual = sp.add_parser("quality", help="Score and filter SFT records by quality")
    qual.add_argument("input", type=str, help="Input SFT JSONL file")
    qual.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    qual.add_argument("--threshold", type=float, default=0.3, help="Quality threshold (0-1)")
    qual.add_argument("--min-instruction-len", type=int, default=10)
    qual.add_argument("--max-instruction-len", type=int, default=2048)

    dedup = sp.add_parser("deduplicate", help="Deduplicate SFT records")
    dedup.add_argument("input", type=str, help="Input SFT JSONL file")
    dedup.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")

    bal = sp.add_parser("balance", help="Balance SFT dataset across dimensions")
    bal.add_argument("input", type=str, help="Input SFT JSONL file")
    bal.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    bal.add_argument("--dimensions", type=str, nargs="+", default=["domain", "difficulty", "task_family"])
    bal.add_argument("--target-per-class", type=int, default=0)

    # ========== V14 Streaming Corpus Builder Commands ==========

    ing = sp.add_parser("ingest", help="Ingest repositories into SFT corpus (streaming)")
    ing.add_argument("sources", type=str, nargs="+", help="Repository URLs, local paths, ZIP files, or list files (.txt)")
    ing.add_argument("-o", "--output", type=str, default="datasets/corpus_sft.jsonl", help="Output SFT JSONL path")
    ing.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")
    ing.add_argument("--workspace", type=str, default="workspace/corpus", help="Workspace directory")
    ing.add_argument("--max-size-gb", type=int, default=20, help="Maximum workspace size (GB)")
    ing.add_argument("--max-repo-gb", type=float, default=2.0, help="Maximum repository size (GB)")
    ing.add_argument("--shallow", type=int, default=1, help="Git shallow clone depth")
    ing.add_argument("--format", type=str, default="jsonl", choices=["jsonl", "parquet", "sqlite", "duckdb", "arrow"])
    ing.add_argument("--quality-threshold", type=float, default=0.3)
    ing.add_argument("--max-records", type=int, default=200, help="Max records per repo")
    ing.add_argument("--config", type=str, help="Corpus config YAML path")
    ing.add_argument("--enabled-technologies", type=str, nargs="+", help="Technologies to enable")
    ing.add_argument("--no-cleanup", action="store_true", help="Skip repository cleanup after processing")
    ing.add_argument("--checkpoint", type=str, default="checkpoints/corpus", help="Checkpoint path")
    ing.add_argument("--resume", action="store_true", help="Resume from last checkpoint")

    corp = sp.add_parser("corpus", help="Process repository list file into SFT corpus")
    corp.add_argument("list", type=str, help="File containing repository URLs (one per line)")
    corp.add_argument("-o", "--output", type=str, default="datasets/corpus_sft.jsonl", help="Output SFT JSONL path")
    corp.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")
    corp.add_argument("--config", type=str, help="Corpus config YAML path")
    corp.add_argument("--resume", action="store_true", help="Resume from last checkpoint")

    crawl = sp.add_parser("crawl", help="Crawl a single repository and generate SFT records")
    crawl.add_argument("url", type=str, help="Repository URL or local path")
    crawl.add_argument("--source", type=str, default="git", choices=["git", "local", "zip"], help="Repository source type")
    crawl.add_argument("-o", "--output", type=str, default="", help="Output SFT JSONL path (prints to stdout if not set)")
    crawl.add_argument("--max-records", type=int, default=50, help="Maximum records to generate")
    crawl.add_argument("--quality-threshold", type=float, default=0.3)

    res = sp.add_parser("resume", help="Resume interrupted corpus ingestion")
    res.add_argument("sources", type=str, nargs="+", help="Repository URLs or list files")
    res.add_argument("-o", "--output", type=str, default="datasets/corpus_sft.jsonl", help="Output SFT JSONL path")
    res.add_argument("--checkpoint", type=str, default="checkpoints/corpus", help="Checkpoint path")
    res.add_argument("--config", type=str, help="Corpus config YAML path")
    res.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")

    chk = sp.add_parser("checkpoint", help="View or manage corpus checkpoints")
    chk.add_argument("action", type=str, nargs="?", default="show", choices=["show", "clear", "prune"])
    chk.add_argument("--checkpoint", type=str, default="checkpoints/corpus", help="Checkpoint path")
    chk.add_argument("--keep", type=int, default=5, help="Number of checkpoints to keep when pruning")

    cln = sp.add_parser("clean", help="Clean up workspace and temporary files")
    cln.add_argument("--workspace", type=str, default="workspace/corpus", help="Workspace directory to clean")
    cln.add_argument("--all", action="store_true", help="Clean entire workspace (not just current repos)")

    sto = sp.add_parser("storage", help="Show storage statistics for the corpus workspace")
    sto.add_argument("--workspace", type=str, default="workspace/corpus", help="Workspace directory")
    sto.add_argument("--verbose", action="store_true", help="Show detailed storage info")

    ana = sp.add_parser("analyze", help="Analyze a repository and show detected technologies and workflows")
    ana.add_argument("path", type=str, help="Path to repository")
    ana.add_argument("--technologies", type=str, nargs="+", help="Technologies to check for")
    ana.add_argument("--verbose", action="store_true", help="Show detailed analysis")

    # ========== V15 Enterprise Knowledge Extraction Commands ==========

    kex = sp.add_parser("extract-knowledge", help="Extract all knowledge types from a repository (V15)")
    kex.add_argument("path", type=str, help="Path to repository")
    kex.add_argument("-o", "--output", type=str, default="knowledge_sft.jsonl", help="Output SFT JSONL path")
    kex.add_argument("--max-apis", type=int, default=50, help="Maximum API definitions to extract")
    kex.add_argument("--max-errors", type=int, default=100, help="Maximum error records to extract")
    kex.add_argument("--max-examples", type=int, default=50, help="Maximum examples to extract")
    kex.add_argument("--no-api", action="store_true", help="Skip API extraction")
    kex.add_argument("--no-patterns", action="store_true", help="Skip pattern extraction")
    kex.add_argument("--no-errors", action="store_true", help="Skip error extraction")
    kex.add_argument("--no-configs", action="store_true", help="Skip configuration extraction")
    kex.add_argument("--no-docs", action="store_true", help="Skip documentation extraction")
    kex.add_argument("--no-examples", action="store_true", help="Skip example extraction")

    kapi = sp.add_parser("extract-api", help="Extract API calls and SDK usage from repository")
    kapi.add_argument("path", type=str, help="Path to repository")
    kapi.add_argument("-o", "--output", type=str, default="api_sft.jsonl", help="Output SFT JSONL path")

    kpat = sp.add_parser("extract-patterns", help="Extract automation patterns from repository")
    kpat.add_argument("path", type=str, help="Path to repository")
    kpat.add_argument("-o", "--output", type=str, default="patterns_sft.jsonl", help="Output SFT JSONL path")

    kerr = sp.add_parser("extract-errors", help="Extract errors, exceptions, and repair actions")
    kerr.add_argument("path", type=str, help="Path to repository")
    kerr.add_argument("-o", "--output", type=str, default="errors_sft.jsonl", help="Output SFT JSONL path")

    bont = sp.add_parser("build-ontology", help="Build enterprise ontology from repository")
    bont.add_argument("path", type=str, help="Path to repository")
    bont.add_argument("-o", "--output", type=str, default="ontology.yaml", help="Output ontology file path")
    bont.add_argument("--format", type=str, default="yaml", choices=["yaml", "json"], help="Output format")

    # ========== V16 Production Dataset Builder Commands ==========

    bp = sp.add_parser("build-production", help="Build production dataset from manifest (V16)")
    bp.add_argument("manifest", type=str, help="Manifest YAML/JSON/TXT file listing repository sources")
    bp.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory for dataset")
    bp.add_argument("-w", "--workspace", type=str, default="workspace/production", help="Workspace directory")
    bp.add_argument("--checkpoint", type=str, default="checkpoints/production", help="Checkpoint path")
    bp.add_argument("--shard-size", type=int, default=10000, help="Records per shard")
    bp.add_argument("--quality-threshold", type=float, default=0.3, help="Quality threshold (0-1)")
    bp.add_argument("--max-records", type=int, default=200, help="Max records per repo")
    bp.add_argument("--max-repos", type=int, default=0, help="Max repos to process (0=all)")
    bp.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio")
    bp.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    bp.add_argument("--seed", type=int, default=42, help="Random seed")
    bp.add_argument("--format", type=str, nargs="+", default=["jsonl", "parquet"], choices=["jsonl", "parquet"], help="Output formats")
    bp.add_argument("--enabled-technologies", type=str, nargs="+", help="Technologies to enable")

    rp = sp.add_parser("resume-production", help="Resume interrupted production build (V16)")
    rp.add_argument("manifest", type=str, help="Manifest YAML/JSON/TXT file")
    rp.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    rp.add_argument("--checkpoint", type=str, default="checkpoints/production", help="Checkpoint path")
    rp.add_argument("--workspace", type=str, default="workspace/production", help="Workspace directory")
    rp.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    vp = sp.add_parser("verify-production", help="Verify all output shards (V16)")
    vp.add_argument("dataset_dir", type=str, nargs="?", default="dataset", help="Dataset directory")

    rpt = sp.add_parser("report-production", help="Generate production dataset report (V16)")
    rpt.add_argument("dataset_dir", type=str, nargs="?", default="dataset", help="Dataset directory")
    rpt.add_argument("--intermediate", type=str, default="dataset/intermediate.jsonl", help="Intermediate file path")
    rpt.add_argument("--checkpoint", type=str, default="checkpoints/production", help="Checkpoint path")

    tk = sp.add_parser("tokenize", help="Tokenize and count tokens for dataset (V16)")
    tk.add_argument("input", type=str, help="Input JSONL or dataset directory")
    tk.add_argument("-o", "--output", type=str, default="", help="Output path for token stats JSON")

    sp_parser = sp.add_parser("split", help="Create train/validation/test splits (V16)")
    sp_parser.add_argument("input", type=str, help="Input JSONL file")
    sp_parser.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    sp_parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    sp_parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    sp_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    sp_parser.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    pkg = sp.add_parser("production-package", help="Package dataset into sharded formats (V16)")
    pkg.add_argument("input", type=str, help="Input JSONL file")
    pkg.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    pkg.add_argument("--formats", type=str, nargs="+", default=["jsonl", "parquet"], choices=["jsonl", "parquet"], help="Output formats")
    pkg.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    # ========== V18 Production Training Orchestrator Commands ==========

    tr = sp.add_parser("train", help="Run full training pipeline (V18)")
    tr.add_argument("--dataset-dir", type=str, default="dataset", help="Dataset directory from V17")
    tr.add_argument("-o", "--output-dir", type=str, default="output", help="Output directory")
    tr.add_argument("--checkpoint-dir", type=str, default="checkpoints/trainer", help="Checkpoint directory")
    tr.add_argument("--model", type=str, default="unsloth/Qwen2.5-7B-bnb-4bit", help="Model name or path")
    tr.add_argument("--model-type", type=str, default="Qwen2.5", choices=["Qwen3", "Qwen2.5", "Llama3", "Mistral", "Phi", "Gemma"], help="Model architecture")
    tr.add_argument("--max-seq-length", type=int, default=8192, help="Maximum sequence length")
    tr.add_argument("--batch-size", type=int, default=2, help="Per-device batch size")
    tr.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    tr.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    tr.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    tr.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    tr.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    tr.add_argument("--no-lora", action="store_true", help="Disable LoRA")
    tr.add_argument("--no-curriculum", action="store_true", help="Disable curriculum learning")
    tr.add_argument("--no-eval", action="store_true", help="Skip evaluation")
    tr.add_argument("--no-benchmark", action="store_true", help="Skip benchmark")
    tr.add_argument("--no-gguf", action="store_true", help="Skip GGUF export")
    tr.add_argument("--hardware", type=str, default="", choices=["", "colab", "rtx_3060", "rtx_3090", "rtx_4090", "a100_80gb", "h100_80gb"], help="Hardware profile")
    tr.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    tr.add_argument("--seed", type=int, default=42, help="Random seed")

    rt = sp.add_parser("resume-training", help="Resume interrupted training (V18)")
    rt.add_argument("--checkpoint-dir", type=str, default="checkpoints/trainer", help="Checkpoint directory")
    rt.add_argument("-o", "--output-dir", type=str, default="output", help="Output directory")
    rt.add_argument("--dataset-dir", type=str, default="dataset", help="Dataset directory")
    rt.add_argument("--model", type=str, default="unsloth/Qwen2.5-7B-bnb-4bit", help="Model name or path")

    ev = sp.add_parser("evaluate-model", help="Evaluate a trained model (V18)")
    ev.add_argument("model_path", type=str, help="Path to model checkpoint")
    ev.add_argument("--dataset", type=str, default="", help="Evaluation dataset path")
    ev.add_argument("-o", "--output", type=str, default="evaluation", help="Output directory")

    bm = sp.add_parser("benchmark-model", help="Run benchmarks on trained model (V18)")
    bm.add_argument("model_path", type=str, help="Path to model checkpoint")
    bm.add_argument("-o", "--output", type=str, default="benchmark", help="Output directory")
    bm.add_argument("--samples", type=int, default=10, help="Samples per task")

    ml = sp.add_parser("merge-lora", help="Merge LoRA adapters into base model (V18)")
    ml.add_argument("model_path", type=str, help="Path to model with LoRA adapters")
    ml.add_argument("-o", "--output", type=str, default="merged", help="Output directory")
    ml.add_argument("--half", action="store_true", help="Use half precision")

    eg = sp.add_parser("export-gguf", help="Export model to GGUF format (V18)")
    eg.add_argument("model_path", type=str, help="Path to model")
    eg.add_argument("-o", "--output", type=str, default="gguf", help="Output directory")
    eg.add_argument("--quant", type=str, default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q6_k", "q8_0"], help="Quantization method")

    exm = sp.add_parser("export-model", help="Export trained model with all artifacts (V18)")
    exm.add_argument("model_path", type=str, help="Path to model")
    exm.add_argument("-o", "--output", type=str, default="export", help="Output directory")
    exm.add_argument("--tokenizer", type=str, default="", help="Tokenizer path")
    exm.add_argument("--configs", type=str, default="", help="Training configs directory")

    inf = sp.add_parser("inference", help="Run inference with trained model (V18)")
    inf.add_argument("model_path", type=str, help="Path to model checkpoint")
    inf.add_argument("prompt", type=str, nargs="?", default="", help="Input prompt")
    inf.add_argument("--max-tokens", type=int, default=512, help="Maximum new tokens")
    inf.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    inf.add_argument("--chat", action="store_true", help="Chat mode")
    inf.add_argument("--instruction", action="store_true", help="Instruction mode")
    inf.add_argument("--benchmark-latency", action="store_true", help="Benchmark latency")
    inf.add_argument("--interactive", action="store_true", help="Interactive mode")

    mc = sp.add_parser("model-card", help="Generate model card (V18)")
    mc.add_argument("-o", "--output", type=str, default="model_card", help="Output directory")
    mc.add_argument("--name", type=str, default="automation-slm", help="Model name")
    mc.add_argument("--base-model", type=str, default="unsloth/Qwen2.5-7B-bnb-4bit", help="Base model")
    mc.add_argument("--description", type=str, default="", help="Model description")

    return p


# ========== V12 Command Implementations ==========

def cmd_generate(args):
    config = SynthesisConfig(
        num_workflows=args.num, seed=args.seed, strategy=args.strategy,
        validate=not args.no_validate, repair=not args.no_repair,
        deduplicate=not args.no_dedup, batch_size=args.batch,
        output_path=args.output, output_format=args.format,
        domains=args.domains or ["cloud_compute", "cloud_networking", "cloud_storage", "devops_pipeline", "security_operations", "monitoring_incident", "database", "finops"],
    )
    engine = SynthesisEngine(config)
    print(f"Generating {args.num} workflows (strategy={args.strategy}, seed={args.seed})...")
    start = time.time()
    exporter = get_exporter(args.format)
    exported = exporter.export(engine.generate(), args.output)
    elapsed = time.time() - start
    stats = engine.get_stats()
    rate = stats["total_generated"] / elapsed if elapsed > 0 else 0
    print(f"Generated {stats['total_generated']} workflows in {elapsed:.2f}s ({rate:.0f} wf/s)")
    print(f"  Valid: {stats['validation_stats']['passed']}, Repaired: {stats['validation_stats']['repaired']}, Failed: {stats['validation_stats']['failed']}")
    print(f"  Deduped: {stats['total_deduped']}")
    print(f"  Output: {exported}")


def cmd_validate(args):
    from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType
    validator = WorkflowValidator()
    valid_count = 0; total = 0; errors = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            data = json.loads(line)
            wf = Workflow()
            wf.id = data.get('id', wf.id)
            meta = data.get('metadata', {})
            wf.metadata.name = meta.get('name', '')
            wf.metadata.domain = meta.get('domain', '')
            wf.metadata.backend = meta.get('backend', '')
            for nid, ndata in data.get('nodes', {}).items():
                nt_name = ndata.get('node_type', 'TASK')
                nt = NodeType[nt_name] if nt_name in NodeType.__members__ else NodeType.TASK
                wf.nodes[nid] = Node(id=nid, name=ndata.get('name', ''), node_type=nt)
            for edata in data.get('edges', []):
                et_name = edata.get('edge_type', 'SEQUENCE')
                et = EdgeType[et_name] if et_name in EdgeType.__members__ else EdgeType.SEQUENCE
                wf.edges.append(Edge(id=edata.get('id', ''), source_id=edata.get('source_id', ''), target_id=edata.get('target_id', ''), edge_type=et))
            wf.start_node_id = data.get('start_node_id', list(wf.nodes.keys())[0] if wf.nodes else '')
            valid, results = validator.validate(wf)
            if valid:
                valid_count += 1
            else:
                errors.append((wf.id, [str(r) for r in results]))
    print(f"Validated {total} workflows: {valid_count} valid, {total - valid_count} invalid")
    if errors and len(errors) <= 5:
        for wid, errs in errors:
            print(f"  {wid}: {errs}")


def cmd_export(args):
    exporter = get_exporter(args.format)
    workflows = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                wf = type('W', (), {'to_dict': lambda self=type('W', (), data)(): self.__dict__, 'metadata': type('M', (), data.get('metadata', {}))()})()
                workflows.append(wf)
    exporter.export_batch(workflows, args.output)
    print(f"Exported {len(workflows)} workflows to {args.output}")


def cmd_stats(args):
    from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType
    mc = MetricsCollector(); metrics_list = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                wf = Workflow()
                wf.id = data.get('id', wf.id)
                meta = data.get('metadata', {})
                wf.metadata.name = meta.get('name', '')
                wf.metadata.domain = meta.get('domain', '')
                wf.metadata.template_id = meta.get('template_id', '')
                wf.metadata.complexity_score = meta.get('complexity_score', 0)
                wf.metadata.token_count = meta.get('token_count', 0)
                wf.metadata.mutation_history = meta.get('mutation_history', [])
                for nid, ndata in data.get('nodes', {}).items():
                    nt_name = ndata.get('node_type', 'TASK')
                    nt = NodeType[nt_name] if nt_name in NodeType.__members__ else NodeType.TASK
                    node = Node(id=nid, name=ndata.get('name', ''), node_type=nt)
                    wf.nodes[nid] = node
                for edata in data.get('edges', []):
                    et_name = edata.get('edge_type', 'SEQUENCE')
                    et = EdgeType[et_name] if et_name in EdgeType.__members__ else EdgeType.SEQUENCE
                    wf.edges.append(Edge(id=edata.get('id', ''), source_id=edata.get('source_id', ''), target_id=edata.get('target_id', ''), edge_type=et))
                wf.start_node_id = data.get('start_node_id', list(wf.nodes.keys())[0] if wf.nodes else '')
                metrics_list.append(mc.collect(wf))
    agg = mc.aggregate(metrics_list)
    print(f"Dataset Statistics:")
    print(f"  Total Workflows: {agg.get('total_workflows', 0)}")
    print(f"  Avg Nodes: {agg.get('avg_node_count', 0):.1f}")
    print(f"  Avg Edges: {agg.get('avg_edge_count', 0):.1f}")
    print(f"  Avg Complexity: {agg.get('avg_complexity', 0):.2f}")
    print(f"  Avg Depth: {agg.get('avg_depth', 0):.1f}")
    print(f"  Avg Cyclomatic Complexity: {agg.get('avg_cyclomatic', 0):.1f}")
    print(f"  Avg Tokens: {agg.get('avg_tokens', 0):.0f}")
    print(f"  Max Depth: {agg.get('max_depth', 0)}")
    print(f"  Max Complexity: {agg.get('max_complexity', 0):.2f}")
    print(f"  Domain Coverage: {agg.get('domain_coverage', 0)}")
    print(f"  Retry: {agg.get('pct_with_retry', 0):.1f}%")
    print(f"  Parallel: {agg.get('pct_with_parallel', 0):.1f}%")
    print(f"  Loop: {agg.get('pct_with_loop', 0):.1f}%")
    print(f"  Approval: {agg.get('pct_with_approval', 0):.1f}%")
    print(f"  Compensation: {agg.get('pct_with_compensation', 0):.1f}%")
    print(f"  Condition: {agg.get('pct_with_condition', 0):.1f}%")


def cmd_preview(args):
    from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.loads(f.readline() if args.input.endswith('.jsonl') else f.read())
    wf = Workflow()
    wf.id = data.get('id', wf.id)
    meta = data.get('metadata', {})
    wf.metadata.name = meta.get('name', '')
    wf.metadata.domain = meta.get('domain', '')
    wf.metadata.backend = meta.get('backend', '')
    wf.metadata.version = meta.get('version', '1.0.0')
    for nid, ndata in data.get('nodes', {}).items():
        nt_name = ndata.get('node_type', 'TASK')
        nt = NodeType[nt_name] if nt_name in NodeType.__members__ else NodeType.TASK
        node = Node(id=nid, name=ndata.get('name', ''), node_type=nt, description=ndata.get('description', ''))
        wf.nodes[nid] = node
    for edata in data.get('edges', []):
        et_name = edata.get('edge_type', 'SEQUENCE')
        et = EdgeType[et_name] if et_name in EdgeType.__members__ else EdgeType.SEQUENCE
        edge = Edge(id=edata.get('id', ''), source_id=edata.get('source_id', ''), target_id=edata.get('target_id', ''), edge_type=et)
        wf.edges.append(edge)
    wf.start_node_id = data.get('start_node_id', list(wf.nodes.keys())[0] if wf.nodes else '')
    renderer = WorkflowRenderer()
    print(renderer.render(wf, fmt=args.format))


def cmd_visualize(args):
    from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.loads(f.readline() if args.input.endswith('.jsonl') else f.read())
    wf = Workflow()
    wf.id = data.get('id', wf.id)
    meta = data.get('metadata', {})
    wf.metadata.name = meta.get('name', '')
    wf.metadata.domain = meta.get('domain', '')
    for nid, ndata in data.get('nodes', {}).items():
        nt_name = ndata.get('node_type', 'TASK')
        nt = NodeType[nt_name] if nt_name in NodeType.__members__ else NodeType.TASK
        wf.nodes[nid] = Node(id=nid, name=ndata.get('name', ''), node_type=nt, description=ndata.get('description', ''))
    for edata in data.get('edges', []):
        et_name = edata.get('edge_type', 'SEQUENCE')
        et = EdgeType[et_name] if et_name in EdgeType.__members__ else EdgeType.SEQUENCE
        wf.edges.append(Edge(id=edata.get('id', ''), source_id=edata.get('source_id', ''), target_id=edata.get('target_id', ''), edge_type=et))
    renderer = WorkflowRenderer()
    mermaid = renderer.render(wf, fmt="mermaid")
    if args.output:
        with open(args.output, 'w') as f:
            f.write(mermaid)
        print(f"Visualization written to {args.output}")
    else:
        print(mermaid)


def cmd_benchmark(args):
    config = SynthesisConfig(num_workflows=args.num, seed=args.seed, strategy="template_only", validate=False, repair=False, deduplicate=False, streaming=True)
    engine = SynthesisEngine(config)
    start = time.time()
    count = 0
    for _ in engine.generate():
        count += 1
    elapsed = time.time() - start
    rate = count / elapsed if elapsed > 0 else 0
    print(f"Benchmark: {count} workflows in {elapsed:.2f}s ({rate:.0f} wf/s)")


def cmd_replay(args):
    re = ReplayEngine()
    if args.action == "export":
        re.export("replay_records.json")
        print(f"Exported {re.count()} replay records")
    elif args.action == "load":
        re.load("replay_records.json")
        print(f"Loaded {re.count()} replay records")
    else:
        print(f"Replay engine ready: {re.count()} records")


def cmd_sample(args):
    config = SynthesisConfig(num_workflows=args.num, seed=42, strategy=args.strategy, validate=False, repair=False, deduplicate=False, output_path=args.output)
    engine = SynthesisEngine(config)
    exporter = get_exporter("jsonl")
    exporter.export(engine.generate(), args.output)
    print(f"Generated {args.num} samples to {args.output}")


# ========== V13 Command Implementations ==========

def cmd_build_sft(args):
    config = PipelineConfig(
        num_workflows=args.num_workflows, seed=args.seed, strategy=args.strategy,
        domains=args.domains or ["cloud_compute", "cloud_networking", "cloud_storage", "devops_pipeline", "security_operations", "monitoring_incident", "database", "kubernetes", "itsm_servicenow", "finops"],
        sft_output=args.output, validate=not args.no_validate, repair=not args.no_repair,
        deduplicate=not args.no_dedup, quality_threshold=args.quality_threshold,
        curriculum_enabled=not args.no_curriculum, balance_enabled=not args.no_balance,
        task_families=args.task_families or [], log_interval=args.log_interval,
        stream_batch_size=args.batch_size,
    )
    print(f"Building SFT dataset: {args.num_workflows} workflows -> SFT records")
    print(f"  Strategy: {args.strategy}, Seed: {args.seed}")
    print(f"  Curriculum: {not args.no_curriculum}, Balance: {not args.no_balance}")
    print(f"  Quality threshold: {args.quality_threshold}")
    print(f"  Output: {args.output}")
    print()

    pipeline = PipelineEngine(config)
    start = time.time()
    stats = pipeline.run_pipeline(args.output)
    elapsed = time.time() - start

    print(f"\nPipeline complete!")
    print(f"  Total workflows processed: {stats.total_workflows}")
    print(f"  Total SFT records generated: {stats.total_records}")
    print(f"  Quality passed: {stats.quality_passed}, Rejected: {stats.quality_rejected}")
    print(f"  Deduplicated: {stats.total_deduped}")
    print(f"  Curriculum: {stats.curriculum_by_level}")
    print(f"  Records/second: {stats.records_per_second:.1f}")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Output: {args.output}")


def cmd_build_benchmark(args):
    if "all" in args.benchmarks:
        args.benchmarks = ["planning", "repair", "translation", "optimization", "execution", "failure", "tool_selection", "graph_reasoning"]
    config = BenchmarkConfig(
        num_workflows=args.num_workflows, seed=args.seed,
        domains=args.domains or ["cloud_compute", "devops_pipeline", "security_operations", "monitoring_incident"],
        output_dir=args.output_dir,
    )
    bg = BenchmarkGenerator(config)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Building {len(args.benchmarks)} benchmark datasets in {args.output_dir}/")

    benchmark_map = {
        "planning": bg.generate_planning_benchmark,
        "repair": bg.generate_repair_benchmark,
        "translation": bg.generate_translation_benchmark,
        "optimization": bg.generate_optimization_benchmark,
        "execution": bg.generate_execution_prediction_benchmark,
        "failure": bg.generate_failure_analysis_benchmark,
        "tool_selection": bg.generate_tool_selection_benchmark,
        "graph_reasoning": bg.generate_graph_reasoning_benchmark,
    }
    for name in args.benchmarks:
        fn = benchmark_map.get(name)
        if fn:
            print(f"  Generating {name} benchmark...")
            bset = fn()
            path = os.path.join(args.output_dir, f"{name}.jsonl")
            bg.export_benchmark(bset, path)
            print(f"    {len(bset.records)} records -> {path}")
    print("Benchmark build complete.")


def cmd_package(args):
    from ..ir.models import SFTRecord, SFTMetadata
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Packaging {args.input} into {len(args.formats)} formats in {args.output_dir}/")

    records_by_split = {}
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            md = d.get("metadata", {})
            rec = SFTRecord(
                id=d.get("id", ""), task=d.get("task", ""), difficulty=d.get("difficulty", ""),
                domain=d.get("domain", ""), instruction=d.get("instruction", ""),
                input=d.get("input", ""), output=d.get("output", ""),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=md.get("complexity", 0.0), strategy=md.get("strategy", ""),
                    template=md.get("template", ""), mutation_history=md.get("mutation_history", []),
                    curriculum_level=md.get("curriculum_level", ""),
                    execution_validated=md.get("execution_validated", False),
                    generation_seed=md.get("generation_seed", 0),
                    quality_score=md.get("quality_score", 1.0),
                    task_family=md.get("task_family", ""),
                    domains=md.get("domains", []),
                )
            )
            if args.split_by:
                key = getattr(rec.metadata, args.split_by, "unknown") or getattr(rec, args.split_by, "unknown") or "unknown"
                records_by_split.setdefault(key, []).append(rec)
            records_by_split.setdefault("all", []).append(rec)

    for split_key, split_records in records_by_split.items():
        for fmt in args.formats:
            try:
                exporter = get_sft_exporter(fmt)
                if split_key == "all":
                    fname = f"automation_sft.{fmt}"
                else:
                    fname = f"{split_key}.{fmt}"
                fpath = os.path.join(args.output_dir, fname)
                exporter.export_records_batch(split_records, fpath)
                print(f"  {split_key}:{fmt} -> {fpath} ({len(split_records)} records)")
            except Exception as e:
                print(f"  {split_key}:{fmt} -> SKIPPED ({e})")

    # Generate per-backend/per-task-family splits
    if not args.split_by:
        backend_groups: Dict[str, List] = {}
        task_groups: Dict[str, List] = {}
        for rec in records_by_split.get("all", []):
            bk = rec.metadata.backend or "unknown"
            backend_groups.setdefault(bk, []).append(rec)
            tf = rec.metadata.task_family or "unknown"
            task_groups.setdefault(tf, []).append(rec)

        for fmt in ["jsonl"]:
            for bk, brecs in backend_groups.items():
                fpath = os.path.join(args.output_dir, f"{bk}_sft.{fmt}")
                get_sft_exporter(fmt).export_records_batch(brecs, fpath)
                print(f"  backend:{bk} -> {fpath} ({len(brecs)} records)")
            for tf, trecs in task_groups.items():
                fname = f"{tf.replace('_', '_')}.{fmt}" if not tf.startswith("planning") else f"planning.{fmt}"
                fpath = os.path.join(args.output_dir, fname)
                get_sft_exporter(fmt).export_records_batch(trecs, fpath)

    print("Packaging complete.")


def cmd_curriculum(args):
    from ..ir.models import SFTRecord, SFTMetadata
    from ..curriculum.assigner import CurriculumLevel
    assigner = CurriculumAssigner()
    out_count = 0
    total = 0
    with open(args.input, 'r', encoding='utf-8') as fi, open(args.output, 'w', encoding='utf-8') as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            total += 1
            d = json.loads(line)
            md = d.get("metadata", {})
            rec = SFTRecord(
                id=d.get("id", ""), task=d.get("task", ""), difficulty=d.get("difficulty", ""),
                domain=d.get("domain", ""), instruction=d.get("instruction", ""),
                input=d.get("input", ""), output=d.get("output", ""),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=md.get("complexity", 0.0), strategy=md.get("strategy", ""),
                    template=md.get("template", ""), mutation_history=md.get("mutation_history", []),
                    curriculum_level=md.get("curriculum_level", ""),
                    execution_validated=md.get("execution_validated", False),
                    generation_seed=md.get("generation_seed", 0),
                    quality_score=md.get("quality_score", 1.0),
                    task_family=md.get("task_family", ""),
                    domains=md.get("domains", []),
                )
            )
            level = assigner.assign_record(rec)
            rec.metadata.curriculum_level = level.value
            rec.difficulty = level.value
            if args.level and level.value != args.level:
                continue
            fo.write(json.dumps(rec.to_dict(), default=str) + '\n')
            out_count += 1
    print(f"Curriculum assigned: {out_count}/{total} records written to {args.output}")
    print(f"  Levels: {dict((l.value, 0) for l in CurriculumLevel)} -> check output for distribution")


def cmd_quality(args):
    from ..ir.models import SFTRecord, SFTMetadata
    qconfig = QualityConfig(min_instruction_length=args.min_instruction_len, max_instruction_length=args.max_instruction_len)
    scorer = QualityScorer(qconfig)
    total = 0
    passed = 0
    with open(args.input, 'r', encoding='utf-8') as fi, open(args.output, 'w', encoding='utf-8') as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            total += 1
            d = json.loads(line)
            md = d.get("metadata", {})
            rec = SFTRecord(
                id=d.get("id", ""), task=d.get("task", ""), difficulty=d.get("difficulty", ""),
                domain=d.get("domain", ""), instruction=d.get("instruction", ""),
                input=d.get("input", ""), output=d.get("output", ""),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=md.get("complexity", 0.0), strategy=md.get("strategy", ""),
                    template=md.get("template", ""), mutation_history=md.get("mutation_history", []),
                    curriculum_level=md.get("curriculum_level", ""),
                    execution_validated=md.get("execution_validated", False),
                    generation_seed=md.get("generation_seed", 0),
                    quality_score=md.get("quality_score", 1.0),
                    task_family=md.get("task_family", ""),
                    domains=md.get("domains", []),
                )
            )
            score = scorer.score_record(rec)
            rec.metadata.quality_score = score.overall
            if scorer.is_acceptable(score, args.threshold):
                fo.write(json.dumps(rec.to_dict(), default=str) + '\n')
                passed += 1
    print(f"Quality scoring: {passed}/{total} passed (threshold={args.threshold})")


def cmd_deduplicate(args):
    from ..ir.models import SFTRecord, SFTMetadata
    seen = set()
    total = 0
    kept = 0
    with open(args.input, 'r', encoding='utf-8') as fi, open(args.output, 'w', encoding='utf-8') as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            total += 1
            d = json.loads(line)
            sig = d.get("instruction", "")[:100] + "|" + d.get("output", "")[:100] + "|" + d.get("task", "")
            if sig in seen:
                continue
            seen.add(sig)
            fo.write(line + '\n')
            kept += 1
    print(f"Deduplication: {kept}/{total} kept, {total - kept} removed")


def cmd_balance(args):
    from ..ir.models import SFTRecord, SFTMetadata
    records = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            md = d.get("metadata", {})
            records.append(SFTRecord(
                id=d.get("id", ""), task=d.get("task", ""), difficulty=d.get("difficulty", ""),
                domain=d.get("domain", ""), instruction=d.get("instruction", ""),
                input=d.get("input", ""), output=d.get("output", ""),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=md.get("complexity", 0.0), strategy=md.get("strategy", ""),
                    template=md.get("template", ""), mutation_history=md.get("mutation_history", []),
                    curriculum_level=md.get("curriculum_level", ""),
                    execution_validated=md.get("execution_validated", False),
                    generation_seed=md.get("generation_seed", 0),
                    quality_score=md.get("quality_score", 1.0),
                    task_family=md.get("task_family", ""),
                    domains=md.get("domains", []),
                )
            ))
    balancer = BalancerEngine(BalancerConfig(seed=42))
    result = balancer.balance(records, args.dimensions)
    with open(args.output, 'w', encoding='utf-8') as fo:
        for rec in result.records:
            fo.write(json.dumps(rec.to_dict(), default=str) + '\n')
    print(f"Balancing: {len(records)} -> {len(result.records)}")
    print(f"  Dropped: {result.dropped}, Duplicated: {result.duplicated}")
    print(f"  Balanced classes: {len(result.balanced_counts)}")
    for k, v in sorted(result.balanced_counts.items()):
        print(f"    {k}: {v}")


# ========== V14 Streaming Corpus Builder Command Implementations ==========

def cmd_ingest(args):
    config = CorpusConfig()
    if args.config:
        config = CorpusConfig.from_yaml(args.config)
    if args.workspace:
        config.workspace.path = args.workspace
    if args.max_size_gb:
        config.workspace.max_size_gb = args.max_size_gb
    if args.max_repo_gb:
        config.workspace.max_repo_size_gb = args.max_repo_gb
    if args.output:
        config.dataset.output = args.output
    if args.format:
        config.dataset.format = args.format
    if args.quality_threshold:
        config.dataset.quality_threshold = args.quality_threshold
    if args.max_records:
        config.dataset.max_records_per_repo = args.max_records
    if args.workers:
        config.processing.workers = args.workers
    if args.checkpoint:
        config.checkpoint.path = args.checkpoint
    if args.enabled_technologies:
        config.technologies.enabled = args.enabled_technologies
    if args.shallow:
        config.processing.shallow_clone_depth = args.shallow
    if args.no_cleanup:
        config.workspace.cleanup_on_exit = False

    pipeline = CorpusPipeline(config)

    repo_sources = []
    for source in args.sources:
        if os.path.isfile(source) and source.endswith(".txt"):
            with open(source, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        repo_sources.append(line)
        else:
            repo_sources.append(source)

    print(f"Streaming Corpus Builder (V14)")
    print(f"  Sources: {len(repo_sources)}")
    print(f"  Workers: {config.processing.workers}")
    print(f"  Output: {config.dataset.output}")
    print(f"  Workspace: {config.workspace.path}")
    print(f"  Max workspace: {config.workspace.max_size_gb}GB")
    print(f"  Format: {config.dataset.format}")
    print()

    if args.resume:
        start = time.time()
        progress = pipeline.resume(repo_sources)
        elapsed = time.time() - start
    else:
        start = time.time()
        progress = pipeline.run(repo_sources)
        elapsed = time.time() - start

    print(f"\nIngest complete!")
    print(f"  Repos processed: {progress.repos_processed}")
    print(f"  Repos failed: {progress.repos_failed}")
    print(f"  Repos skipped: {progress.repos_skipped}")
    print(f"  Workflows found: {progress.workflows_found}")
    print(f"  Records written: {progress.records_written}")
    print(f"  Quality rejected: {progress.records_quality_rejected}")
    print(f"  Deduped: {progress.records_deduped}")
    print(f"  Records/second: {progress.records_per_second:.1f}")
    print(f"  Elapsed: {elapsed:.2f}s")


def cmd_corpus(args):
    config = CorpusConfig()
    if args.config:
        config = CorpusConfig.from_yaml(args.config)
    if args.output:
        config.dataset.output = args.output
    if args.workers:
        config.processing.workers = args.workers
    if args.resume and args.__dict__.get("checkpoint"):
        config.checkpoint.path = args.checkpoint

    pipeline = CorpusPipeline(config)
    print(f"Processing repository list: {args.list}")
    print(f"  Workers: {config.processing.workers}")
    print(f"  Output: {config.dataset.output}")

    if args.resume:
        start = time.time()
        progress = pipeline.resume(pipeline._load_repo_list(args.list))
        elapsed = time.time() - start
    else:
        start = time.time()
        progress = pipeline.run(pipeline._load_repo_list(args.list))
        elapsed = time.time() - start

    print(f"\nCorpus build complete!")
    print(f"  Repos processed: {progress.repos_processed}")
    print(f"  Records written: {progress.records_written}")
    print(f"  Elapsed: {elapsed:.2f}s")


def cmd_crawl(args):
    from ..repositories.fetcher import RepoSource
    source_map = {"git": RepoSource.GIT, "local": RepoSource.LOCAL, "zip": RepoSource.ZIP}
    source_type = source_map.get(args.source, RepoSource.GIT)

    config = CorpusConfig()
    config.dataset.quality_threshold = args.quality_threshold
    config.dataset.max_records_per_repo = args.max_records
    pipeline = CorpusPipeline(config)

    records = list(pipeline.generate_records_from_repo(args.url, source=source_type))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec.to_dict(), default=str) + "\n")
        print(f"Generated {len(records)} records -> {args.output}")
    else:
        for rec in records:
            print(json.dumps(rec.to_dict(), default=str))


def cmd_resume(args):
    config = CorpusConfig()
    if args.config:
        config = CorpusConfig.from_yaml(args.config)
    if args.output:
        config.dataset.output = args.output
    if args.checkpoint:
        config.checkpoint.path = args.checkpoint
    if args.workers:
        config.processing.workers = args.workers

    pipeline = CorpusPipeline(config)
    repo_sources = []
    for source in args.sources:
        if os.path.isfile(source) and source.endswith(".txt"):
            with open(source, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        repo_sources.append(line)
        else:
            repo_sources.append(source)

    print(f"Resuming corpus ingestion from checkpoint: {config.checkpoint.path}")
    start = time.time()
    progress = pipeline.resume(repo_sources)
    elapsed = time.time() - start

    print(f"\nResume complete!")
    print(f"  Repos processed: {progress.repos_processed}")
    print(f"  Records written: {progress.records_written}")
    print(f"  Elapsed: {elapsed:.2f}s")


def cmd_checkpoint(args):
    checkpoint_path = args.checkpoint
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    mgr = CheckpointManager(checkpoint_path)
    state = mgr.load()

    if args.action == "show":
        if state:
            print(f"Checkpoint: {checkpoint_path}")
            print(f"  Version: {state.version}")
            print(f"  Timestamp: {state.timestamp}")
            print(f"  Processed repos: {len(state.processed_urls)}")
            print(f"  Failed repos: {len(state.failed_urls)}")
            print(f"  Skipped repos: {len(state.skipped_urls)}")
            print(f"  Dataset offset: {state.dataset_offset}")
            print(f"  Stats:")
            print(f"    Repos processed: {state.stats.repos_processed}")
            print(f"    Repos failed: {state.stats.repos_failed}")
            print(f"    Workflows found: {state.stats.workflows_found}")
            print(f"    Records generated: {state.stats.records_generated}")
            print(f"    Records written: {state.stats.records_written}")
            if state.failed_urls:
                print(f"  Failed URLs:")
                for url, error in list(state.failed_urls.items())[:10]:
                    print(f"    {url}: {error[:80]}")
        else:
            print(f"No checkpoint found at: {checkpoint_path}")
    elif args.action == "clear":
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"Checkpoint cleared: {checkpoint_path}")
        else:
            print(f"No checkpoint to clear at: {checkpoint_path}")
    elif args.action == "prune":
        if state:
            print(f"Checkpoint would be pruned (keep={args.keep}): {checkpoint_path}")
        else:
            print(f"No checkpoint to prune at: {checkpoint_path}")


def cmd_clean(args):
    workspace = os.path.abspath(args.workspace)
    cleanup = RepositoryCleanup(workspace)
    if args.all:
        count = cleanup.cleanup_workspace()
        print(f"Cleaned entire workspace ({count} items removed): {workspace}")
    else:
        count = cleanup.cleanup_all()
        print(f"Cleaned tracked repos ({count} removed): {workspace}")


def cmd_storage(args):
    workspace = os.path.abspath(args.workspace)
    os.makedirs(workspace, exist_ok=True)
    dm = DiskManager(workspace)
    stats = dm.get_stats()

    print(f"Storage Statistics for: {workspace}")
    print(f"  Total:  {stats.total_bytes / (1024**3):.2f} GB")
    print(f"  Used:   {stats.used_bytes / (1024**3):.2f} GB")
    print(f"  Free:   {stats.free_bytes / (1024**3):.2f} GB")
    print(f"  Workspace: {stats.workspace_bytes / (1024**3):.2f} GB")
    print(f"  Cache:  {stats.cache_bytes / (1024**3):.2f} GB")
    print(f"  Active repos: {stats.repo_count}")
    if args.verbose:
        print(f"\n  Limits:")
        print(f"    Max workspace: {stats.max_workspace_bytes / (1024**3):.1f} GB")
        print(f"    Max per repo:  {stats.max_repo_bytes / (1024**3):.1f} GB")


def cmd_analyze(args):
    from ..ingest.scanner import RepositoryScanner
    from ..ingest.detector import TechnologyDetector
    from ..parsers import ParserRegistry

    repo_path = os.path.abspath(args.path)
    if not os.path.isdir(repo_path):
        print(f"Error: not a directory: {repo_path}")
        return

    print(f"Analyzing repository: {repo_path}")
    print()

    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)

    print(f"Files: {scan.total_files} ({scan.total_size_bytes / 1024:.1f} KB)")
    print(f"  README: {'Yes' if scan.has_readme else 'No'}")
    print(f"  License: {'Yes' if scan.has_license else 'No'}")
    print(f"  Tests: {'Yes' if scan.has_tests else 'No'}")
    print(f"  Examples: {'Yes' if scan.has_examples else 'No'}")
    print(f"  Toy: {'Yes' if scan.is_toy else 'No'}")
    print()

    categories = {k: len(v) for k, v in scan.files.items() if v}
    if categories:
        print("File categories:")
        for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
            print(f"  {cat}: {count}")
        print()

    if scan.languages:
        print("Languages (by extension):")
        for ext, count in sorted(scan.languages.items(), key=lambda x: -x[1])[:10]:
            print(f"  {ext}: {count} files")
        print()

    detector = TechnologyDetector(
        enabled_technologies=args.technologies or list(ParserRegistry.get_all().keys())
    )
    techs = detector.detect(repo_path, scan.all_files)

    if techs:
        print("Detected technologies:")
        for tech, confidence in sorted(techs.items(), key=lambda x: -x[1]):
            indicator = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
            print(f"  {tech:25s} [{indicator}] {confidence:.1%}")
    else:
        print("No supported automation technologies detected.")

    if args.verbose:
        wf_files = scan.files.get("workflow", [])
        if wf_files:
            print(f"\nPotential workflow files ({len(wf_files)}):")
            for wf in wf_files[:10]:
                print(f"  {os.path.relpath(wf, repo_path)[:80]}")


# ========== V15 Knowledge Extraction Command Implementations ==========

def cmd_extract_knowledge(args):
    repo_path = os.path.abspath(args.path)
    if not os.path.isdir(repo_path):
        print(f"Error: not a directory: {repo_path}")
        return

    from ..ingest.scanner import RepositoryScanner
    from ..ingest.detector import TechnologyDetector
    from ..parsers import ParserRegistry

    engine = KnowledgeExtractionEngine(
        max_apis=args.max_apis, max_errors=args.max_errors, max_examples=args.max_examples,
    )

    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)
    if scan.is_toy:
        print("Repository appears to be a toy/sample. Consider using a real enterprise repository.")
        return

    detector = TechnologyDetector()
    technologies = detector.detect(repo_path, scan.all_files)

    print(f"Enterprise Knowledge Extraction (V15)")
    print(f"  Repository: {repo_path}")
    print(f"  Files: {scan.total_files}")
    print(f"  Technologies: {len(technologies)}")
    print(f"  Output: {args.output}")
    print()

    count = 0
    with open(args.output, "w", encoding="utf-8") as fo:
        for ctx in engine.extract_all(repo_path, scan.all_files, technologies, []):
            if isinstance(ctx, KnowledgeExtractionResult):
                continue
            fo.write(json.dumps(ctx.to_dict(), default=str) + "\n")
            count += 1

    print(f"Knowledge extraction complete!")
    print(f"  Total records generated: {count}")
    print(f"  Output: {args.output}")


def cmd_extract_api(args):
    from ..ingest.scanner import RepositoryScanner
    repo_path = os.path.abspath(args.path)
    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)

    engine = KnowledgeExtractionEngine(max_apis=args.__dict__.get("max_apis", 50))
    apis = list(engine.api_extractor.extract_from_files(scan.all_files, repo_path))

    count = 0
    with open(args.output, "w", encoding="utf-8") as fo:
        for record in engine.api_extractor.generate_sft_records(iter(apis)):
            fo.write(json.dumps(record.to_dict(), default=str) + "\n")
            count += 1
        if len(apis) >= 2:
            for record in engine.api_extractor.generate_comparison_records(apis[:6]):
                fo.write(json.dumps(record.to_dict(), default=str) + "\n")
                count += 1

    print(f"API extraction complete: {count} records, {len(apis)} APIs found")
    print(f"  Output: {args.output}")


def cmd_extract_patterns(args):
    from ..ingest.scanner import RepositoryScanner
    repo_path = os.path.abspath(args.path)
    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)

    engine = KnowledgeExtractionEngine()
    patterns = list(engine.pattern_extractor.extract_from_repository(scan.all_files, repo_path))

    count = 0
    with open(args.output, "w", encoding="utf-8") as fo:
        for record in engine.pattern_extractor.generate_sft_records(patterns):
            if record:
                fo.write(json.dumps(record.to_dict(), default=str) + "\n")
                count += 1

    print(f"Pattern extraction complete: {count} records, {len(patterns)} patterns found")
    print(f"  Output: {args.output}")


def cmd_extract_errors(args):
    from ..ingest.scanner import RepositoryScanner
    repo_path = os.path.abspath(args.path)
    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)

    engine = KnowledgeExtractionEngine(max_errors=args.__dict__.get("max_errors", 100))
    errors = list(engine.error_extractor.extract_from_repository(scan.all_files, repo_path))

    count = 0
    with open(args.output, "w", encoding="utf-8") as fo:
        for record in engine.error_extractor.generate_sft_records(errors):
            if record:
                fo.write(json.dumps(record.to_dict(), default=str) + "\n")
                count += 1

    print(f"Error extraction complete: {count} records, {len(errors)} errors found")
    print(f"  Output: {args.output}")


def cmd_build_ontology(args):
    from ..ingest.scanner import RepositoryScanner
    from ..ingest.detector import TechnologyDetector
    from ..parsers import ParserRegistry

    repo_path = os.path.abspath(args.path)
    scanner = RepositoryScanner()
    scan = scanner.scan(repo_path)
    detector = TechnologyDetector()
    technologies = detector.detect(repo_path, scan.all_files)

    builder = OntologyBuilder()
    ontology = builder.build_from_repository(repo_path, technologies, scan.all_files, [])
    path = builder.export_ontology(ontology, args.output)

    print(f"Ontology built: {len(ontology.services)} services, {len(ontology.actions)} actions, {len(ontology.roles)} roles")
    print(f"  Output: {path}")


# ========== V16 Production Dataset Builder Command Implementations ==========

def cmd_build_production(args):
    from ..production.runner import ProductionPipeline, ProductionConfig

    config = ProductionConfig(
        manifest_path=os.path.abspath(args.manifest),
        output_dir=os.path.abspath(args.output_dir),
        workspace=os.path.abspath(args.workspace),
        checkpoint_path=os.path.abspath(args.checkpoint),
        shard_size=args.shard_size,
        quality_threshold=args.quality_threshold,
        max_records_per_repo=args.max_records,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_repos=args.max_repos,
        enabled_technologies=args.enabled_technologies or [],
        formats=args.format,
        intermediate_path=os.path.join(os.path.abspath(args.output_dir), "intermediate.jsonl"),
    )

    pipeline = ProductionPipeline(config)

    print(f"Production Dataset Builder (V16)")
    print(f"  Manifest: {args.manifest}")
    print(f"  Output: {args.output_dir}")
    print(f"  Shard size: {args.shard_size}")
    print(f"  Formats: {', '.join(args.format)}")
    print(f"  Splits: train={1-args.test_ratio-args.val_ratio:.0%}, val={args.val_ratio:.0%}, test={args.test_ratio:.0%}")
    print()

    print("Phase 1: Build - Processing repositories...")
    pipeline.run()

    print()
    print("Phase 2: Post-process - Dedup, tokenize, split, shard, package...")
    pipeline.process()

    print()
    print("Phase 3: Verify - Validating output shards...")
    pipeline.verify()

    print()
    print("Phase 4: Report - Generating dataset report and manifest...")
    pipeline.generate_report()

    print()
    print("Production build complete!")


def cmd_resume_production(args):
    from ..production.runner import ProductionPipeline, ProductionConfig

    config = ProductionConfig(
        manifest_path=os.path.abspath(args.manifest),
        output_dir=os.path.abspath(args.output_dir),
        workspace=os.path.abspath(args.workspace),
        checkpoint_path=os.path.abspath(args.checkpoint),
        shard_size=args.shard_size,
        intermediate_path=os.path.join(os.path.abspath(args.output_dir), "intermediate.jsonl"),
    )

    pipeline = ProductionPipeline(config)

    print(f"Resuming production build from checkpoint: {args.checkpoint}")
    print(f"  Manifest: {args.manifest}")
    print(f"  Output: {args.output_dir}")
    print()

    pipeline.run()

    print()
    print("Phase 2: Post-process...")
    pipeline.process()

    print()
    print("Phase 3: Verify...")
    pipeline.verify()

    print()
    print("Phase 4: Report...")
    pipeline.generate_report()

    print()
    print("Resume complete!")


def cmd_verify_production(args):
    from ..production.runner import ProductionPipeline, ProductionConfig

    dataset_dir = os.path.abspath(args.dataset_dir)
    config = ProductionConfig(output_dir=dataset_dir)
    pipeline = ProductionPipeline(config)
    pipeline.verify()


def cmd_report_production(args):
    from ..production.runner import ProductionPipeline, ProductionConfig
    from ..production.reports import validate_all_shards

    dataset_dir = os.path.abspath(args.dataset_dir)
    config = ProductionConfig(
        output_dir=dataset_dir,
        intermediate_path=os.path.abspath(args.intermediate),
        checkpoint_path=os.path.abspath(args.checkpoint),
    )
    pipeline = ProductionPipeline(config)

    from ..production.sharding import list_shards
    shards = list_shards(dataset_dir)

    validation_results = validate_all_shards(dataset_dir)

    if shards:
        from ..production.statistics import DatasetStatistics
        from ..production.sharding import read_shard
        from ..production.tokenizer import Tokenizer

        stats = DatasetStatistics()
        tokenizer = Tokenizer()
        all_tokens = []

        for shard in shards:
            try:
                for record in read_shard(shard.path):
                    tc = tokenizer.count_record(record)
                    all_tokens.append(tc.total_tokens)
                    stats.update(record)
            except Exception:
                pass

        stats.finalize()
        stats.shard_count = len(shards)

        split_details = {}
        for s in shards:
            split_details[s.split] = split_details.get(s.split, 0) + s.record_count
        stats.split_sizes = split_details

        from ..production.tokenizer import TokenCount, TokenizerStats
        token_stats_obj = tokenizer.compute_stats([TokenCount(total_tokens=t) for t in all_tokens])

        token_dict = {
            "total_tokens": token_stats_obj.total_tokens,
            "avg_tokens_per_record": token_stats_obj.avg_tokens_per_record,
            "max_tokens": token_stats_obj.max_tokens,
            "min_tokens": token_stats_obj.min_tokens,
            "token_buckets": token_stats_obj.token_buckets,
            "records_tokenized": token_stats_obj.records_tokenized,
        }

        from ..production.reports import DatasetReport, build_production_manifest
        report = DatasetReport(
            dataset_version="1.0.0",
            generated_at=__import__('datetime').datetime.utcnow().isoformat(),
            statistics=stats,
            token_stats=token_dict,
            split_details=split_details,
            shard_details=[s.__dict__ for s in shards],
            validation_results=[r.__dict__ for r in validation_results],
        )

        reports_dir = os.path.join(dataset_dir, "reports")
        os.makedirs(reports_dir, exist_ok=True)
        report.save_markdown(os.path.join(reports_dir, "dataset_report.md"))
        report.save_json(os.path.join(reports_dir, "dataset_report.json"))

        manifest = build_production_manifest(
            stats=stats, token_stats=token_dict,
            split_details=split_details, shard_count=len(shards),
            config_used={},
        )
        manifests_dir = os.path.join(dataset_dir, "manifests")
        os.makedirs(manifests_dir, exist_ok=True)
        manifest.save(os.path.join(manifests_dir, "production_manifest.yaml"))
        manifest.save(os.path.join(manifests_dir, "production_manifest.json"))

        print(f"Report generated: {reports_dir}/")
        print(f"  Records: {stats.total_records}")
        print(f"  Shards: {stats.shard_count}")
        valid_count = sum(1 for r in validation_results if r.valid)
        print(f"  Valid shards: {valid_count}/{len(validation_results)}")
    else:
        print(f"No shards found in {dataset_dir}. Run build-production or process first.")


def cmd_tokenize(args):
    from ..production.tokenizer import Tokenizer, TokenCount

    input_path = os.path.abspath(args.input)
    tokenizer = Tokenizer()
    all_counts = []
    total = 0

    print(f"Tokenizing: {input_path}")

    if os.path.isdir(input_path):
        from ..production.sharding import list_shards, read_shard
        shards = list_shards(input_path)
        for shard in shards:
            for record in read_shard(shard.path):
                tc = tokenizer.count_record(record)
                all_counts.append(tc)
                total += 1
                if total % 10000 == 0:
                    print(f"  Tokenized {total} records...")
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                from ..ir.models import SFTRecord, SFTMetadata
                md = d.get("metadata", {}) or {}
                record = SFTRecord(
                    id=str(d.get("id", "")), task=str(d.get("task", "")),
                    difficulty=str(d.get("difficulty", "")), domain=str(d.get("domain", "")),
                    instruction=str(d.get("instruction", "")), input=str(d.get("input", "")),
                    output=str(d.get("output", "")),
                    metadata=SFTMetadata(
                        backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                        complexity=float(md.get("complexity", 0.0)),
                        strategy=md.get("strategy", ""), template=md.get("template", ""),
                        curriculum_level=md.get("curriculum_level", ""),
                        quality_score=float(md.get("quality_score", 1.0)),
                        task_family=md.get("task_family", ""),
                    ),
                )
                tc = tokenizer.count_record(record)
                all_counts.append(tc)
                total += 1

    token_stats = tokenizer.compute_stats(all_counts)
    print(f"\nToken Statistics ({total} records):")
    print(f"  Total tokens: {token_stats.total_tokens:,}")
    print(f"  Avg tokens/record: {token_stats.avg_tokens_per_record:.1f}")
    print(f"  Max tokens: {token_stats.max_tokens:,}")
    print(f"  Min tokens: {token_stats.min_tokens:,}")
    print(f"  Token buckets:")
    for bucket, count in sorted(token_stats.token_buckets.items()):
        print(f"    {bucket}: {count}")

    if args.output:
        import json
        with open(args.output, "w", encoding="utf-8") as fo:
            json.dump({
                "total_records": total,
                "total_tokens": token_stats.total_tokens,
                "avg_tokens_per_record": token_stats.avg_tokens_per_record,
                "max_tokens": token_stats.max_tokens,
                "min_tokens": token_stats.min_tokens,
                "token_buckets": token_stats.token_buckets,
            }, fo, indent=2)
        print(f"\nToken stats saved to: {args.output}")


def cmd_split(args):
    from ..production.splits import Splitter
    from ..production.tokenizer import Tokenizer
    from ..production.sharding import ShardWriter
    from ..ir.models import SFTRecord, SFTMetadata

    input_path = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output_dir)

    splitter = Splitter(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=1.0 - args.train_ratio - args.val_ratio,
        seed=args.seed,
    )
    tokenizer = Tokenizer()

    writers = {
        "train": ShardWriter(output_dir, "train", "jsonl", args.shard_size),
        "validation": ShardWriter(output_dir, "validation", "jsonl", args.shard_size),
        "test": ShardWriter(output_dir, "test", "jsonl", args.shard_size),
    }

    total = 0
    skipped = 0
    print(f"Splitting: {input_path}")
    print(f"  Ratios: train={args.train_ratio:.0%}, val={args.val_ratio:.0%}, test={1-args.train_ratio-args.val_ratio:.0%}")

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            d = json.loads(line)
            md = d.get("metadata", {}) or {}
            record = SFTRecord(
                id=str(d.get("id", "")), task=str(d.get("task", "")),
                difficulty=str(d.get("difficulty", "")), domain=str(d.get("domain", "")),
                instruction=str(d.get("instruction", "")), input=str(d.get("input", "")),
                output=str(d.get("output", "")),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=float(md.get("complexity", 0.0)),
                    strategy=md.get("strategy", ""), template=md.get("template", ""),
                    curriculum_level=md.get("curriculum_level", ""),
                    quality_score=float(md.get("quality_score", 1.0)),
                    task_family=md.get("task_family", ""),
                ),
            )
            tc = tokenizer.count_record(record)
            split = splitter.assign(record.id)
            writers[split].write(record, token_count=tc.total_tokens)

            if total % 10000 == 0:
                print(f"  Processed {total} records...")

    for w in writers.values():
        w.close()

    total_shards = sum(len(w.shards) for w in writers.values())
    print(f"\nSplit complete: {total} records")
    for split, writer in writers.items():
        shard_count = len(writer.shards)
        record_count = sum(s.record_count for s in writer.shards)
        print(f"  {split}: {record_count} records in {shard_count} shards")
    print(f"  Total shards: {total_shards}")
    print(f"  Output: {output_dir}")


def cmd_production_package(args):
    from ..production.sharding import ShardWriter
    from ..production.tokenizer import Tokenizer
    from ..ir.models import SFTRecord, SFTMetadata

    input_path = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output_dir)

    tokenizer = Tokenizer()
    writers = {}
    for fmt in args.formats:
        writers[fmt] = {
            "all": ShardWriter(output_dir, "all", fmt, args.shard_size),
        }

    total = 0
    print(f"Packaging: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            d = json.loads(line)
            md = d.get("metadata", {}) or {}
            record = SFTRecord(
                id=str(d.get("id", "")), task=str(d.get("task", "")),
                difficulty=str(d.get("difficulty", "")), domain=str(d.get("domain", "")),
                instruction=str(d.get("instruction", "")), input=str(d.get("input", "")),
                output=str(d.get("output", "")),
                metadata=SFTMetadata(
                    backend=md.get("backend", ""), workflow_id=md.get("workflow_id", ""),
                    complexity=float(md.get("complexity", 0.0)),
                    strategy=md.get("strategy", ""), template=md.get("template", ""),
                    curriculum_level=md.get("curriculum_level", ""),
                    quality_score=float(md.get("quality_score", 1.0)),
                    task_family=md.get("task_family", ""),
                ),
            )
            tc = tokenizer.count_record(record)
            for fmt in args.formats:
                writers[fmt]["all"].write(record, token_count=tc.total_tokens)

            if total % 10000 == 0:
                print(f"  Packaged {total} records...")

    all_shards = []
    for fmt in args.formats:
        writers[fmt]["all"].close()
        all_shards.extend(writers[fmt]["all"].shards)

    print(f"\nPackaging complete: {total} records into {len(all_shards)} shards")
    for fmt in args.formats:
        fmt_shards = [s for s in all_shards if s.format == fmt]
        total_records = sum(s.record_count for s in fmt_shards)
        print(f"  {fmt}: {len(fmt_shards)} shards, {total_records} records")
    print(f"  Output: {output_dir}")


# ========== V18 Production Training Orchestrator Command Implementations ==========


def cmd_train(args):
    from ..trainer.orchestrator import TrainingOrchestrator, OrchestratorConfig

    config = OrchestratorConfig(
        dataset_dir=os.path.abspath(args.dataset_dir),
        output_dir=os.path.abspath(args.output_dir),
        checkpoint_dir=os.path.abspath(args.checkpoint_dir),
        model_name_or_path=args.model,
        model_type=args.model_type,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        use_4bit=not args.no_4bit,
        use_lora=not args.no_lora,
        use_curriculum=not args.no_curriculum,
        lora_r=args.lora_r,
        run_evaluation=not args.no_eval,
        run_benchmark=not args.no_benchmark,
        export_gguf=not args.no_gguf,
        hardware_profile=args.hardware,
        resume=args.resume,
    )

    orchestrator = TrainingOrchestrator(config)
    print(f"V18 Training Orchestrator")
    print(f"  Model: {args.model}")
    print(f"  Dataset: {args.dataset_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Max Seq Length: {args.max_seq_length}")
    print(f"  Batch: {args.batch_size}, Grad Accum: {args.grad_accum}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}")
    print()

    orchestrator.initialize()
    print("Loading model...")
    orchestrator.load_model()
    print("Loading dataset...")
    records = orchestrator.load_dataset()

    print("Running curriculum...")
    curriculum_summary = orchestrator.run_curriculum(records)
    print(f"  Records: {curriculum_summary.total_records}")
    print(f"  Stages: {len(curriculum_summary.stages)}")

    print("Training...")
    train_result = orchestrator.train(train_dataset=None)
    if train_result:
        print(f"  Loss: {train_result.get('training_loss', 'N/A')}")
        print(f"  Steps: {train_result.get('global_step', 0)}")

    if not args.no_eval:
        print("Evaluating...")
        eval_result = orchestrator.evaluate(eval_dataset=None)
        print(f"  Perplexity: {eval_result.perplexity:.4f}")

    if not args.no_benchmark:
        print("Benchmarking...")
        bench_result = orchestrator.benchmark()
        print(f"  Accuracy: {bench_result.overall_accuracy:.2%}")

    print("Merging LoRA...")
    merge_result = orchestrator.merge()
    print(f"  Output: {merge_result.output_path}")

    if not args.no_gguf:
        print("Exporting GGUF...")
        gguf_result = orchestrator.export_gguf()
        print(f"  Output: {gguf_result.output_path}")

    print("Generating model card...")
    orchestrator.generate_model_card()

    print("Exporting model...")
    export_result = orchestrator.export_model()
    print(f"  Export paths: {list(export_result.exported_paths.keys())}")

    print(f"\nTraining complete! Output: {os.path.abspath(args.output_dir)}")


def cmd_resume_training(args):
    from ..trainer.orchestrator import TrainingOrchestrator, OrchestratorConfig

    config = OrchestratorConfig(
        output_dir=os.path.abspath(args.output_dir),
        checkpoint_dir=os.path.abspath(args.checkpoint_dir),
        dataset_dir=os.path.abspath(args.dataset_dir),
        model_name_or_path=args.model,
        resume=True,
    )
    orchestrator = TrainingOrchestrator(config)
    orchestrator.initialize()
    orchestrator.load_model()

    state = orchestrator.get_checkpointer().get_state()
    print(f"Resuming training from checkpoint")
    print(f"  Stage: {state.stage}")
    print(f"  Epoch: {state.epoch}")
    print(f"  Step: {state.global_step}")
    print(f"  Completed stages: {state.completed_stages}")

    records = orchestrator.load_dataset()
    orchestrator.train(train_dataset=None)
    print(f"Resume complete. Output: {os.path.abspath(args.output_dir)}")


def cmd_evaluate_model(args):
    from ..trainer.evaluation import Evaluator, EvaluationConfig
    from ..trainer.inference import InferenceEngine
    import torch

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    evaluator = Evaluator()
    eval_dataset = []
    if args.dataset:
        import json
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    eval_dataset.append(json.loads(line))

    result = evaluator.evaluate(model, tokenizer, eval_dataset)
    output_dir = os.path.abspath(args.output)
    evaluator.save_result(result, os.path.join(output_dir, "evaluation_report.md"))
    evaluator.save_result_json(result, os.path.join(output_dir, "evaluation_results.json"))

    print(f"Evaluation Results:")
    print(f"  Loss: {result.loss:.4f}")
    print(f"  Perplexity: {result.perplexity:.4f}")
    print(f"  Accuracy: {result.accuracy:.4f}")
    print(f"  BLEU: {result.bleu:.4f}")
    print(f"  ROUGE-L: {result.rouge_l:.4f}")
    print(f"  Exact Match: {result.exact_match:.4f}")
    print(f"  pass@1: {result.pass_at_1:.4f}")
    print(f"  Token Accuracy: {result.token_accuracy:.4f}")
    print(f"  Output: {output_dir}")


def cmd_benchmark_model(args):
    from ..trainer.benchmark import BenchmarkSuite, BenchmarkConfig
    from ..trainer.inference import InferenceEngine

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    config = BenchmarkConfig(num_samples_per_task=args.samples)
    suite = BenchmarkSuite(config)
    result = suite.run(model, tokenizer)

    output_dir = os.path.abspath(args.output)
    suite.save_result(os.path.join(output_dir, "benchmark_report.md"))
    suite.save_result_json(os.path.join(output_dir, "benchmark_results.json"))

    print(f"Benchmark Results:")
    print(f"  Overall Accuracy: {result.overall_accuracy:.2%}")
    print(f"  Tasks: {result.num_tasks}")
    for name, task in sorted(result.tasks.items()):
        print(f"  {name}: acc={task.accuracy:.2%}, latency={task.latency_ms:.1f}ms")
    print(f"  Output: {output_dir}")


def cmd_merge_lora(args):
    from ..trainer.merger import LoRAMerger, MergerConfig
    from ..trainer.inference import InferenceEngine

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    config = MergerConfig(
        output_dir=os.path.abspath(args.output),
        use_half_precision=args.half,
    )
    merger = LoRAMerger(config)
    result = merger.merge(model, tokenizer)

    print(f"LoRA Merge complete!")
    print(f"  Output: {result.output_path}")
    print(f"  Size: {result.file_size_bytes / (1024**2):.1f} MB")
    print(f"  Tokenizer saved: {result.tokenizer_saved}")
    print(f"  Config saved: {result.config_saved}")


def cmd_export_gguf(args):
    from ..trainer.gguf import GGUFFactory, GGUFConfig
    from ..trainer.inference import InferenceEngine

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    config = GGUFConfig(
        output_dir=os.path.abspath(args.output),
        quant_method=args.quant,
    )
    factory = GGUFFactory(config)
    result = factory.convert(model, tokenizer)

    print(f"GGUF Export complete!")
    print(f"  Quant: {args.quant}")
    print(f"  Output: {result.output_path}")
    print(f"  Size: {result.file_size_bytes / (1024**2):.1f} MB")


def cmd_export_model(args):
    from ..trainer.inference import InferenceEngine
    from ..trainer.exporter import ModelExporter, ModelExportConfig
    from ..trainer.quantization import Quantizer, QuantizationConfig
    from ..trainer.merger import LoRAMerger, MergerConfig
    from ..trainer.gguf import GGUFFactory, GGUFConfig
    from ..trainer.model_card import ModelCardGenerator, ModelCardConfig

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    exporter = ModelExporter(ModelExportConfig(output_dir=output_dir))
    merger = LoRAMerger(MergerConfig(output_dir=os.path.join(output_dir, "merged")))
    quantizer = Quantizer(QuantizationConfig(output_dir=os.path.join(output_dir, "quantized")))
    gguf = GGUFFactory(GGUFConfig(output_dir=os.path.join(output_dir, "gguf")))
    card = ModelCardGenerator(ModelCardConfig(output_dir=os.path.join(output_dir, "model_card")))

    merge_result = merger.merge(model, tokenizer)
    quant_result = quantizer.quantize(model, tokenizer)
    gguf_result = gguf.convert(model, tokenizer)
    card.generate_default()
    card.save()

    result = exporter.export(
        merged_model=model,
        tokenizer=tokenizer,
        gguf_path=gguf_result.output_path,
    )

    print(f"Model Export complete!")
    print(f"  Output: {output_dir}")
    for key, path in result.exported_paths.items():
        print(f"  {key}: {path}")
    print(f"  Total size: {result.total_size_bytes / (1024**2):.1f} MB")


def cmd_inference(args):
    from ..trainer.inference import InferenceEngine
    import torch

    engine = InferenceEngine()
    model, tokenizer = engine.load_from_checkpoint(os.path.abspath(args.model_path))

    if args.benchmark_latency:
        prompts = [
            "Generate a CloudSlang workflow for EC2 deployment",
            "Convert this workflow to Camunda BPMN",
            "Analyze this workflow for security issues",
        ]
        result = engine.benchmark_latency(prompts)
        print(f"Latency Benchmark:")
        print(f"  Avg: {result['avg_latency_ms']:.1f}ms")
        print(f"  Tokens/s: {result['tokens_per_second']:.1f}")
        return

    if args.interactive:
        print("Interactive mode. Type 'exit' to quit.")
        while True:
            prompt = input("\n>> ")
            if prompt.lower() in ("exit", "quit"):
                break
            result = engine.generate(prompt, max_new_tokens=args.max_tokens, temperature=args.temperature)
            print(f"\n{result.text}")
            print(f"\n[Tokens: {result.num_tokens}, {result.tokens_per_second:.1f} tok/s]")
        return

    if args.chat:
        messages = [{"role": "user", "content": args.prompt or "Hello"}]
        result = engine.chat(messages, max_new_tokens=args.max_tokens, temperature=args.temperature)
        print(result.text)
        return

    if args.instruction:
        result = engine.instruction(args.prompt or "Perform a deployment", max_new_tokens=args.max_tokens, temperature=args.temperature)
        print(result.text)
        return

    if args.prompt:
        result = engine.generate(args.prompt, max_new_tokens=args.max_tokens, temperature=args.temperature)
        print(f"Prompt: {args.prompt}")
        print(f"Response: {result.text}")
        print(f"[Tokens: {result.num_tokens}, {result.tokens_per_second:.1f} tok/s]")
    else:
        print("No prompt provided. Use --interactive for interactive mode.")


def cmd_model_card(args):
    from ..trainer.model_card import ModelCardGenerator, ModelCardConfig

    config = ModelCardConfig(
        model_name=args.name,
        base_model=args.base_model,
        output_dir=os.path.abspath(args.output),
    )
    generator = ModelCardGenerator(config)
    card = generator.generate_default()
    if args.description:
        card.description = args.description
    generator.save()

    print(f"Model card generated:")
    print(f"  Name: {args.name}")
    print(f"  Base: {args.base_model}")
    print(f"  Output: {os.path.abspath(args.output)}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return
    commands = {
        "generate": cmd_generate, "validate": cmd_validate, "export": cmd_export,
        "stats": cmd_stats, "preview": cmd_preview, "visualize": cmd_visualize,
        "benchmark": cmd_benchmark, "replay": cmd_replay, "sample": cmd_sample,
        "build-sft": cmd_build_sft, "build-benchmark": cmd_build_benchmark,
        "package": cmd_package, "curriculum": cmd_curriculum, "quality": cmd_quality,
        "deduplicate": cmd_deduplicate, "balance": cmd_balance,
        "ingest": cmd_ingest, "corpus": cmd_corpus, "crawl": cmd_crawl,
        "resume": cmd_resume, "checkpoint": cmd_checkpoint,
        "clean": cmd_clean, "storage": cmd_storage, "analyze": cmd_analyze,
        "extract-knowledge": cmd_extract_knowledge, "extract-api": cmd_extract_api,
        "extract-patterns": cmd_extract_patterns, "extract-errors": cmd_extract_errors,
        "build-ontology": cmd_build_ontology,
        "build-production": cmd_build_production, "resume-production": cmd_resume_production,
        "verify-production": cmd_verify_production, "report-production": cmd_report_production,
        "tokenize": cmd_tokenize, "split": cmd_split,
        "production-package": cmd_production_package,
        "train": cmd_train, "resume-training": cmd_resume_training,
        "evaluate-model": cmd_evaluate_model, "benchmark-model": cmd_benchmark_model,
        "merge-lora": cmd_merge_lora, "export-gguf": cmd_export_gguf,
        "export-model": cmd_export_model, "inference": cmd_inference,
        "model-card": cmd_model_card,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
