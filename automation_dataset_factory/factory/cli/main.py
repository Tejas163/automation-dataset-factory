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
    p = argparse.ArgumentParser(prog="adf", description="Automation Dataset Factory — Enterprise-grade synthetic dataset generation and LLM training framework.\nSupports 7 backend platforms, 17 automation domains, 20+ dataset types, and 7 enterprise dataset builders.\nIncludes corpus ingestion, knowledge extraction, production training pipelines, experiment tracking, and automated evaluation flywheel.")
    sp = p.add_subparsers(dest="command")

    # Existing commands
    gen = sp.add_parser("generate", help="Generate synthetic workflow dataset (V12)",
        description="Generate synthetic workflow dataset using the V12 synthesis engine. "
        "Creates workflow DAGs via planning, template instantiation, and mutation strategies. "
        "Supports 7 backends and 17 automation domains with configurable complexity.",
        epilog="Example: adf generate -n 10000 -o dataset.jsonl --domains cloud_compute devops_pipeline\nIntroduced in V12")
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

    val = sp.add_parser("validate", help="Validate workflow dataset records",
        description="Validate workflow structures in a dataset file against the IR schema. "
        "Checks node connectivity, edge types, metadata completeness, and structural integrity. "
        "Reports per-record pass/fail with error details.",
        epilog="Example: adf validate dataset.jsonl\nIntroduced in V12")
    val.add_argument("input", type=str)

    exp = sp.add_parser("export", help="Export dataset between formats",
        description="Convert a dataset between supported output formats. "
        "Reads JSONL input and writes to jsonl, parquet, csv, or sqlite. "
        "Preserves all metadata, nodes, and edges during conversion.",
        epilog="Example: adf export dataset.jsonl -o dataset.parquet -f parquet\nIntroduced in V12")
    exp.add_argument("input", type=str)
    exp.add_argument("-o", "--output", type=str, required=True)
    exp.add_argument("-f", "--format", type=str, default="parquet", choices=["jsonl", "parquet", "csv", "sqlite"])

    stats = sp.add_parser("stats", help="Show dataset statistics",
        description="Compute and display dataset statistics including distribution "
        "by domain, task family, difficulty, quality score, and record lengths. "
        "Supports both workflow and SFT dataset formats.",
        epilog="Example: adf stats dataset.jsonl\nIntroduced in V12")
    stats.add_argument("input", type=str)
    stats.add_argument("--knowledge", action="store_true", help="Show knowledge-specific stats")

    preview = sp.add_parser("preview", help="Preview a single workflow record",
        description="Render a single workflow from the dataset in human-readable form. "
        "Supports text, Mermaid.js, and Graphviz output formats. "
        "Useful for quick inspection during development.",
        epilog="Example: adf preview dataset.jsonl --format mermaid\nIntroduced in V12")
    preview.add_argument("input", type=str)
    preview.add_argument("--format", type=str, default="text", choices=["text", "mermaid", "graphviz"])

    viz = sp.add_parser("visualize", help="Generate workflow visualization",
        description="Generate a Mermaid.js diagram of a single workflow and write it to a file. "
        "Outputs the rendered graph as a Mermaid flowchart definition. "
        "Use with mermaid-cli or markdown renderers for image generation.",
        epilog="Example: adf visualize dataset.jsonl -o workflow.mmd\nIntroduced in V12")
    viz.add_argument("input", type=str)
    viz.add_argument("-o", "--output", type=str)

    bench = sp.add_parser("benchmark", help="Benchmark generation speed (V12)",
        description="Measure the V12 synthesis engine throughput in workflows per second. "
        "Uses template-only strategy for consistent, repeatable benchmarks. "
        "Reports total workflows generated and elapsed wall-clock time.",
        epilog="Example: adf benchmark -n 10000\nIntroduced in V12")
    bench.add_argument("-n", "--num", type=int, default=1000)
    bench.add_argument("-s", "--seed", type=int, default=42)

    replay = sp.add_parser("replay", help="Manage replay engine records",
        description="Record, export, or load replay engine operations. "
        "Captures generation and validation events for debugging and analysis. "
        "Useful for auditing dataset creation pipelines.",
        epilog="Example: adf replay export\nIntroduced in V12")
    replay.add_argument("action", type=str, choices=["record", "export", "load"])

    sample = sp.add_parser("sample", help="Generate a small sample dataset",
        description="Generate a small sample workflow dataset for testing and development. "
        "Uses the V12 synthesis engine with configurable strategy and record count. "
        "Ideal for pipeline testing before full-scale generation.",
        epilog="Example: adf sample -n 100 -o sample.jsonl --strategy template_only\nIntroduced in V12")
    sample.add_argument("-n", "--num", type=int, default=10)
    sample.add_argument("-o", "--output", type=str, default="sample.jsonl")
    sample.add_argument("--strategy", type=str, default="balanced")

    # ========== V13 Production Dataset Pipeline Commands ==========


    bbench = sp.add_parser("build-benchmark", help="Build held-out benchmark datasets (V13)",
        description="Generate held-out benchmark datasets for model evaluation across 8 task types. "
        "Each benchmark tests a specific capability: planning, repair, translation, optimization, "
        "execution prediction, failure analysis, tool selection, and graph reasoning.",
        epilog="Example: adf build-benchmark -n 500 -o benchmarks --benchmarks planning repair\nIntroduced in V13")
    bbench.add_argument("-n", "--num-workflows", type=int, default=100)
    bbench.add_argument("-o", "--output-dir", type=str, default="benchmarks")
    bbench.add_argument("-s", "--seed", type=int, default=42)
    bbench.add_argument("--domains", type=str, nargs="+")
    bbench.add_argument("--benchmarks", type=str, nargs="+", default=["planning", "repair", "translation", "optimization", "execution", "failure", "tool_selection", "graph_reasoning"], choices=["planning", "repair", "translation", "optimization", "execution", "failure", "tool_selection", "graph_reasoning", "all"])

    pkg = sp.add_parser("package", help="Package SFT dataset into multiple formats (V13)",
        description="Package an SFT dataset into one or more output formats simultaneously. "
        "Supports jsonl, parquet, sqlite, duckdb, arrow, and huggingface. "
        "Optionally split records by backend, task family, difficulty, or domain.",
        epilog="Example: adf package dataset.jsonl -o packaged --formats jsonl parquet --split-by domain\nIntroduced in V13")
    pkg.add_argument("input", type=str, help="Input SFT JSONL file")
    pkg.add_argument("-o", "--output-dir", type=str, default="packaged", help="Output directory")
    pkg.add_argument("--formats", type=str, nargs="+", default=["jsonl", "parquet", "sqlite", "duckdb", "arrow"], choices=["jsonl", "parquet", "sqlite", "duckdb", "arrow", "hf", "huggingface"])
    pkg.add_argument("--split-by", type=str, choices=["backend", "task_family", "difficulty", "domain"], help="Split dataset into per-class files")

    cur = sp.add_parser("curriculum", help="Assign curriculum levels to SFT records (V13)",
        description="Assign curriculum difficulty levels (BEGINNER to EXPERT) to each SFT record. "
        "Uses instruction complexity, output length, and task family heuristics. "
        "Optionally filter output to a single difficulty level.",
        epilog="Example: adf curriculum dataset.jsonl -o curriculum.jsonl --level ADVANCED\nIntroduced in V13")
    cur.add_argument("input", type=str, help="Input SFT JSONL file")
    cur.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    cur.add_argument("--level", type=str, choices=["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"], help="Filter to single level")

    qual = sp.add_parser("quality", help="Score and filter SFT records by quality (V13)",
        description="Score each SFT record for quality and filter below a configurable threshold. "
        "Evaluates instruction clarity, output completeness, and structural validity. "
        "Filters records with instruction length outside the configured range.",
        epilog="Example: adf quality dataset.jsonl -o filtered.jsonl --threshold 0.5\nIntroduced in V13")
    qual.add_argument("input", type=str, help="Input SFT JSONL file")
    qual.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    qual.add_argument("--threshold", type=float, default=0.3, help="Quality threshold (0-1)")
    qual.add_argument("--min-instruction-len", type=int, default=10)
    qual.add_argument("--max-instruction-len", type=int, default=2048)

    dedup = sp.add_parser("deduplicate", help="Deduplicate SFT records (V13)",
        description="Remove duplicate SFT records by comparing instruction prefix, output prefix, and task. "
        "Uses a fast signature-based deduplication strategy that preserves the first occurrence. "
        "Reports counts of kept and removed records.",
        epilog="Example: adf deduplicate dataset.jsonl -o deduped.jsonl\nIntroduced in V13")
    dedup.add_argument("input", type=str, help="Input SFT JSONL file")
    dedup.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")

    bal = sp.add_parser("balance", help="Balance SFT dataset across dimensions (V13)",
        description="Balance the SFT dataset across one or more categorical dimensions. "
        "Uses oversampling and undersampling to achieve even class distributions. "
        "Optionally set a target number of records per class.",
        epilog="Example: adf balance dataset.jsonl -o balanced.jsonl --dimensions domain difficulty\nIntroduced in V13")
    bal.add_argument("input", type=str, help="Input SFT JSONL file")
    bal.add_argument("-o", "--output", type=str, required=True, help="Output SFT JSONL path")
    bal.add_argument("--dimensions", type=str, nargs="+", default=["domain", "difficulty", "task_family"])
    bal.add_argument("--target-per-class", type=int, default=0)

    # ========== V14 Streaming Corpus Builder Commands ==========

    ing = sp.add_parser("ingest", help="Ingest repositories into SFT corpus (V14)",
        description="Streaming corpus ingestion from repository URLs, local paths, or ZIP files. "
        "Clones, analyzes, and extracts SFT records from automation repositories in parallel. "
        "Supports checkpointing, workspace management, and configurable quality filtering.",
        epilog="Example: adf ingest https://github.com/user/repo.git -o corpus.jsonl -w 8\nIntroduced in V14")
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

    corp = sp.add_parser("corpus", help="Process repository list into SFT corpus (V14)",
        description="Process a text file containing repository URLs (one per line) into an SFT corpus. "
        "Reads the list file, clones each repo, extracts workflows, and writes SFT records. "
        "Supports checkpoint resume and configurable parallel workers.",
        epilog="Example: adf corpus repos.txt -o corpus.jsonl -w 4\nIntroduced in V14")
    corp.add_argument("list", type=str, help="File containing repository URLs (one per line)")
    corp.add_argument("-o", "--output", type=str, default="datasets/corpus_sft.jsonl", help="Output SFT JSONL path")
    corp.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")
    corp.add_argument("--config", type=str, help="Corpus config YAML path")
    corp.add_argument("--resume", action="store_true", help="Resume from last checkpoint")

    crawl = sp.add_parser("crawl", help="Crawl single repo to generate SFT records (V14)",
        description="Crawl a single repository URL, local path, or ZIP archive and generate SFT records. "
        "Prints to stdout by default, or writes to file with --output. "
        "Useful for quick inspection of a single repository before full ingestion.",
        epilog="Example: adf crawl https://github.com/user/repo.git -o records.jsonl --max-records 100\nIntroduced in V14")
    crawl.add_argument("url", type=str, help="Repository URL or local path")
    crawl.add_argument("--source", type=str, default="git", choices=["git", "local", "zip"], help="Repository source type")
    crawl.add_argument("-o", "--output", type=str, default="", help="Output SFT JSONL path (prints to stdout if not set)")
    crawl.add_argument("--max-records", type=int, default=50, help="Maximum records to generate")
    crawl.add_argument("--quality-threshold", type=float, default=0.3)

    res = sp.add_parser("resume", help="Resume interrupted corpus ingestion (V14)",
        description="Resume a previously interrupted corpus ingestion from its checkpoint. "
        "Skips already-processed repositories and continues from where it left off. "
        "Requires the same checkpoint path used in the original ingest command.",
        epilog="Example: adf resume repos.txt -o corpus.jsonl --checkpoint checkpoints/corpus\nIntroduced in V14")
    res.add_argument("sources", type=str, nargs="+", help="Repository URLs or list files")
    res.add_argument("-o", "--output", type=str, default="datasets/corpus_sft.jsonl", help="Output SFT JSONL path")
    res.add_argument("--checkpoint", type=str, default="checkpoints/corpus", help="Checkpoint path")
    res.add_argument("--config", type=str, help="Corpus config YAML path")
    res.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel workers")

    chk = sp.add_parser("checkpoint", help="View or manage corpus checkpoints (V14)",
        description="View, clear, or prune corpus ingestion checkpoints. "
        "Use 'show' to inspect current checkpoint state including processed URLs. "
        "Use 'clear' to reset or 'prune' to trim historical checkpoint data.",
        epilog="Example: adf checkpoint show --checkpoint checkpoints/corpus\nIntroduced in V14")
    chk.add_argument("action", type=str, nargs="?", default="show", choices=["show", "clear", "prune"])
    chk.add_argument("--checkpoint", type=str, default="checkpoints/corpus", help="Checkpoint path")
    chk.add_argument("--keep", type=int, default=5, help="Number of checkpoints to keep when pruning")

    cln = sp.add_parser("clean", help="Clean workspace and temporary files (V14)",
        description="Remove cloned repositories and temporary files from the corpus workspace. "
        "By default cleans only tracked repos; use --all for full workspace cleanup. "
        "Helps reclaim disk space after corpus ingestion.",
        epilog="Example: adf clean --workspace workspace/corpus --all\nIntroduced in V14")
    cln.add_argument("--workspace", type=str, default="workspace/corpus", help="Workspace directory to clean")
    cln.add_argument("--all", action="store_true", help="Clean entire workspace (not just current repos)")

    sto = sp.add_parser("storage", help="Show corpus workspace storage stats (V14)",
        description="Display disk usage statistics for the corpus workspace directory. "
        "Reports total, used, free, workspace, and cache sizes in GB. "
        "Use --verbose for detailed limit information.",
        epilog="Example: adf storage --workspace workspace/corpus --verbose\nIntroduced in V14")
    sto.add_argument("--workspace", type=str, default="workspace/corpus", help="Workspace directory")
    sto.add_argument("--verbose", action="store_true", help="Show detailed storage info")

    ana = sp.add_parser("analyze", help="Analyze repository for automation tech (V14)",
        description="Scan a repository directory and detect automation technologies, file types, "
        "languages, and potential workflow files. Reports confidence scores for each detected "
        "technology. Useful for pre-ingestion assessment.",
        epilog="Example: adf analyze /path/to/repo --verbose\nIntroduced in V14")
    ana.add_argument("path", type=str, help="Path to repository")
    ana.add_argument("--technologies", type=str, nargs="+", help="Technologies to check for")
    ana.add_argument("--verbose", action="store_true", help="Show detailed analysis")

    # ========== V15 Enterprise Knowledge Extraction Commands ==========

    kex = sp.add_parser("extract-knowledge", help="Extract all knowledge types from a repo (V15)",
        description="Extract all knowledge types from a repository into SFT-format records. "
        "Covers API definitions, automation patterns, error handling, configs, docs, and examples. "
        "Each knowledge type can be selectively enabled or disabled via --no-* flags.",
        epilog="Example: adf extract-knowledge /path/to/repo -o knowledge.jsonl --max-apis 100\nIntroduced in V15")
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

    kapi = sp.add_parser("extract-api", help="Extract API calls and SDK usage (V15)",
        description="Extract API call patterns and SDK usage examples from a repository. "
        "Generates SFT records showing how automation APIs are invoked in practice. "
        "Also creates comparison records for alternative API approaches.",
        epilog="Example: adf extract-api /path/to/repo -o api_sft.jsonl\nIntroduced in V15")
    kapi.add_argument("path", type=str, help="Path to repository")
    kapi.add_argument("-o", "--output", type=str, default="api_sft.jsonl", help="Output SFT JSONL path")

    kpat = sp.add_parser("extract-patterns", help="Extract automation patterns from repo (V15)",
        description="Extract recurring automation design patterns and idioms from repository code. "
        "Identifies common workflow structures, error handling patterns, and best practices. "
        "Outputs SFT-format records suitable for model training.",
        epilog="Example: adf extract-patterns /path/to/repo -o patterns_sft.jsonl\nIntroduced in V15")
    kpat.add_argument("path", type=str, help="Path to repository")
    kpat.add_argument("-o", "--output", type=str, default="patterns_sft.jsonl", help="Output SFT JSONL path")

    kerr = sp.add_parser("extract-errors", help="Extract errors, exceptions, repairs (V15)",
        description="Extract error handling patterns, exception types, and repair actions from code. "
        "Generates SFT records mapping error conditions to recovery strategies. "
        "Valuable for training models on debugging and error remediation.",
        epilog="Example: adf extract-errors /path/to/repo -o errors_sft.jsonl\nIntroduced in V15")
    kerr.add_argument("path", type=str, help="Path to repository")
    kerr.add_argument("-o", "--output", type=str, default="errors_sft.jsonl", help="Output SFT JSONL path")

    bont = sp.add_parser("build-ontology", help="Build enterprise ontology from repo (V15)",
        description="Build a structured enterprise ontology from the repository's automation domain. "
        "Extracts entity types, relationships, and hierarchical classifications. "
        "Outputs in YAML or JSON format for downstream integration.",
        epilog="Example: adf build-ontology /path/to/repo -o ontology.yaml --format yaml\nIntroduced in V15")
    bont.add_argument("path", type=str, help="Path to repository")
    bont.add_argument("-o", "--output", type=str, default="ontology.yaml", help="Output ontology file path")
    bont.add_argument("--format", type=str, default="yaml", choices=["yaml", "json"], help="Output format")

    # ========== V16 Production Dataset Builder Commands ==========

    bp = sp.add_parser("build-production", help="Build production dataset from manifest (V16)",
        description="Build a complete production-ready dataset from a manifest of repository sources. "
        "Handles cloning, SFT extraction, quality filtering, deduplication, curriculum assignment, "
        "balancing, train/val/test splitting, and sharded export in a single pipeline.",
        epilog="Example: adf build-production manifest.yaml -o dataset --max-repos 50\nIntroduced in V16")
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

    rp = sp.add_parser("resume-production", help="Resume interrupted production build (V16)",
        description="Resume a failed or interrupted production dataset build from its checkpoint. "
        "Continues processing repositories that were not yet completed. "
        "Preserves all previously generated shards and statistics.",
        epilog="Example: adf resume-production manifest.yaml -o dataset --checkpoint checkpoints/production\nIntroduced in V16")
    rp.add_argument("manifest", type=str, help="Manifest YAML/JSON/TXT file")
    rp.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    rp.add_argument("--checkpoint", type=str, default="checkpoints/production", help="Checkpoint path")
    rp.add_argument("--workspace", type=str, default="workspace/production", help="Workspace directory")
    rp.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    vp = sp.add_parser("verify-production", help="Verify production dataset shards (V16)",
        description="Verify the integrity of all output shards in a production dataset directory. "
        "Checks that each shard file is valid, non-empty, and contains properly formatted records. "
        "Reports any corrupted or malformed shards.",
        epilog="Example: adf verify-production dataset\nIntroduced in V16")
    vp.add_argument("dataset_dir", type=str, nargs="?", default="dataset", help="Dataset directory")

    rpt = sp.add_parser("report-production", help="Generate production dataset report (V16)",
        description="Generate a comprehensive HTML report of the production dataset build. "
        "Includes record counts per shard, domain distribution, quality scores, and "
        "pipeline statistics aggregated from intermediate and checkpoint data.",
        epilog="Example: adf report-production dataset\nIntroduced in V16")
    rpt.add_argument("dataset_dir", type=str, nargs="?", default="dataset", help="Dataset directory")
    rpt.add_argument("--intermediate", type=str, default="dataset/intermediate.jsonl", help="Intermediate file path")
    rpt.add_argument("--checkpoint", type=str, default="checkpoints/production", help="Checkpoint path")

    tk = sp.add_parser("tokenize", help="Tokenize and count tokens for dataset (V16)",
        description="Tokenize a dataset and compute token statistics for training planning. "
        "Estimates total token count, average tokens per record, and per-split counts. "
        "Useful for determining model context window requirements and training costs.",
        epilog="Example: adf tokenize dataset/train.jsonl -o token_stats.json\nIntroduced in V16")
    tk.add_argument("input", type=str, help="Input JSONL or dataset directory")
    tk.add_argument("-o", "--output", type=str, default="", help="Output path for token stats JSON")

    sp_parser = sp.add_parser("split", help="Create train/validation/test splits (V16)",
        description="Split a dataset into train, validation, and test sets with configurable ratios. "
        "Supports stratified splitting and sharded output for large datasets. "
        "Outputs each split as separate sharded files in the output directory.",
        epilog="Example: adf split dataset.jsonl -o splits --train-ratio 0.8 --val-ratio 0.1\nIntroduced in V16")
    sp_parser.add_argument("input", type=str, help="Input JSONL file")
    sp_parser.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    sp_parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio")
    sp_parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    sp_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    sp_parser.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    pkg = sp.add_parser("production-package", help="Package dataset into sharded formats (V16)",
        description="Package a large dataset into sharded multi-format files for production training. "
        "Splits records into fixed-size shards and exports in jsonl and/or parquet. "
        "Designed for datasets that exceed single-file memory limits.",
        epilog="Example: adf production-package dataset.jsonl -o sharded --shard-size 5000\nIntroduced in V16")
    pkg.add_argument("input", type=str, help="Input JSONL file")
    pkg.add_argument("-o", "--output-dir", type=str, default="dataset", help="Output directory")
    pkg.add_argument("--formats", type=str, nargs="+", default=["jsonl", "parquet"], choices=["jsonl", "parquet"], help="Output formats")
    pkg.add_argument("--shard-size", type=int, default=10000, help="Records per shard")

    # ========== V18 Production Training Orchestrator Commands ==========

    tr = sp.add_parser("train", help="Run full training pipeline (V18)",
        description="Run the complete training pipeline with LoRA, curriculum learning, evaluation, "
        "benchmarking, and GGUF export. Supports Qwen, Llama, Mistral, Phi, and Gemma architectures "
        "with hardware-specific profiles for optimal performance.",
        epilog="Example: adf train --dataset-dir dataset -o output --model unsloth/Qwen2.5-7B-bnb-4bit --epochs 3\nIntroduced in V18")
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

    rt = sp.add_parser("resume-training", help="Resume interrupted training (V18)",
        description="Resume a training run that was interrupted from its latest checkpoint. "
        "Restores model weights, optimizer state, and training step count. "
        "Requires the same checkpoint directory used in the original training run.",
        epilog="Example: adf resume-training --checkpoint-dir checkpoints/trainer -o output\nIntroduced in V18")
    rt.add_argument("--checkpoint-dir", type=str, default="checkpoints/trainer", help="Checkpoint directory")
    rt.add_argument("-o", "--output-dir", type=str, default="output", help="Output directory")
    rt.add_argument("--dataset-dir", type=str, default="dataset", help="Dataset directory")
    rt.add_argument("--model", type=str, default="unsloth/Qwen2.5-7B-bnb-4bit", help="Model name or path")

    ev = sp.add_parser("evaluate-model", help="Evaluate a trained model (V18)",
        description="Evaluate a trained model checkpoint against an evaluation dataset. "
        "Computes accuracy, F1, and task-specific metrics. "
        "Outputs detailed per-record results and aggregate scores.",
        epilog="Example: adf evaluate-model output/final --dataset eval.jsonl -o evaluation\nIntroduced in V18")
    ev.add_argument("model_path", type=str, help="Path to model checkpoint")
    ev.add_argument("--dataset", type=str, default="", help="Evaluation dataset path")
    ev.add_argument("-o", "--output", type=str, default="evaluation", help="Output directory")

    bm = sp.add_parser("benchmark-model", help="Run benchmarks on trained model (V18)",
        description="Run the trained model against held-out benchmark datasets. "
        "Evaluates planning, repair, translation, and other automation capabilities. "
        "Reports pass rates and per-task performance metrics.",
        epilog="Example: adf benchmark-model output/final -o benchmark --samples 25\nIntroduced in V18")
    bm.add_argument("model_path", type=str, help="Path to model checkpoint")
    bm.add_argument("-o", "--output", type=str, default="benchmark", help="Output directory")
    bm.add_argument("--samples", type=int, default=10, help="Samples per task")

    ml = sp.add_parser("merge-lora", help="Merge LoRA adapters into base model (V18)",
        description="Merge trained LoRA adapter weights into the base model for inference. "
        "Produces a single merged checkpoint compatible with standard inference frameworks. "
        "Optionally use half precision to reduce model size.",
        epilog="Example: adf merge-lora output/lora -o merged --half\nIntroduced in V18")
    ml.add_argument("model_path", type=str, help="Path to model with LoRA adapters")
    ml.add_argument("-o", "--output", type=str, default="merged", help="Output directory")
    ml.add_argument("--half", action="store_true", help="Use half precision")

    eg = sp.add_parser("export-gguf", help="Export model to GGUF format (V18)",
        description="Export a trained model to GGUF format for inference with llama.cpp and Ollama. "
        "Supports multiple quantization levels: q4_k_m, q5_k_m, q6_k, and q8_0. "
        "GGUF export enables efficient CPU and GPU inference on edge devices.",
        epilog="Example: adf export-gguf output/final -o gguf --quant q4_k_m\nIntroduced in V18")
    eg.add_argument("model_path", type=str, help="Path to model")
    eg.add_argument("-o", "--output", type=str, default="gguf", help="Output directory")
    eg.add_argument("--quant", type=str, default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q6_k", "q8_0"], help="Quantization method")

    exm = sp.add_parser("export-model", help="Export model with all artifacts (V18)",
        description="Export a trained model together with its tokenizer, config, and training metadata. "
        "Creates a self-contained model directory ready for distribution or deployment. "
        "Preserves all artifacts needed for reproducible inference.",
        epilog="Example: adf export-model output/final -o export --tokenizer output/tokenizer\nIntroduced in V18")
    exm.add_argument("model_path", type=str, help="Path to model")
    exm.add_argument("-o", "--output", type=str, default="export", help="Output directory")
    exm.add_argument("--tokenizer", type=str, default="", help="Tokenizer path")
    exm.add_argument("--configs", type=str, default="", help="Training configs directory")

    inf = sp.add_parser("inference", help="Run inference with trained model (V18)",
        description="Run inference with a trained model in prompt, chat, or instruction mode. "
        "Supports interactive sessions and latency benchmarking. "
        "Configurable max tokens, temperature, and sampling parameters.",
        epilog="Example: adf inference output/final \"Write a workflow for cloud deployment\" --max-tokens 1024\nIntroduced in V18")
    inf.add_argument("model_path", type=str, help="Path to model checkpoint")
    inf.add_argument("prompt", type=str, nargs="?", default="", help="Input prompt")
    inf.add_argument("--max-tokens", type=int, default=512, help="Maximum new tokens")
    inf.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    inf.add_argument("--chat", action="store_true", help="Chat mode")
    inf.add_argument("--instruction", action="store_true", help="Instruction mode")
    inf.add_argument("--benchmark-latency", action="store_true", help="Benchmark latency")
    inf.add_argument("--interactive", action="store_true", help="Interactive mode")

    mc = sp.add_parser("model-card", help="Generate model card documentation (V18)",
        description="Generate a model card with training metadata, evaluation results, and usage guide. "
        "Documents base model, dataset, hyperparameters, and performance metrics. "
        "Outputs a structured markdown file suitable for Hugging Face Hub.",
        epilog="Example: adf model-card -o model_card --name automation-slm --base-model unsloth/Qwen2.5-7B-bnb-4bit\nIntroduced in V18")
    mc.add_argument("-o", "--output", type=str, default="model_card", help="Output directory")
    mc.add_argument("--name", type=str, default="automation-slm", help="Model name")
    mc.add_argument("--base-model", type=str, default="unsloth/Qwen2.5-7B-bnb-4bit", help="Base model")
    mc.add_argument("--description", type=str, default="", help="Model description")

    # ========== V19 Automated Evaluation & Data Flywheel Commands ==========

    ev19 = sp.add_parser("evaluate", help="Run model evaluation across all backends (V19)",
        description="Run comprehensive model evaluation against automation backend datasets. "
        "Tests across multiple backends with configurable batch size and caching. "
        "Generates detailed per-backend performance reports with error analysis.",
        epilog="Example: adf evaluate --model-path output/final --dataset eval.jsonl -o evaluation_v19 --backends cloud_compute devops_pipeline\nIntroduced in V19")
    ev19.add_argument("--model-path", type=str, default="", help="Path to model checkpoint")
    ev19.add_argument("--dataset", type=str, default="", help="Evaluation dataset JSONL path")
    ev19.add_argument("-o", "--output", type=str, default="evaluation_v19", help="Output directory")
    ev19.add_argument("--backends", type=str, nargs="+", default=[], help="Backends to evaluate")
    ev19.add_argument("--batch-size", type=int, default=32, help="Batch size")
    ev19.add_argument("--max-samples", type=int, default=0, help="Max samples (0=all)")
    ev19.add_argument("--resume", type=str, default="", help="Resume checkpoint path")
    ev19.add_argument("--no-cache", action="store_true", help="Disable caching")

    ae = sp.add_parser("analyze-errors", help="Error analysis on evaluation results (V19)",
        description="Analyze evaluation results to identify systematic error patterns. "
        "Categorizes failures by error type, backend, and task family. "
        "Outputs severity-ranked error reports with example records.",
        epilog="Example: adf analyze-errors evaluation_v19/results.json -o error_analysis --threshold 0.05\nIntroduced in V19")
    ae.add_argument("input", type=str, help="Input evaluation results JSON or JSONL")
    ae.add_argument("-o", "--output", type=str, default="error_analysis", help="Output directory")
    ae.add_argument("--threshold", type=float, default=0.05, help="Severity threshold")
    ae.add_argument("--max-examples", type=int, default=10, help="Max examples per category")

    he = sp.add_parser("hard-examples", help="Hard example mining from eval results (V19)",
        description="Mine hard examples from evaluation results where the model performs poorly. "
        "Identifies low-confidence predictions for targeted data augmentation. "
        "Outputs categorized hard examples for the data flywheel pipeline.",
        epilog="Example: adf hard-examples evaluation_v19/results.json -o hard_examples --max-per-type 50\nIntroduced in V19")
    he.add_argument("input", type=str, help="Input evaluation results JSON or JSONL")
    he.add_argument("-o", "--output", type=str, default="hard_examples", help="Output directory")
    he.add_argument("--max-per-type", type=int, default=100, help="Max examples per type")
    he.add_argument("--confidence-threshold", type=float, default=0.3, help="Confidence threshold")

    rg = sp.add_parser("regenerate", help="Targeted data regeneration from errors (V19)",
        description="Regenerate training data targeting specific error patterns identified by analysis. "
        "Uses targeted mutation strategies to create corrective examples. "
        "Designed to close specific capability gaps in the model.",
        epilog="Example: adf regenerate error_analysis/errors.json --dataset train.jsonl -o regenerated\nIntroduced in V19")
    rg.add_argument("input", type=str, help="Input error analysis or evaluation results")
    rg.add_argument("--dataset", type=str, default="", help="Base dataset JSONL for regeneration")
    rg.add_argument("-o", "--output", type=str, default="regenerated", help="Output directory")
    rg.add_argument("--max-per-strategy", type=int, default=50, help="Max samples per strategy")

    fw = sp.add_parser("flywheel", help="Run automated data flywheel pipeline (V19)",
        description="Run the automated data flywheel: evaluate, mine hard examples, regenerate data, "
        "and retrain in a continuous improvement loop. "
        "Converges when improvement falls below the configured threshold.",
        epilog="Example: adf flywheel --model-path output/final --eval-dataset eval.jsonl --train-dataset train.jsonl --max-iterations 5\nIntroduced in V19")
    fw.add_argument("--model-path", type=str, default="", help="Model path")
    fw.add_argument("--eval-dataset", type=str, default="", help="Evaluation dataset JSONL")
    fw.add_argument("--train-dataset", type=str, default="", help="Training dataset JSONL")
    fw.add_argument("-o", "--output", type=str, default="flywheel", help="Output directory")
    fw.add_argument("--max-iterations", type=int, default=5, help="Max flywheel iterations")
    fw.add_argument("--improvement-threshold", type=float, default=0.01, help="Convergence threshold")
    fw.add_argument("--resume", type=str, default="", help="Resume checkpoint path")

    # ========== V20 Production Training Infrastructure Commands ==========

    exp = sp.add_parser("experiment", help="Create or manage experiments (V20)",
        description="Manage training experiments in the experiment tracking database. "
        "Actions: create, show, list, update, archive, restore, delete. "
        "Each experiment tracks runs, metrics, checkpoints, and artifacts.",
        epilog="Example: adf experiment create --name lr-comparison --tags ablation learning-rate\nIntroduced in V20")
    exp.add_argument("action", type=str, nargs="?", default="list", choices=["create", "show", "list", "update", "archive", "restore", "delete"])
    exp.add_argument("--name", type=str, default="", help="Experiment name")
    exp.add_argument("--description", type=str, default="", help="Experiment description")
    exp.add_argument("--tags", type=str, nargs="+", default=[], help="Experiment tags")
    exp.add_argument("--id", type=str, default="", help="Experiment ID")
    exp.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")

    exps = sp.add_parser("experiments", help="List all experiments in the database (V20)",
        description="List all training experiments stored in the experiment database. "
        "Shows experiment names, creation dates, status, and run counts. "
        "Optionally include archived experiments in the listing.",
        epilog="Example: adf experiments --db experiments.db --include-archived\nIntroduced in V20")
    exps.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")
    exps.add_argument("--include-archived", action="store_true", help="Include archived experiments")

    run_p = sp.add_parser("run", help="Manage individual experiment runs (V20)",
        description="Start, stop, and log data for individual training runs within an experiment. "
        "Supports logging metrics, loss, evaluation scores, checkpoints, and artifacts. "
        "Run IDs are auto-generated on start and used for all subsequent operations.",
        epilog="Example: adf run start --experiment-id exp_001 --config config.json\nIntroduced in V20")
    run_p.add_argument("action", type=str, choices=["start", "finish", "show", "list", "log-metric", "log-loss", "log-eval", "log-checkpoint", "log-artifact", "delete"])
    run_p.add_argument("--experiment-id", type=str, default="", help="Experiment ID")
    run_p.add_argument("--run-id", type=str, default="", help="Run ID")
    run_p.add_argument("--status", type=str, default="completed", choices=["completed", "failed", "cancelled"], help="Run status")
    run_p.add_argument("--metric", type=str, default="", help="Metric key=value")
    run_p.add_argument("--loss", type=float, default=0.0, help="Loss value")
    run_p.add_argument("--step", type=int, default=0, help="Step number")
    run_p.add_argument("--path", type=str, default="", help="Artifact or checkpoint path")
    run_p.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")
    run_p.add_argument("--base-model", type=str, default="", help="Base model name")
    run_p.add_argument("--config", type=str, default="", help="Run config JSON file")

    cmpr = sp.add_parser("compare", help="Compare experiment runs side-by-side (V20)",
        description="Compare multiple experiment runs with side-by-side metrics and hyperparameters. "
        "Supports markdown, HTML, JSON, and CSV output formats. "
        "Useful for A/B testing different training configurations.",
        epilog="Example: adf compare run_001 run_002 -o comparison.md --format markdown\nIntroduced in V20")
    cmpr.add_argument("run_ids", type=str, nargs="+", help="Run IDs to compare")
    cmpr.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")
    cmpr.add_argument("-o", "--output", type=str, default="", help="Output path for comparison report")
    cmpr.add_argument("--format", type=str, default="markdown", choices=["markdown", "html", "json", "csv"], help="Output format")

    lb20 = sp.add_parser("leaderboard", help="Model leaderboard with rankings (V20)",
        description="Manage the model leaderboard with automatic rankings by multiple categories. "
        "Actions: show, rankings, add, remove, export, init. "
        "Ranks models by overall score and per-category performance.",
        epilog="Example: adf leaderboard add --model automation-slm-v2 --score 0.89 --category planning\nIntroduced in V20")
    lb20.add_argument("action", type=str, nargs="?", default="show", choices=["show", "rankings", "add", "remove", "export", "init"])
    lb20.add_argument("-i", "--input", type=str, default="leaderboard.json", help="Leaderboard JSON file")
    lb20.add_argument("-o", "--output", type=str, default="leaderboard", help="Output directory")
    lb20.add_argument("--model", type=str, default="", help="Model name for add/remove")
    lb20.add_argument("--score", type=float, default=0.0, help="Overall score")
    lb20.add_argument("--format", type=str, default="html", choices=["html", "md", "csv", "json"], help="Export format")
    lb20.add_argument("--top-k", type=int, default=10, help="Top K entries per ranking")
    lb20.add_argument("--category", type=str, default="best_overall", help="Ranking category")

    models_p = sp.add_parser("models", help="List models in the model zoo (V20)",
        description="List all registered models in the model zoo directory. "
        "Shows model names, base models, tags, and creation dates. "
        "Optionally filter by tag or display aggregate statistics.",
        epilog="Example: adf models --models-dir models --tag production\nIntroduced in V20")
    models_p.add_argument("--models-dir", type=str, default="models", help="Models directory")
    models_p.add_argument("--tag", type=str, default="", help="Filter by tag")
    models_p.add_argument("--stats", action="store_true", help="Show model zoo statistics")

    reg_m = sp.add_parser("register-model", help="Register model in the model zoo (V20)",
        description="Register a trained model in the model zoo with full metadata. "
        "Captures base model, training run, metrics, config, and dataset version. "
        "Optionally exports model artifacts (config, tokenizer) into the zoo.",
        epilog="Example: adf register-model automation-slm-v2 --path output/final --run-id run_001 --tags production v2\nIntroduced in V20")
    reg_m.add_argument("name", type=str, help="Model name")
    reg_m.add_argument("--path", type=str, default="", help="Model source path")
    reg_m.add_argument("--run-id", type=str, default="", help="Associated run ID")
    reg_m.add_argument("--base-model", type=str, default="", help="Base model name")
    reg_m.add_argument("--dataset-version", type=str, default="", help="Dataset version")
    reg_m.add_argument("--description", type=str, default="", help="Model description")
    reg_m.add_argument("--tags", type=str, nargs="+", default=[], help="Model tags")
    reg_m.add_argument("--metrics", type=str, default="", help="Metrics JSON string or file")
    reg_m.add_argument("--config", type=str, default="", help="Training config JSON string or file")
    reg_m.add_argument("--models-dir", type=str, default="models", help="Models directory")
    reg_m.add_argument("--export", action="store_true", help="Export model artifacts to zoo")

    reg_d = sp.add_parser("register-dataset", help="Register dataset in the index (V20)",
        description="Register a dataset in the dataset index database for discoverability. "
        "Optionally stream-scan the file to compute record and token counts. "
        "Maintains a searchable catalog of all available datasets.",
        epilog="Example: adf register-dataset dataset/train.jsonl --db datasets/index.db --scan\nIntroduced in V20")
    reg_d.add_argument("path", type=str, help="Dataset JSONL path")
    reg_d.add_argument("--db", type=str, default="datasets/index.db", help="Dataset index database path")
    reg_d.add_argument("--scan", action="store_true", help="Stream-scan file to compute stats")
    reg_d.add_argument("--record-count", type=int, default=0, help="Record count")
    reg_d.add_argument("--token-count", type=int, default=0, help="Token count")

    arch = sp.add_parser("archive", help="Archive an experiment run (V20)",
        description="Archive an experiment run to remove it from active listings. "
        "Archived runs are preserved but hidden from default queries. "
        "Use the restore command to un-archive a run.",
        epilog="Example: adf archive run_001 --db experiments.db\nIntroduced in V20")
    arch.add_argument("run_id", type=str, help="Run ID to archive")
    arch.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")

    rst = sp.add_parser("restore", help="Restore an archived experiment run (V20)",
        description="Restore a previously archived experiment run to active status. "
        "The run will reappear in experiment and run listings. "
        "Requires the run ID of the archived run.",
        epilog="Example: adf restore run_001 --db experiments.db\nIntroduced in V20")
    rst.add_argument("run_id", type=str, help="Run ID to restore")
    rst.add_argument("--db", type=str, default="experiments.db", help="Experiment database path")

    pub = sp.add_parser("publish", help="Publish model to the model zoo (V20)",
        description="Publish a trained model and its artifacts to the model zoo. "
        "Copies model weights, tokenizer, configs, and metadata to a structured zoo directory. "
        "Registers the model in the zoo index for discovery and leaderboard tracking.",
        epilog="Example: adf publish automation-slm-v2 output/final --tags production --metrics metrics.json\nIntroduced in V20")
    pub.add_argument("name", type=str, help="Model name")
    pub.add_argument("source", type=str, help="Source directory with training output")
    pub.add_argument("--run-id", type=str, default="", help="Associated run ID")
    pub.add_argument("--base-model", type=str, default="", help="Base model name")
    pub.add_argument("--description", type=str, default="", help="Model description")
    pub.add_argument("--tags", type=str, nargs="+", default=[], help="Model tags")
    pub.add_argument("--models-dir", type=str, default="models", help="Models directory")
    pub.add_argument("--metrics", type=str, default="", help="Metrics JSON string or file")

    # ========== V21 Enterprise LLM Dataset Builders ==========

    def _add_build_parser(name, help_text, description_text, epilog_text, default_output):
        bp = sp.add_parser(name, help=help_text, description=description_text, epilog=epilog_text)
        bp.add_argument("-i", "--input", type=str, default="", help="Input workflow JSONL file (generates if empty)")
        bp.add_argument("-n", "--num-workflows", type=int, default=100, help="Number of workflows to generate")
        bp.add_argument("-o", "--output", type=str, default=default_output, help="Output JSONL path")
        bp.add_argument("-s", "--seed", type=int, default=42, help="Random seed")
        bp.add_argument("--quality-threshold", type=float, default=0.5, help="Quality threshold (0-1)")
        bp.add_argument("--curriculum", action="store_true", default=True, help="Enable curriculum learning")
        bp.add_argument("--no-curriculum", action="store_false", dest="curriculum", help="Disable curriculum learning")
        bp.add_argument("--deduplication", action="store_true", default=True, help="Enable deduplication")
        bp.add_argument("--no-dedup", action="store_false", dest="deduplication", help="Disable deduplication")
        bp.add_argument("--balancing", action="store_true", default=False, help="Enable class balancing")
        bp.add_argument("--target-per-class", type=int, default=0, help="Target records per class")
        bp.add_argument("--checkpoint-dir", type=str, default="checkpoints/datasets", help="Checkpoint directory")
        bp.add_argument("--resume", action="store_true", help="Resume from checkpoint")
        bp.add_argument("--max-records", type=int, default=0, help="Max records to emit (0=unlimited)")
        bp.add_argument("--log-interval", type=int, default=1000, help="Log every N records")
        return bp

    _add_build_parser("build-sft", "Build SFT dataset from workflow IR (V21)",
        "Build supervised fine-tuning dataset from workflow intermediate representation. "
        "Converts workflow DAGs into instruction-response pairs for LLM training. "
        "Includes quality filtering, curriculum assignment, and deduplication.",
        "Example: adf build-sft -n 1000 -o sft.jsonl --quality-threshold 0.5\nIntroduced in V21", "sft.jsonl")
    _add_build_parser("build-dpo", "Build DPO preference dataset from workflow IR (V21)",
        "Build Direct Preference Optimization dataset with chosen/rejected workflow pairs. "
        "Generates preferred and dispreferred workflow variants for preference learning. "
        "Uses execution validation and quality scoring to determine preference labels.",
        "Example: adf build-dpo -n 1000 -o dpo.jsonl --curriculum\nIntroduced in V21", "dpo.jsonl")
    _add_build_parser("build-orpo", "Build ORPO preference dataset from workflow IR (V21)",
        "Build Odds Ratio Preference Optimization dataset from workflow IR. "
        "Similar to DPO but uses odds ratio-based preference formulation. "
        "Generates paired preference data with controlled variation strategies.",
        "Example: adf build-orpo -n 1000 -o orpo.jsonl --balancing\nIntroduced in V21", "orpo.jsonl")
    _add_build_parser("build-kto", "Build KTO dataset from workflow IR (V21)",
        "Build Kahneman-Tversky Optimization dataset from workflow IR. "
        "Generates unpaired preference data based on prospect theory. "
        "Each record is labeled as desirable or undesirable independently.",
        "Example: adf build-kto -n 1000 -o kto.jsonl\nIntroduced in V21", "kto.jsonl")
    _add_build_parser("build-grpo", "Build GRPO dataset from workflow IR (V21)",
        "Build Group Relative Policy Optimization dataset with group-based rewards. "
        "Generates workflow groups with relative quality rankings. "
        "Each group contains multiple variants ranked by execution quality.",
        "Example: adf build-grpo -n 500 -o grpo.jsonl --target-per-class 50\nIntroduced in V21", "grpo.jsonl")
    _add_build_parser("build-rlvr", "Build RLVR reasoning dataset from workflow IR (V21)",
        "Build Reinforcement Learning with Verifiable Rewards reasoning dataset. "
        "Generates step-by-step workflow reasoning chains with verifiable correctness. "
        "Each record includes intermediate reasoning steps and final verification.",
        "Example: adf build-rlvr -n 1000 -o rlvr.jsonl\nIntroduced in V21", "rlvr.jsonl")
    _add_build_parser("build-eval", "Build evaluation benchmark dataset from workflow IR (V21)",
        "Build evaluation benchmark dataset from workflow intermediate representation. "
        "Creates held-out evaluation records with ground-truth labels. "
        "Designed for standardized model evaluation across all automation domains.",
        "Example: adf build-eval -n 500 -o eval.jsonl\nIntroduced in V21", "eval.jsonl")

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
    with open(args.input, 'r', encoding='utf-8') as f:
        first_line = None
        for line in f:
            stripped = line.strip()
            if stripped:
                first_line = json.loads(stripped)
                break
    if first_line is None:
        print("Empty file")
        return
    has_instruction = 'instruction' in first_line
    has_nodes = 'nodes' in first_line
    if has_instruction and not has_nodes:
        _cmd_stats_sft(args)
    else:
        _cmd_stats_workflow(args)


def _cmd_stats_workflow(args):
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
    print(f"Workflow Dataset Statistics:")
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


def _cmd_stats_sft(args):
    from ..ir.models import SFTRecord, SFTMetadata
    from ..production.statistics import DatasetStatistics
    stats = DatasetStatistics()
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            md = d.get('metadata', {}) or {}
            record = SFTRecord(
                id=str(d.get('id', '')),
                task=str(d.get('task', '')),
                difficulty=str(d.get('difficulty', 'INTERMEDIATE')),
                domain=str(d.get('domain', '')),
                instruction=str(d.get('instruction', '')),
                input=str(d.get('input', '')),
                output=str(d.get('output', '')),
                metadata=SFTMetadata(
                    backend=md.get('backend', ''),
                    workflow_id=md.get('workflow_id', ''),
                    complexity=float(md.get('complexity', 0.0)),
                    strategy=md.get('strategy', ''),
                    template=md.get('template', ''),
                    curriculum_level=md.get('curriculum_level', ''),
                    quality_score=float(md.get('quality_score', 1.0)),
                    task_family=md.get('task_family', ''),
                    execution_validated=bool(md.get('execution_validated', False)),
                ),
            )
            stats.update(record)
    stats.finalize()
    d = stats.to_dict()
    print("SFT Dataset Statistics:")
    print(f"  Total Records: {d['total_records']}")
    print(f"  Domains: {len(d['domain_distribution'])}")
    print(f"  Task Families: {len(d['task_family_distribution'])}")
    print(f"  Difficulties: {len(d['difficulty_distribution'])}")
    print(f"  Avg Quality Score: {d['avg_quality_score']}")
    print(f"  Avg Instruction Length: {d['avg_instruction_length']:.0f} chars")
    print(f"  Avg Output Length: {d['avg_output_length']:.0f} chars")
    print(f"  Backends: {len(d['backend_distribution'])}")
    print(f"\nDomain Distribution:")
    for domain, count in list(d['domain_distribution'].items())[:10]:
        print(f"    {domain}: {count}")
    print(f"\nTask Family Distribution:")
    for tf, count in list(d['task_family_distribution'].items())[:10]:
        print(f"    {tf}: {count}")
    print(f"\nDifficulty Distribution:")
    for diff, count in d['difficulty_distribution'].items():
        print(f"    {diff}: {count}")
    print(f"\nQuality Distribution:")
    for bucket, count in d['quality_distribution'].items():
        print(f"    {bucket}: {count}")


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

def _build_dataset(args, builder_cls):
    from ..synthesis.engine import SynthesisEngine, SynthesisConfig
    from ..datasets.base import BuilderConfig
    config = BuilderConfig(
        output=args.output,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        quality_threshold=args.quality_threshold,
        curriculum=args.curriculum,
        deduplication=args.deduplication,
        balancing=args.balancing,
        target_per_class=args.target_per_class,
        log_interval=args.log_interval,
        max_records=args.max_records,
    )
    builder = builder_cls(config)
    print(f"Building {builder_cls.__name__} dataset: {args.num_workflows} workflows")
    print(f"  Quality threshold: {args.quality_threshold}")
    print(f"  Curriculum: {args.curriculum}, Dedup: {args.deduplication}, Balance: {args.balancing}")
    print(f"  Checkpoint: {args.checkpoint_dir}, Resume: {args.resume}")
    print(f"  Output: {args.output}")
    print()

    if args.input:
        from ..datasets.streaming import read_jsonl
        from ..ir.models import Workflow
        workflows = []
        for data in read_jsonl(args.input):
            wf = Workflow()
            wf.id = data.get("id", wf.id)
            meta = data.get("metadata", {})
            wf.metadata.name = meta.get("name", "")
            wf.metadata.domain = meta.get("domain", "")
            wf.metadata.backend = meta.get("backend", "")
            wf.metadata.complexity_score = meta.get("complexity_score", 0)
            wf.metadata.description = meta.get("description", "")
            workflows.append(wf)
        wf_gen = (w for w in workflows)
    else:
        syn_config = SynthesisConfig(
            num_workflows=args.num_workflows, seed=args.seed, strategy="balanced",
            output_path=args.output,
        )
        engine = SynthesisEngine(syn_config)
        wf_gen = engine.generate()

    start = time.time()
    count = builder.build_to_file(wf_gen)
    elapsed = time.time() - start
    stats = builder.get_stats()

    print(f"\nBuild complete!")
    print(f"  Records emitted: {stats['emitted']}")
    print(f"  Filtered (quality): {stats['filtered_by_quality']}")
    print(f"  Deduplicated: {stats['deduplicated']}")
    print(f"  Balanced out: {stats['balanced_out']}")
    print(f"  Skipped (curriculum): {stats['skipped_curriculum']}")
    print(f"  Records/second: {count / elapsed:.1f}" if elapsed > 0 else "  Records/second: N/A")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Output: {args.output}")


def cmd_build_sft(args):
    from ..datasets.sft import SFTDatasetBuilder
    _build_dataset(args, SFTDatasetBuilder)


def cmd_build_dpo(args):
    from ..datasets.dpo import DPODatasetBuilder
    _build_dataset(args, DPODatasetBuilder)


def cmd_build_orpo(args):
    from ..datasets.orpo import ORPODatasetBuilder
    _build_dataset(args, ORPODatasetBuilder)


def cmd_build_kto(args):
    from ..datasets.kto import KTODatasetBuilder
    _build_dataset(args, KTODatasetBuilder)


def cmd_build_grpo(args):
    from ..datasets.grpo import GRPODatasetBuilder
    _build_dataset(args, GRPODatasetBuilder)


def cmd_build_rlvr(args):
    from ..datasets.rlvr import RLVRDatasetBuilder
    _build_dataset(args, RLVRDatasetBuilder)


def cmd_build_eval(args):
    from ..datasets.evaluation import EvaluationDatasetBuilder
    _build_dataset(args, EvaluationDatasetBuilder)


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


# ========== V19 Command Implementations ==========

def cmd_evaluate(args):
    from ..evaluation.evaluator import ModelEvaluator, EvaluationConfig, BackendType, EvaluationSample
    config = EvaluationConfig(
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        resume_path=args.resume if args.resume else None,
    )
    evaluator = ModelEvaluator(config)
    samples = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                backend_name = data.get("backend", "planning")
                try:
                    backend = BackendType(backend_name)
                except ValueError:
                    backend = BackendType.PLANNING
                if args.backends and backend.value not in args.backends:
                    continue
                samples.append(EvaluationSample(
                    prompt=data.get("prompt", data.get("instruction", "")),
                    reference=data.get("reference", data.get("output", "")),
                    backend=backend,
                    metadata=data,
                ))
    elif args.model_path:
        print(f"Model path provided: {args.model_path}")
        print("Evaluation without dataset requires --dataset flag")
        return

    if not samples:
        # Generate dummy samples for demonstration
        import random
        backends = list(BackendType) if not args.backends else [BackendType(b) for b in args.backends]
        for i in range(min(100, args.max_samples or 100)):
            backend = random.choice(backends)
            samples.append(EvaluationSample(
                prompt=f"Generate a {backend.value} workflow for task {i}",
                reference=f"workflow_{i}: steps=[task_{i}_1, task_{i}_2]",
                backend=backend,
            ))

    print(f"Evaluating {len(samples)} samples across backends...")
    result = evaluator.evaluate(None, None, samples, predict_fn=lambda p: p)
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "evaluation_result.json"), "w") as f:
        f.write(result.to_json())
    with open(os.path.join(args.output, "evaluation_report.md"), "w") as f:
        f.write(result.to_markdown())
    print(result.summary())
    print(f"Results saved to {args.output}/")


def cmd_analyze_errors(args):
    from ..error_analysis.analyzer import ErrorAnalyzer, AnalysisConfig
    config = AnalysisConfig(
        max_examples_per_category=args.max_examples,
        severity_threshold=args.threshold,
    )
    analyzer = ErrorAnalyzer(config)
    predictions = []
    references = []
    if os.path.exists(args.input):
        with open(args.input, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                predictions.append({"prediction": data.get("prediction", data.get("output", ""))})
                references.append({"reference": data.get("reference", data.get("expected", ""))})

    if not predictions:
        # Generate sample predictions/references for demonstration
        predictions = [{"prediction": "step1"}, {"prediction": "step1\nstep2"}, {"prediction": ""}]
        references = [{"reference": "step1\nstep2"}, {"reference": "step1\nstep2"}, {"reference": "step1"}]

    print(f"Analyzing {len(predictions)} samples...")
    gen = analyzer.analyze(predictions, references)
    result = None
    for progress, current_cat in gen:
        print(f"\r  Progress: {progress:.0%} (current: {current_cat})", end="")
    print()
    result = analyzer.last_result
    if result:
        os.makedirs(args.output, exist_ok=True)
        analyzer.save_report(result, os.path.join(args.output, "error_analysis_report.md"))
        analyzer.save_report_json(result, os.path.join(args.output, "error_analysis.json"))
        print(f"  Total Failures: {result.total_failures}")
        print(f"  Failure Rate: {result.failure_rate:.2%}")
        print(f"  Top Categories: {[c.value for c in result.top_categories]}")
        print(f"  Report saved to {args.output}/")


def cmd_hard_examples(args):
    from ..hard_examples.miner import HardExampleMiner, MiningConfig
    config = MiningConfig(
        max_examples_per_type=args.max_per_type,
        confidence_threshold=args.confidence_threshold,
    )
    miner = HardExampleMiner(config)
    samples = []
    if os.path.exists(args.input):
        with open(args.input, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                s = miner.EvaluationSample(
                    sample_id=data.get("id", str(len(samples))),
                    prompt=data.get("prompt", data.get("instruction", "")),
                    reference=data.get("reference", data.get("output", "")),
                    prediction=data.get("prediction", ""),
                    backend=data.get("backend", "planning"),
                    confidence=data.get("confidence", 1.0),
                    validation_passed=data.get("validation_passed", True),
                    execution_passed=data.get("execution_passed", True),
                    benchmark_passed=data.get("benchmark_passed", True),
                )
                samples.append(s)

    if not samples:
        import random
        for i in range(50):
            samples.append(miner.EvaluationSample(
                sample_id=str(i),
                prompt=f"prompt_{i}",
                reference=f"reference_{i}",
                prediction=f"prediction_{i}" if random.random() > 0.3 else "",
                confidence=random.random(),
                reasoning_length=random.randint(10, 500),
                edits_required=random.randint(0, 20),
                validation_passed=random.random() > 0.2,
                execution_passed=random.random() > 0.3,
                benchmark_passed=random.random() > 0.4,
            ))

    print(f"Mining hard examples from {len(samples)} samples...")
    gen = miner.mine(samples)
    result = None
    try:
        while True:
            progress, current_type = next(gen)
            print(f"\r  Progress: {progress:.0%} (current: {current_type})", end="")
    except StopIteration as e:
        result = e.value
    except Exception:
        pass
    if not result:
        result = miner._last_result if hasattr(miner, '_last_result') else None

    if result:
        os.makedirs(args.output, exist_ok=True)
        miner.export_jsonl(result, os.path.join(args.output, "hard_examples.jsonl"))
        miner.export_csv(result, os.path.join(args.output, "hard_examples.csv"))
        print(f"\n  Total Hard Examples: {result.total_examples}")
        for etype, examples in result.by_type.items():
            print(f"    {etype}: {len(examples)}")
        print(f"  Exported to {args.output}/")


def cmd_regenerate(args):
    from ..regeneration.engine import RegenerationEngine, RegenerationConfig
    config = RegenerationConfig(
        max_samples_per_strategy=args.max_per_strategy,
        output_dir=args.output,
    )
    engine = RegenerationEngine(config)
    base_samples = []
    if args.dataset and os.path.exists(args.dataset):
        with open(args.dataset, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    base_samples.append(data)
                except json.JSONDecodeError:
                    continue
    if not base_samples:
        base_samples = [
            {"id": "1", "prompt": "Create workflow", "reference": "steps: [a, b, c]", "backend": "planning"},
            {"id": "2", "prompt": "Deploy service", "reference": "steps: [build, test, deploy]", "backend": "github_actions"},
        ]

    failure_reports = []
    if os.path.exists(args.input):
        with open(args.input, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "category" in data:
                    from ..error_analysis.analyzer import FailureCategory
                    from ..regeneration.engine import FailureReport
                    try:
                        fc = FailureCategory(data["category"])
                    except ValueError:
                        fc = FailureCategory.UNKNOWN
                    failure_reports.append(FailureReport(
                        category=fc, count=data.get("count", 1),
                        percentage=data.get("percentage", 0.0),
                        severity=data.get("severity", "medium"),
                    ))

    if not failure_reports:
        from ..error_analysis.analyzer import FailureCategory
        from ..regeneration.engine import FailureReport
        failure_reports = [
            FailureReport(FailureCategory.MISSING_NODE, count=10, percentage=0.25, severity="high"),
            FailureReport(FailureCategory.INVALID_YAML, count=5, percentage=0.125, severity="medium"),
        ]

    print(f"Regenerating {len(failure_reports)} failure categories across {len(base_samples)} base samples...")
    result = engine.regenerate(failure_reports, base_samples)
    os.makedirs(args.output, exist_ok=True)
    engine.export_jsonl(result, os.path.join(args.output, "regenerated.jsonl"))
    engine.export_json(result, os.path.join(args.output, "regenerated.json"))
    print(f"  Total Regenerated: {result.total_samples}")
    for sname, samples in result.by_strategy.items():
        print(f"    {sname}: {len(samples)}")
    print(f"  Exported to {args.output}/")


def cmd_leaderboard(args):
    from ..leaderboard.board import ModelLeaderboard, LeaderboardConfig, LeaderboardEntry
    config = LeaderboardConfig(output_dir=args.output)
    board = ModelLeaderboard(config)

    if args.action == "init":
        board.save(os.path.join(args.output, "leaderboard.json"))
        print(f"Initialized leaderboard at {args.output}/leaderboard.json")
        return

    if args.input and os.path.exists(args.input):
        board.load(args.input)

    if args.action == "show":
        entries = board.get_top_k(20)
        if not entries:
            print("Leaderboard is empty. Use 'add' to add entries or 'init' to create.")
            return
        print(f"\n{'Model':<30} {'Overall':<10} {'Planning':<10} {'Repair':<10} {'Security':<10} {'Date':<12}")
        print("-" * 90)
        for e in entries:
            print(f"{e.model_name:<30} {e.overall_score:<10.4f} {e.planning_score:<10.4f} {e.repair_score:<10.4f} {e.security_score:<10.4f} {e.training_date:<12}")
        best = board.get_best()
        if best:
            print(f"\nBest: {best.model_name} ({best.overall_score:.4f})")

    elif args.action == "add":
        import datetime
        entry = LeaderboardEntry(
            model_name=args.model or f"model_{datetime.date.today()}",
            training_date=str(datetime.date.today()),
            overall_score=args.score,
        )
        board.add_entry(entry)
        board.save(os.path.join(args.output, "leaderboard.json"))
        print(f"Added {entry.model_name} with score {entry.overall_score}")

    elif args.action == "remove":
        board.remove_entry(args.model)
        board.save(os.path.join(args.input) if args.input else os.path.join(args.output, "leaderboard.json"))
        print(f"Removed {args.model} from leaderboard")

    elif args.action == "export":
        os.makedirs(args.output, exist_ok=True)
        if args.format == "html":
            path = board.export_html(os.path.join(args.output, "leaderboard.html"))
        elif args.format == "md":
            path = board.export_markdown(os.path.join(args.output, "leaderboard.md"))
        else:
            path = board.export_csv(os.path.join(args.output, "leaderboard.csv"))
        print(f"Leaderboard exported to {path}")


def cmd_flywheel(args):
    from ..flywheel.pipeline import DataFlywheel, FlywheelConfig
    config = FlywheelConfig(
        model_name=args.model_path or "default",
        max_iterations=args.max_iterations,
        improvement_threshold=args.improvement_threshold,
        output_dir=args.output,
        resume_path=args.resume if args.resume else None,
    )
    flywheel = DataFlywheel(config)
    eval_samples = []
    train_samples = []

    if args.eval_dataset and os.path.exists(args.eval_dataset):
        with open(args.eval_dataset, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    eval_samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if args.train_dataset and os.path.exists(args.train_dataset):
        with open(args.train_dataset, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    train_samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not eval_samples:
        import random
        backends = ["planning", "cloudslang", "terraform", "kubernetes", "github_actions"]
        for i in range(200):
            backend = random.choice(backends)
            eval_samples.append({
                "prompt": f"Generate {backend} for task {i}",
                "reference": f"output_{i}: steps=[a, b, c]",
                "backend": backend,
                "prediction": f"output_{i}: steps=[a, b]" if random.random() > 0.5 else f"output_{i}: steps=[a, b, c]",
                "confidence": random.random(),
                "validation_passed": random.random() > 0.2,
                "execution_passed": random.random() > 0.3,
                "benchmark_passed": random.random() > 0.4,
            })

    if not train_samples:
        for i in range(500):
            train_samples.append({
                "prompt": f"train_prompt_{i}",
                "reference": f"train_output_{i}",
                "backend": random.choice(backends) if 'backends' in dir() else "planning",
            })

    max_samp = min(len(eval_samples), 500)
    eval_samples = eval_samples[:max_samp]
    print(f"Running DataFlywheel: {len(eval_samples)} eval samples, {len(train_samples)} train samples")
    print(f"Max iterations: {config.max_iterations}, Threshold: {config.improvement_threshold}")
    result = flywheel.run(None, None, eval_samples, train_samples)
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "flywheel_result.json"), "w") as f:
        f.write(result.to_json())
    print(f"\nFlywheel Result:")
    print(f"  Iterations: {result.total_iterations}")
    print(f"  Initial Score: {result.initial_score:.4f}")
    print(f"  Final Score: {result.final_score:.4f}")
    print(f"  Improvement: {result.improvement:.4f}")
    print(f"  Converged: {result.converged}")
    print(f"  Result saved to {args.output}/")


# ========== V20 Command Implementations ==========


def cmd_experiment(args):
    from ..experiments import ExperimentManager, ExperimentConfig, RunConfig
    mgr = ExperimentManager(db_path=args.db)

    if args.action == "create":
        result = mgr.create_experiment(name=args.name, description=args.description, tags=args.tags or [])
        print(f"Created experiment: {result['id']}")
        print(f"  Name: {result['name']}")
        print(f"  Description: {result['description']}")
    elif args.action == "show":
        if not args.id:
            print("Error: --id is required for show")
            return
        exp = mgr.get_experiment(args.id)
        if exp is None:
            print(f"Experiment not found: {args.id}")
            return
        import json
        print(f"Experiment: {exp['name']}")
        print(f"  ID: {exp['id']}")
        print(f"  Description: {exp['description']}")
        print(f"  Tags: {', '.join(json.loads(exp['tags']))}")
        print(f"  Created: {exp['created_at']}")
        print(f"  Archived: {bool(exp['archived'])}")
        runs = mgr.list_runs(experiment_id=args.id)
        print(f"  Runs: {len(runs)}")
        completed = sum(1 for r in runs if r.status.value == "completed")
        print(f"  Completed: {completed}")
    elif args.action == "list":
        experiments = mgr.list_experiments()
        if not experiments:
            print("No experiments found.")
            return
        print(f"{'ID':<40} {'Name':<30} {'Runs':<6} {'Created':<20}")
        print("-" * 100)
        for exp in experiments:
            runs = mgr.list_runs(experiment_id=exp["id"])
            print(f"{exp['id']:<40} {exp['name']:<30} {len(runs):<6} {exp['created_at'][:19]:<20}")
    elif args.action == "update":
        if not args.id:
            print("Error: --id is required for update")
            return
        mgr.update_experiment(args.id, name=args.name or None, description=args.description or None, tags=args.tags or None)
        print(f"Updated experiment: {args.id}")
    elif args.action == "archive":
        if not args.id:
            print("Error: --id is required for archive")
            return
        mgr.archive_experiment(args.id)
        print(f"Archived experiment: {args.id}")
    elif args.action == "restore":
        if not args.id:
            print("Error: --id is required for restore")
            return
        mgr.restore_experiment(args.id)
        print(f"Restored experiment: {args.id}")
    elif args.action == "delete":
        if not args.id:
            print("Error: --id is required for delete")
            return
        mgr.delete_experiment(args.id)
        print(f"Deleted experiment: {args.id}")


def cmd_experiments(args):
    from ..experiments import ExperimentManager
    mgr = ExperimentManager(db_path=args.db)
    experiments = mgr.list_experiments(include_archived=args.include_archived)
    if not experiments:
        print("No experiments found.")
        return
    import json
    print(f"Found {len(experiments)} experiments:")
    print(f"{'ID':<40} {'Name':<30} {'Runs':<6} {'Archived':<10} {'Created':<20}")
    print("-" * 110)
    for exp in experiments:
        runs = mgr.list_runs(experiment_id=exp["id"])
        archived = "yes" if exp.get("archived") else "no"
        print(f"{exp['id']:<40} {exp['name']:<30} {len(runs):<6} {archived:<10} {exp['created_at'][:19]:<20}")


def cmd_run(args):
    from ..experiments import ExperimentManager, RunConfig

    mgr = ExperimentManager(db_path=args.db)

    if args.action == "start":
        if not args.experiment_id:
            print("Error: --experiment-id is required")
            return
        config = RunConfig()
        config.experiment_id = args.experiment_id
        config.base_model = args.base_model
        if args.config and os.path.exists(args.config):
            with open(args.config, "r") as f:
                cfg_data = json.load(f)
            config = RunConfig.from_dict(cfg_data)
            config.experiment_id = args.experiment_id
        run = mgr.start_run(args.experiment_id, config)
        print(f"Started run: {run.id}")
        print(f"  Experiment: {run.experiment_id}")
        print(f"  Base Model: {run.base_model}")
    elif args.action == "finish":
        if not args.run_id:
            print("Error: --run-id is required")
            return
        from ..experiments.run import RunStatus
        status_map = {"completed": RunStatus.COMPLETED, "failed": RunStatus.FAILED, "cancelled": RunStatus.CANCELLED}
        mgr.finish_run(args.run_id, status_map.get(args.status, RunStatus.COMPLETED))
        print(f"Finished run: {args.run_id} (status={args.status})")
    elif args.action == "show":
        if not args.run_id:
            print("Error: --run-id is required")
            return
        run = mgr.get_run(args.run_id)
        if run is None:
            print(f"Run not found: {args.run_id}")
            return
        print(f"Run: {run.id}")
        print(f"  Experiment: {run.experiment_id}")
        print(f"  Status: {run.status.value}")
        print(f"  Base Model: {run.base_model}")
        print(f"  Duration: {run.elapsed_seconds:.1f}s")
        print(f"  Tokens: {run.tokens_processed}")
        print(f"  Samples/s: {run.samples_per_second:.1f}")
        if run.metrics:
            print(f"  Metrics: {', '.join(f'{k}={v:.4f}' for k, v in run.metrics.items())}")
        print(f"  Checkpoints: {len(run.checkpoint_history)}")
        print(f"  Artifacts: {len(run.artifacts)}")
    elif args.action == "list":
        runs = mgr.list_runs(experiment_id=args.experiment_id or None)
        if not runs:
            print("No runs found.")
            return
        print(f"{'Run ID':<40} {'Status':<15} {'Model':<30} {'Tokens':<10} {'Duration':<10}")
        print("-" * 110)
        for r in runs:
            model = (r.base_model or "")[:28]
            print(f"{r.id:<40} {r.status.value:<15} {model:<30} {r.tokens_processed:<10} {r.elapsed_seconds:<10.1f}")
    elif args.action == "log-metric":
        if not args.run_id or not args.metric:
            print("Error: --run-id and --metric key=value required")
            return
        if "=" in args.metric:
            key, val = args.metric.split("=", 1)
            mgr.log_metric(args.run_id, key, float(val), args.step)
            print(f"Logged metric {key}={val} to run {args.run_id}")
    elif args.action == "log-loss":
        if not args.run_id:
            print("Error: --run-id required")
            return
        mgr.log_loss(args.run_id, args.loss, args.step)
        print(f"Logged loss {args.loss} (step {args.step}) to run {args.run_id}")
    elif args.action == "log-eval":
        if not args.run_id:
            print("Error: --run-id required")
            return
        metrics = {}
        if args.metric:
            for kv in args.metric.split(","):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    metrics[k] = float(v)
        mgr.log_eval(args.run_id, metrics, args.step)
        print(f"Logged eval metrics to run {args.run_id}")
    elif args.action == "log-checkpoint":
        if not args.run_id or not args.path:
            print("Error: --run-id and --path required")
            return
        mgr.log_checkpoint(args.run_id, args.path, args.step)
        print(f"Logged checkpoint {args.path} (step {args.step}) to run {args.run_id}")
    elif args.action == "log-artifact":
        if not args.run_id or not args.path:
            print("Error: --run-id and --path required")
            return
        from ..experiments.artifact import ArtifactType
        artifact = mgr.log_artifact(args.run_id, args.path)
        if artifact:
            print(f"Logged artifact: {artifact.path} ({artifact.size_bytes} bytes)")
    elif args.action == "delete":
        if not args.run_id:
            print("Error: --run-id required")
            return
        mgr.delete_run(args.run_id)
        print(f"Deleted run: {args.run_id}")


def cmd_compare(args):
    from ..experiments import ExperimentManager, RunComparison
    mgr = ExperimentManager(db_path=args.db)
    comparison = mgr.compare_runs(args.run_ids)
    if not comparison.runs:
        print("No valid runs found to compare.")
        return
    if args.format == "markdown":
        output = comparison.generate_report("markdown")
    elif args.format == "html":
        output = comparison.generate_report("html")
    elif args.format == "json":
        output = comparison.generate_json()
    elif args.format == "csv":
        output = comparison.generate_csv()
    else:
        output = comparison.generate_report("markdown")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Comparison report saved to: {args.output}")
    else:
        print(output)


def cmd_leaderboard_v20(args):
    from ..leaderboard.board import ModelLeaderboard, LeaderboardConfig, LeaderboardEntry
    from ..leaderboard.rankings import ModelRankings

    config = LeaderboardConfig(output_dir=args.output)
    board = ModelLeaderboard(config)

    if args.action == "init":
        board.save(os.path.join(args.output, "leaderboard.json"))
        print(f"Initialized leaderboard at {args.output}/leaderboard.json")
        return

    if args.input and os.path.exists(args.input):
        board.load(args.input)

    if args.action == "show":
        entries = board.get_top_k(20)
        if not entries:
            print("Leaderboard is empty. Use 'add' to add entries or 'init' to create.")
            return
        print(f"\n{'Model':<30} {'Overall':<10} {'Planning':<10} {'Repair':<10} {'Security':<10} {'Date':<12}")
        print("-" * 90)
        for e in entries:
            print(f"{e.model_name:<30} {e.overall_score:<10.4f} {e.planning_score:<10.4f} {e.repair_score:<10.4f} {e.security_score:<10.4f} {e.training_date:<12}")
        best = board.get_best()
        if best:
            print(f"\nBest: {best.model_name} ({best.overall_score:.4f})")

    elif args.action == "rankings":
        rankings = ModelRankings(board)
        if args.category:
            result = rankings.get_ranking(args.category, args.top_k)
            if result.entries:
                print(f"\n{result.label} (top {args.top_k}):")
                print(f"{'Rank':<6} {'Model':<30} {'Score':<10}")
                print("-" * 50)
                for i, e in enumerate(result.entries):
                    score = getattr(e, result.metric, 0.0)
                    print(f"{i+1:<6} {e.model_name:<30} {score:<10.4f}")
            else:
                print(f"No entries for category: {args.category}")
        else:
            all_rankings = rankings.get_all_rankings(args.top_k)
            for cat_key, result in all_rankings.items():
                if result.entries:
                    print(f"\n{result.label}: {result.entries[0].model_name} ({getattr(result.entries[0], result.metric, 0.0):.4f})")

    elif args.action == "add":
        import datetime
        entry = LeaderboardEntry(
            model_name=args.model or f"model_{datetime.date.today()}",
            training_date=str(datetime.date.today()),
            overall_score=args.score,
        )
        board.add_entry(entry)
        board.save(os.path.join(args.output, "leaderboard.json"))
        print(f"Added {entry.model_name} with score {entry.overall_score}")

    elif args.action == "remove":
        board.remove_entry(args.model)
        path = args.input if args.input else os.path.join(args.output, "leaderboard.json")
        board.save(path)
        print(f"Removed {args.model} from leaderboard")

    elif args.action == "export":
        rankings = ModelRankings(board)
        os.makedirs(args.output, exist_ok=True)
        exported = []
        if args.format == "html":
            path = rankings.export_html(os.path.join(args.output, "rankings.html"), args.top_k)
            exported.append(path)
            path = board.export_html(os.path.join(args.output, "leaderboard.html"))
            exported.append(path)
        elif args.format == "md":
            path = rankings.export_markdown(os.path.join(args.output, "rankings.md"), args.top_k)
            exported.append(path)
            path = board.export_markdown(os.path.join(args.output, "leaderboard.md"))
            exported.append(path)
        elif args.format == "csv":
            path = rankings.export_csv(os.path.join(args.output, "rankings.csv"))
            exported.append(path)
            path = board.export_csv(os.path.join(args.output, "leaderboard.csv"))
            exported.append(path)
        elif args.format == "json":
            path = rankings.export_json(os.path.join(args.output, "rankings.json"))
            exported.append(path)
        print(f"Exported {len(exported)} files to {args.output}/")
        for fp in exported:
            print(f"  {fp}")


def cmd_models(args):
    from ..trainer.model_zoo import ModelZoo
    zoo = ModelZoo(models_dir=args.models_dir)
    if args.stats:
        stats = zoo.get_stats()
        print(f"Model Zoo Statistics:")
        print(f"  Directory: {stats['models_dir']}")
        print(f"  Total Models: {stats['total_models']}")
        print(f"  Total Size: {stats['total_size_gb']} GB")
        return
    models = zoo.list_models(tag=args.tag if args.tag else None)
    if not models:
        print("No models in zoo.")
        return
    print(f"Models in {args.models_dir}:")
    print(f"{'Name':<30} {'Base Model':<30} {'Created':<20}")
    print("-" * 85)
    for m in models:
        base = (m.get("base_model") or "")[:28]
        created = (m.get("created_at") or "")[:19]
        print(f"{m['name']:<30} {base:<30} {created:<20}")


def cmd_register_model(args):
    from ..trainer.model_zoo import ModelZoo
    import json
    metrics = {}
    if args.metrics:
        if os.path.exists(args.metrics):
            with open(args.metrics, "r") as f:
                metrics = json.load(f)
        else:
            try:
                metrics = json.loads(args.metrics)
            except json.JSONDecodeError:
                print("Warning: Could not parse metrics")
    training_config = {}
    if args.config:
        if os.path.exists(args.config):
            with open(args.config, "r") as f:
                training_config = json.load(f)
        else:
            try:
                training_config = json.loads(args.config)
            except json.JSONDecodeError:
                print("Warning: Could not parse config")
    zoo = ModelZoo(models_dir=args.models_dir)
    result = zoo.register_model(
        name=args.name, path=args.path, run_id=args.run_id,
        base_model=args.base_model, dataset_version=args.dataset_version,
        metrics=metrics, training_config=training_config,
        description=args.description, tags=args.tags or [],
    )
    print(f"Registered model: {result['name']} (id: {result['id']})")
    if args.export and args.path:
        dst = zoo.export_model(args.name, args.path)
        if dst:
            print(f"Exported to: {dst}")


def cmd_register_dataset(args):
    from ..production.dataset_registry import DatasetRegistry
    registry = DatasetRegistry(db_path=args.db)
    if args.scan:
        result = registry.scan_jsonl_stream(args.path)
        print(f"Registered dataset: {result['id']}")
        print(f"  Path: {result['path']}")
        print(f"  SHA256: {result['sha256']}")
        print(f"  Records: {result['record_count']}")
    else:
        result = registry.register_dataset(
            path=args.path,
            record_count=args.record_count,
            token_count=args.token_count,
        )
        print(f"Registered dataset: {result['id']}")
        print(f"  Path: {result['path']}")
        print(f"  SHA256: {result['sha256'][:16]}...")


def cmd_archive(args):
    from ..experiments import ExperimentManager
    mgr = ExperimentManager(db_path=args.db)
    mgr.archive_run(args.run_id)
    print(f"Archived run: {args.run_id}")


def cmd_restore(args):
    from ..experiments import ExperimentManager
    mgr = ExperimentManager(db_path=args.db)
    mgr.restore_run(args.run_id)
    print(f"Restored run: {args.run_id}")


def cmd_publish(args):
    from ..trainer.model_zoo import ModelZoo
    import json
    metrics = {}
    if args.metrics:
        if os.path.exists(args.metrics):
            with open(args.metrics, "r") as f:
                metrics = json.load(f)
        else:
            try:
                metrics = json.loads(args.metrics)
            except json.JSONDecodeError:
                print("Warning: Could not parse metrics")
    zoo = ModelZoo(models_dir=args.models_dir)
    dst = zoo.publish(
        name=args.name, source_dir=os.path.abspath(args.source),
        run_id=args.run_id, base_model=args.base_model,
        metrics=metrics, description=args.description, tags=args.tags or [],
    )
    print(f"Published model '{args.name}' to {dst}")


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
        "build-sft": cmd_build_sft, "build-dpo": cmd_build_dpo, "build-orpo": cmd_build_orpo,
        "build-kto": cmd_build_kto, "build-grpo": cmd_build_grpo, "build-rlvr": cmd_build_rlvr,
        "build-eval": cmd_build_eval, "build-benchmark": cmd_build_benchmark,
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
        "evaluate": cmd_evaluate, "analyze-errors": cmd_analyze_errors,
        "hard-examples": cmd_hard_examples, "regenerate": cmd_regenerate,
        "leaderboard": cmd_leaderboard_v20, "flywheel": cmd_flywheel,
        "experiment": cmd_experiment,
        "experiments": cmd_experiments,
        "run": cmd_run,
        "compare": cmd_compare,
        "models": cmd_models,
        "register-model": cmd_register_model,
        "register-dataset": cmd_register_dataset,
        "archive": cmd_archive,
        "restore": cmd_restore,
        "publish": cmd_publish,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
