import csv
import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class MetricsConfig:
    output_dir: str = "metrics"
    precision: int = 4
    include_timestamps: bool = True


def _round_dict(d: Dict[str, Any], precision: int) -> Dict[str, Any]:
    return {
        k: round(v, precision) if isinstance(v, float) else v
        for k, v in d.items()
    }


def _fmt(v: Any, precision: int) -> str:
    if isinstance(v, float):
        return f"{v:.{precision}f}"
    return str(v)


@dataclass
class TrainingMetrics:
    epoch: int = 0
    loss: float = 0.0
    perplexity: float = 0.0
    learning_rate: float = 0.0
    grad_norm: float = 0.0
    tokens_per_second: float = 0.0
    samples_per_second: float = 0.0
    elapsed_seconds: float = 0.0
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _round_dict(asdict(self), 4)

    def to_csv_row(self) -> List[str]:
        return [
            _fmt(self.epoch, 0), _fmt(self.loss, 4), _fmt(self.perplexity, 4),
            _fmt(self.learning_rate, 6), _fmt(self.grad_norm, 4),
            _fmt(self.tokens_per_second, 2), _fmt(self.samples_per_second, 2),
            _fmt(self.elapsed_seconds, 2), self.timestamp,
        ]

    @staticmethod
    def csv_header() -> List[str]:
        return [
            "epoch", "loss", "perplexity", "learning_rate", "grad_norm",
            "tokens_per_second", "samples_per_second", "elapsed_seconds", "timestamp",
        ]


@dataclass
class EvaluationMetrics:
    model_name: str = ""
    dataset_version: str = ""
    exact_match: float = 0.0
    edit_distance: float = 0.0
    ast_similarity: float = 0.0
    graph_similarity: float = 0.0
    structural_validity: float = 0.0
    execution_success: float = 0.0
    token_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    pass_at_1: float = 0.0
    pass_at_5: float = 0.0
    per_backend: Dict[str, Dict[str, float]] = field(default_factory=dict)
    num_samples: int = 0
    elapsed_seconds: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _round_dict(asdict(self), 4)

    def to_csv_row(self) -> List[str]:
        return [
            self.model_name, self.dataset_version,
            _fmt(self.exact_match, 4), _fmt(self.edit_distance, 4),
            _fmt(self.ast_similarity, 4), _fmt(self.graph_similarity, 4),
            _fmt(self.structural_validity, 4), _fmt(self.execution_success, 4),
            _fmt(self.token_accuracy, 4), _fmt(self.precision, 4),
            _fmt(self.recall, 4), _fmt(self.f1, 4),
            _fmt(self.pass_at_1, 4), _fmt(self.pass_at_5, 4),
            _fmt(self.num_samples, 0), _fmt(self.elapsed_seconds, 2),
            self.timestamp,
        ]

    @staticmethod
    def csv_header() -> List[str]:
        return [
            "model_name", "dataset_version", "exact_match", "edit_distance",
            "ast_similarity", "graph_similarity", "structural_validity",
            "execution_success", "token_accuracy", "precision", "recall", "f1",
            "pass_at_1", "pass_at_5", "num_samples", "elapsed_seconds", "timestamp",
        ]


@dataclass
class DatasetMetrics:
    dataset_name: str = ""
    version: str = ""
    num_samples: int = 0
    num_backends: int = 0
    backends: List[str] = field(default_factory=list)
    avg_prompt_length: float = 0.0
    avg_reference_length: float = 0.0
    max_prompt_length: int = 0
    max_reference_length: int = 0
    min_prompt_length: int = 0
    min_reference_length: int = 0
    unique_tokens: int = 0
    estimated_tokens: int = 0
    compression_ratio: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _round_dict(asdict(self), 4)

    def to_csv_row(self) -> List[str]:
        return [
            self.dataset_name, self.version,
            _fmt(self.num_samples, 0), _fmt(self.num_backends, 0),
            "|".join(self.backends),
            _fmt(self.avg_prompt_length, 2), _fmt(self.avg_reference_length, 2),
            _fmt(self.max_prompt_length, 0), _fmt(self.max_reference_length, 0),
            _fmt(self.min_prompt_length, 0), _fmt(self.min_reference_length, 0),
            _fmt(self.unique_tokens, 0), _fmt(self.estimated_tokens, 0),
            _fmt(self.compression_ratio, 4), self.timestamp,
        ]

    @staticmethod
    def csv_header() -> List[str]:
        return [
            "dataset_name", "version", "num_samples", "num_backends", "backends",
            "avg_prompt_length", "avg_reference_length", "max_prompt_length",
            "max_reference_length", "min_prompt_length", "min_reference_length",
            "unique_tokens", "estimated_tokens", "compression_ratio", "timestamp",
        ]

    def compute(self, samples: List[Dict]):
        if not samples:
            return
        self.num_samples = len(samples)
        prompt_lengths = []
        reference_lengths = []
        all_tokens = set()
        estimated = 0
        backends_found = set()

        for s in samples:
            prompt = s.get("prompt", s.get("instruction", s.get("input", "")))
            reference = s.get("reference", s.get("output", s.get("completion", "")))
            backend = s.get("backend", s.get("domain", ""))
            if backend:
                backends_found.add(backend)
            pl = len(prompt) if isinstance(prompt, str) else 0
            rl = len(reference) if isinstance(reference, str) else 0
            prompt_lengths.append(pl)
            reference_lengths.append(rl)
            all_tokens.update(prompt.split())
            all_tokens.update(reference.split())
            estimated += pl + rl

        self.backends = sorted(backends_found)
        self.num_backends = len(self.backends)
        self.avg_prompt_length = sum(prompt_lengths) / self.num_samples
        self.avg_reference_length = sum(reference_lengths) / self.num_samples
        self.max_prompt_length = max(prompt_lengths)
        self.max_reference_length = max(reference_lengths)
        self.min_prompt_length = min(prompt_lengths)
        self.min_reference_length = min(reference_lengths)
        self.unique_tokens = len(all_tokens)
        self.estimated_tokens = estimated
        total_len = self.avg_prompt_length + self.avg_reference_length
        self.compression_ratio = estimated / (total_len * self.num_samples) if total_len > 0 else 1.0


@dataclass
class BenchmarkMetrics:
    benchmark_name: str = ""
    model_name: str = ""
    dataset_version: str = ""
    num_tasks: int = 0
    overall_score: float = 0.0
    per_task: Dict[str, float] = field(default_factory=dict)
    avg_latency_ms: float = 0.0
    avg_tokens_per_second: float = 0.0
    total_elapsed: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return _round_dict(asdict(self), 4)

    def to_csv_row(self) -> List[str]:
        return [
            self.benchmark_name, self.model_name, self.dataset_version,
            _fmt(self.num_tasks, 0), _fmt(self.overall_score, 4),
            _fmt(self.avg_latency_ms, 2), _fmt(self.avg_tokens_per_second, 2),
            _fmt(self.total_elapsed, 2), self.timestamp,
        ]

    @staticmethod
    def csv_header() -> List[str]:
        return [
            "benchmark_name", "model_name", "dataset_version", "num_tasks",
            "overall_score", "avg_latency_ms", "avg_tokens_per_second",
            "total_elapsed", "timestamp",
        ]


@dataclass
class MetricsCollection:
    training: List[TrainingMetrics] = field(default_factory=list)
    evaluation: List[EvaluationMetrics] = field(default_factory=list)
    dataset: List[DatasetMetrics] = field(default_factory=list)
    benchmark: List[BenchmarkMetrics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "training": [m.to_dict() for m in self.training],
            "evaluation": [m.to_dict() for m in self.evaluation],
            "dataset": [m.to_dict() for m in self.dataset],
            "benchmark": [m.to_dict() for m in self.benchmark],
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "num_training": len(self.training),
            "num_evaluation": len(self.evaluation),
            "num_dataset": len(self.dataset),
            "num_benchmark": len(self.benchmark),
            "latest_training_loss": self.training[-1].loss if self.training else None,
            "latest_evaluation_f1": self.evaluation[-1].f1 if self.evaluation else None,
            "latest_overall_score": self.benchmark[-1].overall_score if self.benchmark else None,
        }

    def latest_training(self) -> Optional[TrainingMetrics]:
        return self.training[-1] if self.training else None

    def latest_evaluation(self) -> Optional[EvaluationMetrics]:
        return self.evaluation[-1] if self.evaluation else None

    def latest_dataset(self) -> Optional[DatasetMetrics]:
        return self.dataset[-1] if self.dataset else None

    def latest_benchmark(self) -> Optional[BenchmarkMetrics]:
        return self.benchmark[-1] if self.benchmark else None


class MetricsExporter:
    def __init__(self, config: MetricsConfig):
        self.config = config

    def export_json(self, collection: MetricsCollection, name: str = "metrics") -> str:
        os.makedirs(self.config.output_dir, exist_ok=True)
        path = os.path.join(self.config.output_dir, f"{name}.json")
        data = collection.to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        return path

    def export_csv(self, collection: MetricsCollection, name: str = "metrics") -> str:
        os.makedirs(self.config.output_dir, exist_ok=True)
        base = os.path.join(self.config.output_dir, name)
        mappings = [
            ("training", collection.training, TrainingMetrics.csv_header()),
            ("evaluation", collection.evaluation, EvaluationMetrics.csv_header()),
            ("dataset", collection.dataset, DatasetMetrics.csv_header()),
            ("benchmark", collection.benchmark, BenchmarkMetrics.csv_header()),
        ]
        for suffix, items, header in mappings:
            path = f"{base}_{suffix}.csv"
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                for item in items:
                    writer.writerow(item.to_csv_row())
        return f"{base}_*.csv"

    def export_markdown(self, collection: MetricsCollection, name: str = "metrics") -> str:
        os.makedirs(self.config.output_dir, exist_ok=True)
        path = os.path.join(self.config.output_dir, f"{name}.md")
        lines = [f"# Metrics Report - {name}\n"]

        if collection.training:
            lines.append("## Training Metrics\n")
            header = TrainingMetrics.csv_header()
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join("---" for _ in header) + "|")
            for m in collection.training:
                lines.append("| " + " | ".join(m.to_csv_row()) + " |")
            lines.append("")

        if collection.evaluation:
            lines.append("## Evaluation Metrics\n")
            header = EvaluationMetrics.csv_header()
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join("---" for _ in header) + "|")
            for m in collection.evaluation:
                lines.append("| " + " | ".join(m.to_csv_row()) + " |")
            lines.append("")

        if collection.dataset:
            lines.append("## Dataset Metrics\n")
            header = DatasetMetrics.csv_header()
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join("---" for _ in header) + "|")
            for m in collection.dataset:
                lines.append("| " + " | ".join(m.to_csv_row()) + " |")
            lines.append("")

        if collection.benchmark:
            lines.append("## Benchmark Metrics\n")
            header = BenchmarkMetrics.csv_header()
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join("---" for _ in header) + "|")
            for m in collection.benchmark:
                lines.append("| " + " | ".join(m.to_csv_row()) + " |")
            lines.append("")

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    def export_html(self, collection: MetricsCollection, name: str = "metrics") -> str:
        os.makedirs(self.config.output_dir, exist_ok=True)
        path = os.path.join(self.config.output_dir, f"{name}.html")
        sections = []

        sections.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Metrics Report - """ + name + """</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:1200px;margin:0 auto;padding:20px;background:#f5f5f5;color:#333}
h1{color:#1a1a2e;border-bottom:2px solid #e94560;padding-bottom:10px}
h2{color:#16213e;margin-top:30px}
table{width:100%;border-collapse:collapse;margin:15px 0;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 2px 4px rgba(0,0,0,.1)}
th{background:#1a1a2e;color:#fff;padding:10px 12px;text-align:left;font-size:13px}
td{padding:8px 12px;border-bottom:1px solid #eee;font-size:13px}
tr:hover{background:#f0f0f0}
tr:nth-child(even){background:#fafafa}
.section{margin-bottom:30px}
.timestamp{color:#666;font-size:12px;margin-top:5px}
</style>
</head>
<body>
<h1>Metrics Report</h1>
<p class="timestamp">Generated: """ + time.strftime("%Y-%m-%d %H:%M:%S") + """</p>
""")

        if collection.training:
            sections.append('<div class="section">')
            sections.append("<h2>Training Metrics</h2>")
            sections.append("<table><thead><tr>")
            for h in TrainingMetrics.csv_header():
                sections.append(f"<th>{h}</th>")
            sections.append("</tr></thead><tbody>")
            for m in collection.training:
                sections.append("<tr>")
                for v in m.to_csv_row():
                    sections.append(f"<td>{v}</td>")
                sections.append("</tr>")
            sections.append("</tbody></table></div>")

        if collection.evaluation:
            sections.append('<div class="section">')
            sections.append("<h2>Evaluation Metrics</h2>")
            sections.append("<table><thead><tr>")
            for h in EvaluationMetrics.csv_header():
                sections.append(f"<th>{h}</th>")
            sections.append("</tr></thead><tbody>")
            for m in collection.evaluation:
                sections.append("<tr>")
                for v in m.to_csv_row():
                    sections.append(f"<td>{v}</td>")
                sections.append("</tr>")
            sections.append("</tbody></table></div>")

        if collection.dataset:
            sections.append('<div class="section">')
            sections.append("<h2>Dataset Metrics</h2>")
            sections.append("<table><thead><tr>")
            for h in DatasetMetrics.csv_header():
                sections.append(f"<th>{h}</th>")
            sections.append("</tr></thead><tbody>")
            for m in collection.dataset:
                sections.append("<tr>")
                for v in m.to_csv_row():
                    sections.append(f"<td>{v}</td>")
                sections.append("</tr>")
            sections.append("</tbody></table></div>")

        if collection.benchmark:
            sections.append('<div class="section">')
            sections.append("<h2>Benchmark Metrics</h2>")
            sections.append("<table><thead><tr>")
            for h in BenchmarkMetrics.csv_header():
                sections.append(f"<th>{h}</th>")
            sections.append("</tr></thead><tbody>")
            for m in collection.benchmark:
                sections.append("<tr>")
                for v in m.to_csv_row():
                    sections.append(f"<td>{v}</td>")
                sections.append("</tr>")
            sections.append("</tbody></table></div>")

        sections.append("</body></html>")

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(sections))
        return path
