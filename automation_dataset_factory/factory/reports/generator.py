import csv
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class ReportFormat(str, Enum):
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"
    CSV = "csv"


@dataclass
class ReportSection:
    title: str
    content: str
    level: int = 2

    def to_markdown(self) -> str:
        prefix = "#" * self.level
        return f"{prefix} {self.title}\n\n{self.content}\n"

    def to_html(self) -> str:
        tag = f"h{min(self.level, 6)}"
        return f"<{tag}>{self.title}</{tag}>\n<p>{self.content.replace(chr(10), '<br>')}</p>\n"


@dataclass
class Report:
    title: str
    sections: List[ReportSection] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_section(self, title: str, content: str, level: int = 2):
        self.sections.append(ReportSection(title=title, content=content, level=level))

    def add_table(self, title: str, headers: List[str], rows: List[List[str]], level: int = 2):
        md_header = "| " + " | ".join(headers) + " |"
        md_sep = "|" + "|".join("---" for _ in headers) + "|"
        md_rows = "\n".join("| " + " | ".join(row) + " |" for row in rows)
        content = f"{md_header}\n{md_sep}\n{md_rows}"
        self.sections.append(ReportSection(title=title, content=content, level=level))

    def to_markdown(self) -> str:
        lines = [f"# {self.title}\n"]
        if self.metadata:
            lines.append("**Generated:** " + self.metadata.get("generated_at", ""))
            lines.append("")
        for section in self.sections:
            lines.append(section.to_markdown())
        return "\n".join(lines)

    def to_html(self) -> str:
        sections_html = "".join(s.to_html() for s in self.sections)
        meta = ""
        if self.metadata:
            meta = f"<p><strong>Generated:</strong> {self.metadata.get('generated_at', '')}</p>"
        return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{self.title}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:1000px;margin:0 auto;padding:20px;background:#f8fafc;color:#1e293b}}
h1{{color:#0f172a;border-bottom:3px solid #3b82f6;padding-bottom:12px}}
h2{{color:#334155;margin-top:24px}}
h3{{color:#475569}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;margin:12px 0;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
th{{background:#1e293b;color:#fff;padding:8px 12px;font-size:12px;text-transform:uppercase}}
td{{padding:8px 12px;border-bottom:1px solid #e2e8f0;font-size:13px}}
tr:hover{{background:#f1f5f9}}
pre{{background:#1e293b;color:#e2e8f0;padding:16px;border-radius:8px;overflow-x:auto}}
code{{font-family:'Fira Code','Consolas',monospace;font-size:13px}}
</style>
</head>
<body>
<h1>{self.title}</h1>
{meta}
{sections_html}
</body>
</html>"""

    def to_json(self) -> str:
        return json.dumps({
            "title": self.title,
            "metadata": self.metadata,
            "sections": [{"title": s.title, "content": s.content, "level": s.level} for s in self.sections],
        }, indent=2)

    def save(self, path: str, fmt: ReportFormat = ReportFormat.MARKDOWN):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        if fmt == ReportFormat.MARKDOWN:
            content = self.to_markdown()
        elif fmt == ReportFormat.HTML:
            content = self.to_html()
        elif fmt == ReportFormat.JSON:
            content = self.to_json()
        else:
            content = self.to_markdown()
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)


class ReportGenerator:
    def __init__(self):
        self.generated_at = datetime.now(timezone.utc).isoformat()

    def experiment_report(self, experiment: Dict[str, Any], runs: List[Dict[str, Any]]) -> Report:
        report = Report(title=f"Experiment: {experiment.get('name', 'Unknown')}")
        report.metadata = {"generated_at": self.generated_at}
        report.add_section("Description", experiment.get("description", "N/A"), level=2)
        report.add_section("Tags", ", ".join(json.loads(experiment.get("tags", "[]"))), level=2)
        report.add_section("Created", experiment.get("created_at", "N/A"), level=2)
        completed = sum(1 for r in runs if r.get("status") == "completed")
        total = len(runs)
        report.add_section("Summary", f"Total runs: {total}, Completed: {completed}", level=2)
        if runs:
            headers = ["Run ID", "Status", "Base Model", "Duration (s)", "Tokens", "Metric", "Created"]
            rows = []
            for r in runs:
                run_id = r.get("id", "")[:12]
                status = r.get("status", "")
                model = r.get("base_model", "")[:40]
                dur = f"{r.get('elapsed_seconds', 0):.1f}"
                tokens = str(r.get("tokens_processed", 0))
                metrics = r.get("metrics", {})
                metric_str = ", ".join(f"{k}={v:.4f}" for k, v in list(metrics.items())[:3])
                created = (r.get("created_at") or "")[:10]
                rows.append([run_id, status, model, dur, tokens, metric_str, created])
            report.add_table("Runs", headers, rows)
        return report

    def training_report(self, training: Dict[str, Any]) -> Report:
        report = Report(title=f"Training: {training.get('run_id', 'Unknown')[:12]}")
        report.metadata = {"generated_at": self.generated_at}
        fields = [
            ("Base Model", "base_model"),
            ("LoRA Rank", "lora_rank"),
            ("Learning Rate", "learning_rate"),
            ("Epochs", "epochs"),
            ("Batch Size", "batch_size"),
            ("Gradient Accumulation", "gradient_accumulation"),
            ("Sequence Length", "sequence_length"),
            ("Optimizer", "optimizer"),
            ("Scheduler", "scheduler"),
            ("Hardware Profile", "hardware_profile"),
            ("Validation Loss", "validation_loss"),
            ("Benchmark Score", "benchmark_score"),
            ("Total Steps", "total_steps"),
            ("Tokens Processed", "tokens_processed"),
            ("Samples/sec", "samples_per_second"),
            ("Duration (s)", "training_duration_seconds"),
        ]
        content = "\n".join(f"- **{label}:** {training.get(key, 'N/A')}" for label, key in fields)
        report.add_section("Configuration", content)
        checkpoints = training.get("checkpoints", [])
        if checkpoints:
            headers = ["Step", "Loss", "Path"]
            rows = [[str(c.get("step", 0)), f"{c.get('loss', 0):.4f}", c.get("path", "")[:50]] for c in checkpoints[-10:]]
            report.add_table("Recent Checkpoints", headers, rows)
        return report

    def evaluation_report(self, evaluation: Dict[str, Any]) -> Report:
        report = Report(title=f"Evaluation: {evaluation.get('run_id', 'Unknown')[:12]}")
        report.metadata = {"generated_at": self.generated_at}
        score_fields = [
            "overall_score", "planning_accuracy", "backend_generation_accuracy",
            "repair_accuracy", "translation_accuracy", "execution_prediction",
            "graph_reasoning", "security_review", "tool_selection",
            "latency_ms", "tokens_per_second", "memory_usage_mb",
        ]
        content = "\n".join(
            f"- **{k}:** {evaluation.get(k, 0.0):.4f}"
            for k in score_fields
            if k in evaluation
        )
        report.add_section("Metrics", content)
        backend_scores = evaluation.get("backend_scores", [])
        if backend_scores:
            headers = ["Backend", "Accuracy", "F1", "Samples"]
            rows = [[b.get("backend", ""), f"{b.get('accuracy', 0):.4f}", f"{b.get('f1', 0):.4f}", str(b.get("num_samples", 0))] for b in backend_scores]
            report.add_table("Per-Backend Scores", headers, rows)
        return report

    def generate(self, data: Dict[str, Any], report_type: str = "experiment") -> Report:
        if report_type == "experiment":
            return self.experiment_report(data.get("experiment", {}), data.get("runs", []))
        elif report_type == "training":
            return self.training_report(data)
        elif report_type == "evaluation":
            return self.evaluation_report(data)
        return Report(title="Unknown Report")
