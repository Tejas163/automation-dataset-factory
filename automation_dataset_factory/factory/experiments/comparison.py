import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .run import ExperimentRun


@dataclass
class ComparisonTable:
    """Tabular representation of run comparison results.

    Stores headers, rows, and column indices that represent the best
    values. Supports multiple output formats.

    Attributes:
        headers: Column header strings.
        rows: List of row data, each row being a list of string cells.
        best_indices: Column indices (0-based) that contain the best value.
    """

    headers: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    best_indices: List[int] = field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the table as a Markdown string.

        Best values are bolded in the header row.

        Returns:
            Markdown table representation.
        """
        if not self.headers or not self.rows:
            return "No data to compare."
        lines = ["| " + " | ".join(self.headers) + " |"]
        lines.append("|" + "|".join("---" for _ in self.headers) + "|")
        for i, row in enumerate(self.rows):
            formatted = []
            for j, cell in enumerate(row):
                if j in self.best_indices and i == 0:
                    formatted.append(f"**{cell}**")
                else:
                    formatted.append(cell)
            lines.append("| " + " | ".join(formatted) + " |")
        return "\n".join(lines)

    def to_html(self) -> str:
        """Render the table as an HTML string.

        Best values are styled with bold and a blue color.

        Returns:
            HTML table representation.
        """
        if not self.headers or not self.rows:
            return "<p>No data to compare.</p>"
        lines = ["<table border='1' style='border-collapse:collapse;width:100%'>"]
        lines.append("<tr>" + "".join(f"<th>{h}</th>" for h in self.headers) + "</tr>")
        for row in self.rows:
            cells = ""
            for j, cell in enumerate(row):
                style = "font-weight:bold;color:#2563eb;" if j in self.best_indices else ""
                cells += f"<td style='{style}'>{cell}</td>"
            lines.append(f"<tr>{cells}</tr>")
        lines.append("</table>")
        return "\n".join(lines)

    def to_json(self) -> str:
        """Serialize the table to a JSON string.

        Returns:
            JSON string with headers and rows.
        """
        return json.dumps({"headers": self.headers, "rows": self.rows}, indent=2)

    def to_csv(self) -> str:
        """Render the table as a CSV string.

        Returns:
            CSV string with comma-separated values.
        """
        lines = [",".join(self.headers)]
        for row in self.rows:
            lines.append(",".join(str(c) for c in row))
        return "\n".join(lines)


class RunComparison:
    """Compares multiple ExperimentRun instances across metrics, loss, and hardware."""

    def __init__(self, runs: List[ExperimentRun]):
        """Initialize with a list of runs to compare.

        Args:
            runs: List of ExperimentRun instances.
        """
        self.runs = runs

    def compare_metrics(self, metric_keys: Optional[List[str]] = None) -> ComparisonTable:
        """Compare final metric values across runs.

        If no metric keys are specified, all metrics present in any run
        are compared. Automatically identifies best values (lower is better
        for loss, perplexity, elapsed_seconds; higher is better otherwise).

        Args:
            metric_keys: Optional list of metric keys to compare.

        Returns:
            A ComparisonTable with one row per metric.
        """
        if not self.runs:
            return ComparisonTable()
        if metric_keys is None:
            all_keys: set = set()
            for run in self.runs:
                all_keys.update(run.metrics.keys())
            metric_keys = sorted(all_keys)
        headers = ["Metric"] + [f"Run {r.id[:8]}" for r in self.runs]
        rows = []
        best_indices: set = set()
        lower_is_better_keys = {"loss", "val_loss", "perplexity", "elapsed_seconds"}
        for key in metric_keys:
            row = [key]
            values = []
            for run in self.runs:
                val = run.metrics.get(key, None)
                if val is not None:
                    row.append(f"{val:.6f}")
                    values.append(val)
                else:
                    row.append("N/A")
            if values:
                best_val = min(values) if key in lower_is_better_keys else max(values)
                for idx, val in enumerate(values):
                    if val == best_val:
                        best_indices.add(idx + 1)
            rows.append(row)
        tbl = ComparisonTable(headers=headers, rows=rows)
        tbl.best_indices = sorted(best_indices)
        return tbl

    def compare_loss_curves(self) -> ComparisonTable:
        """Compare loss history step-by-step across runs.

        Pads shorter histories with empty cells.

        Returns:
            A ComparisonTable with one row per training step.
        """
        if not self.runs:
            return ComparisonTable()
        headers = ["Step"] + [f"Run {r.id[:8]}" for r in self.runs]
        max_steps = max((len(r.loss_history) for r in self.runs), default=0)
        rows = []
        for i in range(max_steps):
            row = [str(i + 1)]
            for run in self.runs:
                if i < len(run.loss_history):
                    row.append(f"{run.loss_history[i].get('loss', 0):.6f}")
                else:
                    row.append("")
            rows.append(row)
        return ComparisonTable(headers=headers, rows=rows)

    def compare_hardware(self) -> ComparisonTable:
        """Compare hardware specifications across runs.

        Reports RAM (GB), CPU count, and GPU names.

        Returns:
            A ComparisonTable with one row per hardware property.
        """
        if not self.runs:
            return ComparisonTable()
        headers = ["Property"] + [f"Run {r.id[:8]}" for r in self.runs]
        rows = []
        keys = ["ram_gb", "cpu_count", "gpu"]
        for key in keys:
            row = [key]
            for run in self.runs:
                hw = run.hardware
                if key == "gpu":
                    gpus = hw.get("gpu", [])
                    if gpus:
                        names = [g.get("name", "unknown") for g in gpus]
                        row.append(", ".join(names))
                    else:
                        row.append("N/A")
                else:
                    row.append(str(hw.get(key, "N/A")))
            rows.append(row)
        return ComparisonTable(headers=headers, rows=rows)

    def generate_report(self, fmt: str = "markdown") -> str:
        """Generate a full comparison report in the requested format.

        Includes metric comparison, loss history, and hardware sections.

        Args:
            fmt: Output format — "markdown" or "html".

        Returns:
            Formatted report string.
        """
        parts = [f"# Run Comparison: {len(self.runs)} runs\n"]
        parts.append(f"**Generated for run IDs:** {', '.join(r.id[:12] for r in self.runs)}\n")

        metric_table = self.compare_metrics()
        if metric_table.rows:
            parts.append("## Metric Comparison\n")
            if fmt == "html":
                parts.append(metric_table.to_html())
            else:
                parts.append(metric_table.to_markdown())
            parts.append("")

        loss_table = self.compare_loss_curves()
        if loss_table.rows:
            parts.append("## Loss History\n")
            if fmt == "html":
                parts.append(loss_table.to_html())
            else:
                parts.append(loss_table.to_markdown())
            parts.append("")

        hw_table = self.compare_hardware()
        if hw_table.rows:
            parts.append("## Hardware\n")
            if fmt == "html":
                parts.append(hw_table.to_html())
            else:
                parts.append(hw_table.to_markdown())
            parts.append("")

        return "\n".join(parts)

    def generate_json(self) -> str:
        """Generate a JSON comparison of runs.

        Returns:
            JSON string with run IDs, metrics, hardware, and loss history.
        """
        return json.dumps({
            "run_ids": [r.id for r in self.runs],
            "metrics": {r.id[:12]: r.metrics for r in self.runs},
            "hardware": {r.id[:12]: r.hardware for r in self.runs},
            "loss_history": {r.id[:12]: r.loss_history for r in self.runs},
        }, indent=2, default=str)

    def generate_csv(self) -> str:
        """Generate a CSV comparison of metrics.

        Returns:
            CSV string with metric comparison.
        """
        metric_table = self.compare_metrics()
        return metric_table.to_csv()
