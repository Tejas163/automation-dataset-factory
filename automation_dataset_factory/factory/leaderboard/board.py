import csv
import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class LeaderboardEntry:
    model_name: str
    training_date: str = ""
    dataset_version: str = ""
    loss: float = 0.0
    perplexity: float = 0.0
    planning_score: float = 0.0
    cloudslang_score: float = 0.0
    uipath_score: float = 0.0
    camunda_score: float = 0.0
    langgraph_score: float = 0.0
    temporal_score: float = 0.0
    repair_score: float = 0.0
    security_score: float = 0.0
    finops_score: float = 0.0
    overall_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def compute_overall(self):
        weights = {
            "planning": 0.15, "cloudslang": 0.1, "uipath": 0.1,
            "camunda": 0.1, "langgraph": 0.1, "temporal": 0.1,
            "repair": 0.15, "security": 0.1, "finops": 0.1,
        }
        scores = {
            "planning": self.planning_score,
            "cloudslang": self.cloudslang_score,
            "uipath": self.uipath_score,
            "camunda": self.camunda_score,
            "langgraph": self.langgraph_score,
            "temporal": self.temporal_score,
            "repair": self.repair_score,
            "security": self.security_score,
            "finops": self.finops_score,
        }
        total_weight = 0.0
        weighted_sum = 0.0
        for key, score in scores.items():
            w = weights[key]
            if score != 0.0:
                weighted_sum += score * w
                total_weight += w
        self.overall_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        return self.overall_score


_ENTRY_CSV_HEADER = [
    "model_name", "training_date", "dataset_version", "loss", "perplexity",
    "planning_score", "cloudslang_score", "uipath_score", "camunda_score",
    "langgraph_score", "temporal_score", "repair_score", "security_score",
    "finops_score", "overall_score",
]


def _entry_csv_row(e: LeaderboardEntry) -> List[str]:
    return [
        e.model_name, e.training_date, e.dataset_version,
        f"{e.loss:.4f}", f"{e.perplexity:.4f}",
        f"{e.planning_score:.4f}", f"{e.cloudslang_score:.4f}",
        f"{e.uipath_score:.4f}", f"{e.camunda_score:.4f}",
        f"{e.langgraph_score:.4f}", f"{e.temporal_score:.4f}",
        f"{e.repair_score:.4f}", f"{e.security_score:.4f}",
        f"{e.finops_score:.4f}", f"{e.overall_score:.4f}",
    ]


@dataclass
class LeaderboardConfig:
    max_entries: int = 100
    sort_by: str = "overall_score"
    ascending: bool = False
    output_dir: str = "leaderboard"
    include_timestamp: bool = True


@dataclass
class LeaderboardResult:
    entries: List[LeaderboardEntry]
    total_entries: int
    best_model: str
    best_score: float
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "best_model": self.best_model,
            "best_score": round(self.best_score, 4),
            "updated_at": self.updated_at,
            "entries": [e.to_dict() for e in self.entries],
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "best_model": self.best_model,
            "best_score": round(self.best_score, 4),
            "updated_at": self.updated_at,
        }


class ModelLeaderboard:
    def __init__(self, config: Optional[LeaderboardConfig] = None):
        self.config = config or LeaderboardConfig()
        self.entries: List[LeaderboardEntry] = []

    def add_entry(self, entry: LeaderboardEntry):
        entry.compute_overall()
        self.entries.append(entry)
        self._sort()
        if len(self.entries) > self.config.max_entries:
            self.entries = self.entries[:self.config.max_entries]

    def add_entries(self, entries: List[LeaderboardEntry]):
        for e in entries:
            e.compute_overall()
        self.entries.extend(entries)
        self._sort()
        if len(self.entries) > self.config.max_entries:
            self.entries = self.entries[:self.config.max_entries]

    def remove_entry(self, model_name: str):
        self.entries = [e for e in self.entries if e.model_name != model_name]

    def get_entry(self, model_name: str) -> Optional[LeaderboardEntry]:
        for e in self.entries:
            if e.model_name == model_name:
                return e
        return None

    def get_top_k(self, k: int = 10) -> List[LeaderboardEntry]:
        return self.entries[:k]

    def get_best(self) -> Optional[LeaderboardEntry]:
        return self.entries[0] if self.entries else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "entries": [e.to_dict() for e in self.entries],
        }

    def from_dict(self, data: Dict):
        self.config = LeaderboardConfig(**data.get("config", {}))
        self.entries = []
        for e_data in data.get("entries", []):
            e_data_copy = dict(e_data)
            e_data_copy.pop("overall_score", None)
            entry = LeaderboardEntry(**e_data_copy)
            entry.overall_score = e_data.get("overall_score", 0.0)
            self.entries.append(entry)
        self._sort()

    def load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.from_dict(data)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    def export_html(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        rows = []
        for i, e in enumerate(self.entries):
            scores = [
                ("Planning", e.planning_score),
                ("CloudSlang", e.cloudslang_score),
                ("UiPath", e.uipath_score),
                ("Camunda", e.camunda_score),
                ("LangGraph", e.langgraph_score),
                ("Temporal", e.temporal_score),
                ("Repair", e.repair_score),
                ("Security", e.security_score),
                ("FinOps", e.finops_score),
            ]
            score_cells = ""
            for label, val in scores:
                color = "#22c55e" if val >= 0.8 else ("#eab308" if val >= 0.5 else "#ef4444")
                score_cells += f'<td style="color:{color};font-weight:600">{val:.4f}</td>'
            rank = i + 1
            highlight = "background:#fef9c3" if rank == 1 else ""
            rows.append(
                f"<tr style=\"{highlight}\">"
                f"<td>{rank}</td>"
                f"<td><strong>{e.model_name}</strong></td>"
                f"<td>{e.training_date}</td>"
                f"<td>{e.loss:.4f}</td>"
                f"<td>{e.perplexity:.4f}</td>"
                f"{score_cells}"
                f'<td style="color:#2563eb;font-weight:700">{e.overall_score:.4f}</td>'
                f"</tr>"
            )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Model Leaderboard</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:1400px;margin:0 auto;padding:20px;background:#f8fafc;color:#1e293b}}
h1{{color:#0f172a;border-bottom:3px solid #3b82f6;padding-bottom:12px;margin-bottom:8px}}
.subtitle{{color:#64748b;font-size:14px;margin-bottom:20px}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 4px 6px -1px rgba(0,0,0,.1),0 2px 4px -2px rgba(0,0,0,.1)}}
th{{background:#1e293b;color:#fff;padding:12px 10px;font-size:12px;text-transform:uppercase;letter-spacing:.05em;cursor:pointer;white-space:nowrap;position:relative}}
th:hover{{background:#334155}}
th::after{{content:" \\25B2\\25BC";font-size:10px;color:#94a3b8;margin-left:4px}}
td{{padding:10px;border-bottom:1px solid #e2e8f0;font-size:13px;text-align:center}}
tr:hover{{background:#f1f5f9}}
tr:nth-child(even){{background:#fafafa}}
.badge{{display:inline-block;background:#3b82f6;color:#fff;border-radius:9999px;padding:2px 10px;font-size:11px;font-weight:600}}
.footer{{margin-top:20px;font-size:12px;color:#94a3b8;text-align:center}}
</style>
</head>
<body>
<h1>Model Leaderboard</h1>
<p class="subtitle">Ranked by Overall Score &mdash; Sorted: {self.config.sort_by} {'asc' if self.config.ascending else 'desc'}</p>
<table>
<thead><tr>
<th>Rank</th><th>Model</th><th>Date</th><th>Loss</th><th>PPL</th>
<th>Planning</th><th>CloudSlang</th><th>UiPath</th><th>Camunda</th>
<th>LangGraph</th><th>Temporal</th><th>Repair</th><th>Security</th><th>FinOps</th>
<th>Overall</th>
</tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
<div class="footer">Updated: {time.strftime('%Y-%m-%d %H:%M:%S')} &mdash; {len(self.entries)} entries</div>
</body>
</html>"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    def export_markdown(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        lines = ["# Model Leaderboard\n"]
        lines.append(f"**Entries:** {len(self.entries)} | **Sorted by:** {self.config.sort_by}\n")
        header = ["Rank", "Model", "Date", "Loss", "PPL",
                   "Plan", "CS", "UiP", "Cam", "LG", "Temp", "Rep", "Sec", "Fin", "Overall"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join("---" for _ in header) + "|")
        for i, e in enumerate(self.entries):
            rank = i + 1
            lines.append(
                f"| {rank} | {e.model_name} | {e.training_date} | {e.loss:.4f} | {e.perplexity:.4f} | "
                f"{e.planning_score:.4f} | {e.cloudslang_score:.4f} | {e.uipath_score:.4f} | "
                f"{e.camunda_score:.4f} | {e.langgraph_score:.4f} | {e.temporal_score:.4f} | "
                f"{e.repair_score:.4f} | {e.security_score:.4f} | {e.finops_score:.4f} | "
                f"**{e.overall_score:.4f}** |"
            )
        lines.append("")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    def export_csv(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(_ENTRY_CSV_HEADER)
            for e in self.entries:
                writer.writerow(_entry_csv_row(e))
        return path

    def get_result(self) -> LeaderboardResult:
        best = self.get_best()
        return LeaderboardResult(
            entries=self.entries,
            total_entries=len(self.entries),
            best_model=best.model_name if best else "",
            best_score=best.overall_score if best else 0.0,
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

    def _sort(self):
        reverse = not self.config.ascending
        self.entries.sort(key=lambda e: getattr(e, self.config.sort_by, 0.0), reverse=reverse)

    def _compute_overall_score(self, entry: LeaderboardEntry) -> float:
        return entry.compute_overall()
