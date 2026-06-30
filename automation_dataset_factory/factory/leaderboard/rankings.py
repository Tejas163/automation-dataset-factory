import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .board import ModelLeaderboard, LeaderboardEntry, LeaderboardConfig


RANKING_CATEGORIES = {
    "best_overall": {
        "label": "Best Overall",
        "metric": "overall_score",
        "weights": {
            "planning_score": 0.15, "cloudslang_score": 0.1, "uipath_score": 0.1,
            "camunda_score": 0.1, "langgraph_score": 0.1, "temporal_score": 0.1,
            "repair_score": 0.15, "security_score": 0.1, "finops_score": 0.1,
        },
    },
    "best_planning": {"label": "Best Planning", "metric": "planning_score"},
    "best_cloudslang": {"label": "Best CloudSlang", "metric": "cloudslang_score"},
    "best_uipath": {"label": "Best UiPath", "metric": "uipath_score"},
    "best_langgraph": {"label": "Best LangGraph", "metric": "langgraph_score"},
    "best_camunda": {"label": "Best Camunda", "metric": "camunda_score"},
    "best_temporal": {"label": "Best Temporal", "metric": "temporal_score"},
    "best_rpa": {"label": "Best RPA", "metric": "uipath_score"},
    "best_devops": {"label": "Best DevOps", "metric": "cloudslang_score"},
    "best_reasoning": {"label": "Best Reasoning", "metric": "graph_reasoning_score"},
    "best_repair": {"label": "Best Repair", "metric": "repair_score"},
    "best_security": {"label": "Best Security", "metric": "security_score"},
    "best_finops": {"label": "Best FinOps", "metric": "finops_score"},
}


@dataclass
class RankingResult:
    category: str
    label: str
    entries: List[LeaderboardEntry] = field(default_factory=list)
    metric: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "label": self.label,
            "metric": self.metric,
            "best": self.entries[0].model_name if self.entries else "",
            "best_score": round(getattr(self.entries[0], self.metric, 0.0), 4) if self.entries else 0.0,
            "entries": [{"model_name": e.model_name, "score": round(getattr(e, self.metric, 0.0), 4)} for e in self.entries],
        }


class ModelRankings:
    def __init__(self, leaderboard: ModelLeaderboard):
        self.leaderboard = leaderboard

    def get_ranking(self, category: str, top_k: int = 10) -> RankingResult:
        cat_info = RANKING_CATEGORIES.get(category)
        if cat_info is None:
            return RankingResult(category=category, label=category, metric="overall_score")
        metric = cat_info["metric"]
        sorted_entries = sorted(
            self.leaderboard.entries,
            key=lambda e: getattr(e, metric, 0.0),
            reverse=True,
        )[:top_k]
        return RankingResult(
            category=category,
            label=cat_info["label"],
            entries=sorted_entries,
            metric=metric,
        )

    def get_all_rankings(self, top_k: int = 10) -> Dict[str, RankingResult]:
        return {
            cat: self.get_ranking(cat, top_k)
            for cat in RANKING_CATEGORIES
        }

    def get_best_in_category(self, category: str) -> Optional[Dict[str, Any]]:
        result = self.get_ranking(category, 1)
        if not result.entries:
            return None
        best = result.entries[0]
        return {
            "model_name": best.model_name,
            "score": round(getattr(best, result.metric, 0.0), 4),
            "category": category,
            "label": result.label,
        }

    def export_markdown(self, path: str, top_k: int = 10) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        lines = ["# Model Rankings\n"]
        for cat_key, cat_info in RANKING_CATEGORIES.items():
            result = self.get_ranking(cat_key, top_k)
            lines.append(f"## {cat_info['label']}\n")
            if result.entries:
                lines.append(f"| Rank | Model | Score |")
                lines.append(f"|------|-------|-------|")
                for i, e in enumerate(result.entries):
                    score = getattr(e, result.metric, 0.0)
                    lines.append(f"| {i+1} | {e.model_name} | {score:.4f} |")
                lines.append("")
            else:
                lines.append("No entries.\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    def export_html(self, path: str, top_k: int = 10) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        sections = []
        for cat_key, cat_info in RANKING_CATEGORIES.items():
            result = self.get_ranking(cat_key, top_k)
            rows = ""
            if result.entries:
                for i, e in enumerate(result.entries):
                    score = getattr(e, result.metric, 0.0)
                    color = "#22c55e" if score >= 0.8 else ("#eab308" if score >= 0.5 else "#ef4444")
                    highlight = "background:#fef9c3" if i == 0 else ""
                    rows += f"<tr style=\"{highlight}\"><td>{i+1}</td><td>{e.model_name}</td><td style=\"color:{color};font-weight:600\">{score:.4f}</td></tr>"
            section = f"""<div class="category">
<h2>{cat_info['label']}</h2>
<table><thead><tr><th>Rank</th><th>Model</th><th>Score</th></tr></thead>
<tbody>{rows}</tbody></table></div>"""
            sections.append(section)
        html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Model Rankings</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:1200px;margin:0 auto;padding:20px;background:#f8fafc;color:#1e293b}}
h1{{color:#0f172a;border-bottom:3px solid #3b82f6;padding-bottom:12px}}
.category{{margin-bottom:24px}}
h2{{color:#334155;font-size:18px}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
th{{background:#1e293b;color:#fff;padding:8px 12px;font-size:12px;text-transform:uppercase}}
td{{padding:8px 12px;border-bottom:1px solid #e2e8f0;font-size:13px}}
tr:hover{{background:#f1f5f9}}
.footer{{margin-top:20px;font-size:12px;color:#94a3b8;text-align:center}}
</style>
</head>
<body>
<h1>Model Rankings</h1>
{''.join(sections)}
<div class="footer">Generated by Automation Dataset Factory V20</div>
</body>
</html>"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    def export_csv(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Category", "Rank", "Model", "Score"])
            for cat_key, cat_info in RANKING_CATEGORIES.items():
                result = self.get_ranking(cat_key)
                for i, e in enumerate(result.entries):
                    score = getattr(e, result.metric, 0.0)
                    writer.writerow([cat_info["label"], i + 1, e.model_name, f"{score:.4f}"])
        return path

    def export_json(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        all_rankings = self.get_all_rankings()
        data = {
            k: v.to_dict() for k, v in all_rankings.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        return path
