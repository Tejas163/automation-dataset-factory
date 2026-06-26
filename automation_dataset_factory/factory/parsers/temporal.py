import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class TemporalParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py", ".ts", ".js", ".go"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".py", ".ts", ".js", ".go")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'@workflow\.defn|workflow\.Run|@workflow\b', content) or
                        re.search(r'from\s+temporalio\.workflow\s+import', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        temporal_files = [f for f in files if self.detect(f)]
        for fp in temporal_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf_name_match = re.search(r'@workflow\.defn\s*\(\s*name\s*=\s*["\']([^"\']+)["\']', content)
                wf_name = wf_name_match.group(1) if wf_name_match else "temporal_workflow"
                wf = self._make_workflow(wf_name, backend="temporal", domain="workflow_orchestration")
                prev = wf.nodes[wf.start_node_id]

                activities = re.findall(r'@activity\.defn\s*\n\s*(?:async\s+)?def\s+(\w+)', content)
                all_activities = activities

                wf_methods = re.findall(r'@workflow\.defn[\s\S]*?def\s+(\w+)', content)
                for method in wf_methods:
                    method_node = Node(name=f"workflow_{method}", node_type=NodeType.TASK,
                                       description=f"Temporal workflow method: {method}")
                    wf.add_node(method_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=method_node.id))
                    prev = method_node

                activity_calls = re.findall(r'(?:await\s+)?(\w+)\.execute\(|await\s+execute_activity\(["\'](\w+)', content)
                activity_names = set()
                for call in activity_calls:
                    for part in call:
                        if part:
                            activity_names.add(part)

                for act_name in sorted(activity_names):
                    act_node = Node(name=f"activity_{act_name}", node_type=NodeType.TASK,
                                    description=f"Temporal activity: {act_name}")
                    wf.add_node(act_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=act_node.id))
                    prev = act_node

                for act_name in all_activities:
                    if act_name not in activity_names:
                        act_node = Node(name=f"activity_def_{act_name}", node_type=NodeType.SCRIPT,
                                        description=f"Activity definition: {act_name}")
                        wf.add_node(act_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=act_node.id))
                        prev = act_node

                retry_opts = re.search(r'retry\s*=\s*{', content)
                if retry_opts:
                    from ..ir.models import RetryConfig
                    prev.retry = RetryConfig(max_attempts=5, strategy=RetryConfig.strategy.__class__())
                    prev.retry.strategy = prev.retry.strategy.__class__()

                timeouts = re.search(r'(start_to_close_timeout|schedule_to_close_timeout)\s*=\s*(\d+)', content)
                if timeouts:
                    from ..ir.models import TimeoutConfig
                    prev.timeout = TimeoutConfig(duration_ms=int(timeouts.group(2)) * 1000)

                if "set_promise" in content or "promise" in content:
                    par_node = Node(name="parallel_activities", node_type=NodeType.PARALLEL,
                                    description="Parallel activity execution")
                    wf.add_node(par_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=par_node.id))
                    prev = par_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="temporal",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
