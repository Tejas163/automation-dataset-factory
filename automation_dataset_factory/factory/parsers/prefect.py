import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class PrefectParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"flows.py", "flow.py"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith(".py"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'from\s+prefect\s+import\s+flow|@flow\s*\(|@task\s*\(', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        prefect_files = [f for f in files if self.detect(f)]
        for fp in prefect_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                flows = re.findall(r'@flow\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content, re.MULTILINE)
                if not flows:
                    flows = re.findall(r'def\s+(\w+)_flow\b', content)
                if not flows:
                    flows = [os.path.basename(fp).replace(".py", "")]
                for flow_name in flows:
                    wf = self._make_workflow(f"prefect_{flow_name}", backend="prefect",
                                             domain="data_pipeline")
                    prev = wf.nodes[wf.start_node_id]

                    tasks = re.findall(r'@task\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content)
                    if not tasks:
                        tasks = re.findall(r'@task\s*\n\s*def\s+(\w+)', content)

                    task_map = {}
                    for task_name in tasks:
                        task_node = Node(name=f"task_{task_name}", node_type=NodeType.TASK,
                                         description=f"Prefect task: {task_name}")
                        wf.add_node(task_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                        task_map[task_name] = task_node
                        prev = task_node

                    cache_keys = re.findall(r'cache_key_fn\s*=\s*(\w+)', content)
                    if cache_keys:
                        for task_name in tasks[:1]:
                            if task_name in task_map:
                                task_map[task_name].metadata["cache_key"] = cache_keys[0]

                    retries = re.findall(r'retries\s*=\s*(\d+)', content)
                    if retries:
                        from ..ir.models import RetryConfig
                        for i, task_name in enumerate(tasks[:len(retries)]):
                            if task_name in task_map:
                                task_map[task_name].retry = RetryConfig(
                                    max_attempts=int(retries[i]) + 1
                                )

                    timeouts = re.findall(r'timeout_seconds\s*=\s*(\d+)', content)
                    if timeouts:
                        from ..ir.models import TimeoutConfig
                        for i, task_name in enumerate(tasks[:len(timeouts)]):
                            if task_name in task_map:
                                task_map[task_name].timeout = TimeoutConfig(
                                    duration_ms=int(timeouts[i]) * 1000
                                )

                    subflows = re.findall(r'@flow[\s\S]*?def\s+(\w+)_flow', content)
                    for sf in subflows:
                        if sf not in flows:
                            sf_node = Node(name=f"subflow_{sf}", node_type=NodeType.SUBFLOW,
                                           description=f"Prefect subflow: {sf}")
                            wf.add_node(sf_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=sf_node.id))
                            prev = sf_node

                    flow_runs = re.findall(r'flow\.from_source|serve\s*\(', content)
                    if flow_runs:
                        deploy_node = Node(name="deployment", node_type=NodeType.API,
                                           description="Prefect deployment configuration")
                        wf.add_node(deploy_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=deploy_node.id))
                        prev = deploy_node

                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                    yield ParseResult(workflow=wf, technology="prefect",
                                      confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
