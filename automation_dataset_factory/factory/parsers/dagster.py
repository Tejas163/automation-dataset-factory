import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class DagsterParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"ops.py", "jobs.py", "assets.py", "definitions.py"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith(".py"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'from\s+dagster\s+import|@op\s*\(|@job\s*\(|@asset\s*\(|@graph\s*\(', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        dagster_files = [f for f in files if self.detect(f)]
        for fp in dagster_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("dagster_pipeline", backend="dagster",
                                         domain="data_pipeline")
                prev = wf.nodes[wf.start_node_id]

                ops = re.findall(r'@op\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content)
                if not ops:
                    ops = re.findall(r'@op\s*\n\s*def\s+(\w+)', content)

                op_map = {}
                for op_name in ops:
                    op_node = Node(name=f"op_{op_name}", node_type=NodeType.TASK,
                                   description=f"Dagster op: {op_name}")
                    wf.add_node(op_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=op_node.id))
                    op_map[op_name] = op_node
                    prev = op_node

                assets = re.findall(r'@asset\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content)
                if not assets:
                    assets = re.findall(r'@asset\s*\n\s*def\s+(\w+)', content)

                for asset_name in assets:
                    asset_node = Node(name=f"asset_{asset_name}", node_type=NodeType.TASK,
                                      description=f"Dagster asset: {asset_name}")
                    wf.add_node(asset_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=asset_node.id))
                    op_map[asset_name] = asset_node
                    prev = asset_node

                dep_patterns = re.findall(r'(\w+)\s*(?:>>|<<)\s*(\w+)', content)
                for src, tgt in dep_patterns:
                    if src in op_map and tgt in op_map:
                        wf.add_edge(Edge(source_id=op_map[src].id, target_id=op_map[tgt].id))

                ins_patterns = re.findall(r'Ins\s*\{[^}]*["\'](\w+)["\'][^}]*["\'](\w+)["\']', content)
                for src, tgt in ins_patterns:
                    if src in op_map and tgt in op_map:
                        wf.add_edge(Edge(source_id=op_map[src].id, target_id=op_map[tgt].id))

                graphs = re.findall(r'@graph\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content)
                for graph_name in graphs:
                    graph_node = Node(name=f"graph_{graph_name}", node_type=NodeType.PARALLEL,
                                      description=f"Dagster graph: {graph_name}")
                    wf.add_node(graph_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=graph_node.id))
                    prev = graph_node

                jobs = re.findall(r'@job\s*\([^)]*\)\s*\n\s*def\s+(\w+)', content)
                for job_name in jobs:
                    job_node = Node(name=f"job_{job_name}", node_type=NodeType.TASK,
                                    description=f"Dagster job: {job_name}")
                    wf.add_node(job_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=job_node.id))
                    prev = job_node

                resources = re.findall(r'ResourceDefinition|resource\s*=', content)
                if resources:
                    res_node = Node(name="resources", node_type=NodeType.TASK,
                                    description="Dagster resource definitions")
                    wf.add_node(res_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=res_node.id))
                    prev = res_node

                sensors = re.findall(r'@sensor\s*\(', content)
                if sensors:
                    sens_node = Node(name="sensors", node_type=NodeType.EVENT_WAIT,
                                     description="Dagster sensors for event-driven execution")
                    wf.add_node(sens_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=sens_node.id))
                    prev = sens_node

                schedules = re.findall(r'@schedule\s*\(', content)
                if schedules:
                    sched_node = Node(name="schedules", node_type=NodeType.CRON_TRIGGER,
                                      description="Dagster scheduled runs")
                    wf.add_node(sched_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=sched_node.id))
                    prev = sched_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="dagster",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
