import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class GitHubActionsParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".yml", ".yaml")):
            return False
        if ".github/workflows" not in file_path.replace("\\", "/"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(2048)
            return "on:" in content or "name:" in content
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        gh_files = [f for f in files if ".github" in f.replace("\\", "/")
                    and "/workflows/" in f.replace("\\", "/")
                    and f.endswith((".yml", ".yaml"))]
        for fp in gh_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                wf_name = data.get("name", os.path.basename(fp))
                wf = self._make_workflow(wf_name, backend="github_actions",
                                         domain="ci_cd")
                prev = wf.nodes[wf.start_node_id]

                jobs = data.get("jobs", {})
                if isinstance(jobs, dict):
                    for job_name, job_data in jobs.items():
                        job_desc = f"Job: {job_name}"
                        job_node = Node(name=job_name, node_type=NodeType.TASK,
                                        description=job_desc)
                        wf.add_node(job_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=job_node.id))

                        needs = job_data.get("needs", [])
                        if isinstance(needs, list) and needs:
                            for need_name in needs:
                                need_node = wf.nodes.get(need_name)
                                if need_node:
                                    wf.add_edge(Edge(source_id=need_node.id,
                                                     target_id=job_node.id,
                                                     edge_type=EdgeType.CONDITIONAL_TRUE))

                        steps = job_data.get("steps", [])
                        if isinstance(steps, list):
                            for step in steps:
                                step_name = step.get("name", f"step_{steps.index(step)}")
                                step_node = Node(name=f"{job_name}_{step_name}",
                                                 node_type=NodeType.SCRIPT,
                                                 description=step.get("run", "") or step.get("uses", ""),
                                                 script_content=str(step.get("run", "")))
                                wf.add_node(step_node)
                                wf.add_edge(Edge(source_id=job_node.id,
                                                 target_id=step_node.id))

                                if step.get("if"):
                                    cond_node = Node(name=f"{step_name}_condition",
                                                     node_type=NodeType.CONDITION,
                                                     description=str(step.get("if", "")))
                                    wf.add_node(cond_node)
                                    wf.add_edge(Edge(source_id=step_node.id,
                                                     target_id=cond_node.id))

                        if job_data.get("strategy"):
                            strategy = job_data.get("strategy", {})
                            matrix = strategy.get("matrix", {})
                            if matrix:
                                matrix_node = Node(name=f"{job_name}_matrix",
                                                   node_type=NodeType.PARALLEL,
                                                   description=f"Matrix: {list(matrix.keys())}")
                                wf.add_node(matrix_node)
                                wf.add_edge(Edge(source_id=job_node.id,
                                                 target_id=matrix_node.id))
                        prev = job_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="github_actions",
                                  confidence=0.95, raw_content=content, file_path=fp)
            except Exception:
                continue
