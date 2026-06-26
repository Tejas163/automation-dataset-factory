import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class GitLabCIParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {".gitlab-ci.yml"}

    def detect(self, file_path: str) -> bool:
        if os.path.basename(file_path) == ".gitlab-ci.yml":
            return True
        return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        ci_files = [f for f in files if os.path.basename(f) == ".gitlab-ci.yml"]
        for fp in ci_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                wf = self._make_workflow("gitlab_ci_pipeline", backend="gitlab_ci", domain="ci_cd")
                prev = wf.nodes[wf.start_node_id]

                stages = data.get("stages", [])
                stage_map = {}
                for stage_name in stages:
                    stage_node = Node(name=f"stage_{stage_name}", node_type=NodeType.PARALLEL,
                                      description=f"Stage: {stage_name}")
                    wf.add_node(stage_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=stage_node.id))
                    stage_map[stage_name] = stage_node
                    prev = stage_node

                for job_name, job_data in data.items():
                    if not isinstance(job_data, dict) or job_name.startswith("."):
                        continue
                    if job_name in ("stages", "variables", "cache", "default", "include", "before_script",
                                    "after_script", "image", "services", "tags", "workflow"):
                        continue
                    stage = job_data.get("stage", stages[0] if stages else "build")
                    job_node = Node(name=job_name, node_type=NodeType.TASK,
                                    description=f"Job: {job_name}")
                    wf.add_node(job_node)

                    if stage in stage_map:
                        wf.add_edge(Edge(source_id=stage_map[stage].id, target_id=job_node.id))

                    needs = job_data.get("needs", [])
                    if isinstance(needs, list):
                        for need in needs:
                            need_name = need if isinstance(need, str) else need.get("job", "")
                            if need_name in wf.nodes:
                                wf.add_edge(Edge(source_id=wf.nodes[need_name].id,
                                                 target_id=job_node.id,
                                                 edge_type=EdgeType.CONDITIONAL_TRUE))

                    script = job_data.get("script", [])
                    if isinstance(script, list):
                        for i, cmd in enumerate(script):
                            step_node = Node(name=f"{job_name}_step_{i}",
                                             node_type=NodeType.SCRIPT,
                                             description=str(cmd),
                                             script_content=str(cmd))
                            wf.add_node(step_node)
                            wf.add_edge(Edge(source_id=job_node.id, target_id=step_node.id))

                    if job_data.get("rules"):
                        for rule in job_data.get("rules", []):
                            if isinstance(rule, dict) and rule.get("if"):
                                cond_node = Node(name=f"{job_name}_condition",
                                                 node_type=NodeType.CONDITION,
                                                 description=str(rule.get("if", "")))
                                wf.add_node(cond_node)
                                wf.add_edge(Edge(source_id=job_node.id, target_id=cond_node.id))

                    if job_data.get("retry"):
                        from ..ir.models import RetryConfig
                        max_retries = job_data["retry"]
                        if isinstance(max_retries, dict):
                            max_retries = max_retries.get("max", 1)
                        job_node.retry = RetryConfig(max_attempts=int(max_retries) + 1)
                        job_node.retry.retryable_errors = ["job_timeout", "runner_system_failure"]
                    elif isinstance(job_data.get("retry"), int):
                        job_node.retry = RetryConfig(max_attempts=job_data["retry"] + 1)

                    if job_data.get("timeout"):
                        from ..ir.models import TimeoutConfig
                        timeout_str = str(job_data["timeout"])
                        ms = 3600000
                        if timeout_str.endswith("h"):
                            ms = int(float(timeout_str[:-1]) * 3600000)
                        elif timeout_str.endswith("m"):
                            ms = int(float(timeout_str[:-1]) * 60000)
                        elif timeout_str.endswith("s"):
                            ms = int(float(timeout_str[:-1]) * 1000)
                        job_node.timeout = TimeoutConfig(duration_ms=ms)

                    if job_data.get("parallel"):
                        par_val = job_data["parallel"]
                        par_count = par_val if isinstance(par_val, int) else par_val.get("jobs", 2)
                        from ..ir.models import ParallelConfig, ParallelType
                        job_node.parallel = ParallelConfig(
                            parallel_type=ParallelType.DYNAMIC_FAN_OUT,
                            max_concurrency=int(par_count)
                        )

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="gitlab_ci",
                                  confidence=0.95, raw_content=content, file_path=fp)
            except Exception:
                continue
