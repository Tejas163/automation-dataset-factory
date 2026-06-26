import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class AzureDevOpsParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"azure-pipelines.yml", "azure-pipelines.yaml"}

    def detect(self, file_path: str) -> bool:
        basename = os.path.basename(file_path).lower()
        return basename in ("azure-pipelines.yml", "azure-pipelines.yaml")

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        az_files = [f for f in files if os.path.basename(f).lower()
                    in ("azure-pipelines.yml", "azure-pipelines.yaml")]
        for fp in az_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                wf = self._make_workflow("azure_pipeline", backend="azure_devops", domain="ci_cd")
                prev = wf.nodes[wf.start_node_id]

                trigger = data.get("trigger", {})
                if trigger:
                    trig_node = Node(name="trigger", node_type=NodeType.CRON_TRIGGER,
                                     description=f"Trigger: {trigger}")
                    wf.add_node(trig_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=trig_node.id))
                    prev = trig_node

                stages = data.get("stages", [])
                if not stages:
                    stages_data = {}
                    for key in data:
                        if key not in ("trigger", "pool", "variables", "name", "resources",
                                       "parameters", "schedules", "extends"):
                            stages_data[key] = data[key]
                    stages = [{"stage": "__main__", "jobs": stages_data}]

                for stage_data in stages:
                    if not isinstance(stage_data, dict):
                        continue
                    stage_name = stage_data.get("stage", "default_stage")
                    stage_node = Node(name=f"stage_{stage_name}", node_type=NodeType.PARALLEL,
                                      description=f"Stage: {stage_name}")
                    wf.add_node(stage_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=stage_node.id))
                    prev = stage_node

                    jobs = stage_data.get("jobs", [])
                    if not isinstance(jobs, list):
                        jobs = [jobs]
                    if isinstance(jobs, dict):
                        jobs = [{"job": k, **v} for k, v in jobs.items()] if isinstance(jobs, dict) else []

                    for job_data in jobs:
                        if not isinstance(job_data, dict):
                            continue
                        job_name = job_data.get("job") or job_data.get("deployment") or "job"
                        job_node = Node(name=job_name, node_type=NodeType.TASK,
                                        description=f"Azure job: {job_name}")
                        wf.add_node(job_node)
                        wf.add_edge(Edge(source_id=stage_node.id, target_id=job_node.id))

                        depends_on = job_data.get("dependsOn", [])
                        if isinstance(depends_on, str):
                            depends_on = [depends_on]
                        for dep in depends_on:
                            if dep in wf.nodes:
                                wf.add_edge(Edge(source_id=wf.nodes[dep].id,
                                                 target_id=job_node.id,
                                                 edge_type=EdgeType.CONDITIONAL_TRUE))

                        steps = job_data.get("steps", [])
                        if isinstance(steps, dict):
                            steps = [{"script": k, **v} for k, v in steps.items()]

                        if isinstance(steps, list):
                            for step in steps:
                                if isinstance(step, str):
                                    step = {"script": step}
                                step_name = step.get("displayName", step.get("script", "")[:40] or "step")
                                step_node = Node(name=step_name, node_type=NodeType.SCRIPT,
                                                 description=str(step.get("displayName", "")),
                                                 script_content=str(step.get("script", "") or
                                                                     step.get("task", "")))
                                wf.add_node(step_node)
                                wf.add_edge(Edge(source_id=job_node.id, target_id=step_node.id))

                                condition = step.get("condition", "")
                                if condition:
                                    cond_node = Node(name=f"{step_name}_condition",
                                                     node_type=NodeType.CONDITION,
                                                     description=str(condition))
                                    wf.add_node(cond_node)
                                    wf.add_edge(Edge(source_id=step_node.id, target_id=cond_node.id))

                        if job_data.get("strategy"):
                            strategy = job_data["strategy"]
                            if isinstance(strategy, dict) and strategy.get("matrix"):
                                matrix_node = Node(name=f"{job_name}_matrix",
                                                   node_type=NodeType.PARALLEL,
                                                   description="Matrix strategy")
                                wf.add_node(matrix_node)
                                wf.add_edge(Edge(source_id=job_node.id, target_id=matrix_node.id))

                        if job_data.get("timeoutInMinutes"):
                            from ..ir.models import TimeoutConfig
                            job_node.timeout = TimeoutConfig(
                                duration_ms=int(job_data["timeoutInMinutes"]) * 60000
                            )

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="azure_devops",
                                  confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
