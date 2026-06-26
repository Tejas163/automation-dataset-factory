import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class RobocorpParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".robot", ".yaml", ".yml", ".py"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"robot.yaml", "conda.yaml", "tasks.robot"}

    def detect(self, file_path: str) -> bool:
        basename = os.path.basename(file_path).lower()
        if basename in ("robot.yaml", "tasks.robot", "conda.yaml"):
            return True
        if file_path.endswith(".robot"):
            return True
        if file_path.endswith((".yaml", ".yml")):
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read(1024)
                return bool(re.search(r'tasks:\s*|robotType:|robot:|Robocorp', content))
            except Exception:
                pass
        return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        robot_files = [f for f in files if self.detect(f)]

        robot_yaml = None
        for fp in robot_files:
            if os.path.basename(fp).lower() == "robot.yaml":
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        robot_yaml = yaml.safe_load(f)
                except Exception:
                    pass
                break

        tasks_config = {}
        if robot_yaml and isinstance(robot_yaml, dict):
            for key in ("tasks", "Tasks"):
                tasks_data = robot_yaml.get(key, {})
                if isinstance(tasks_data, dict):
                    tasks_config.update(tasks_data)

        for fp in robot_files:
            if not fp.endswith(".robot") and os.path.basename(fp).lower() != "tasks.robot":
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("robocorp_automation", backend="robocorp", domain="rpa")
                prev = wf.nodes[wf.start_node_id]

                tasks = re.findall(r'^\*\*\*\s*Tasks\s*\*\*\*', content, re.MULTILINE)
                keywords = re.findall(r'^\*\*\*\s*Keywords\s*\*\*\*', content, re.MULTILINE)
                settings = re.findall(r'^\*\*\*\s*Settings\s*\*\*\*', content, re.MULTILINE)
                variables = re.findall(r'^\*\*\*\s*Variables\s*\*\*\*', content, re.MULTILINE)

                if settings:
                    settings_node = Node(name="settings_imports", node_type=NodeType.TASK,
                                         description="Robot Framework settings and library imports")
                    wf.add_node(settings_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=settings_node.id))
                    prev = settings_node

                if variables:
                    var_node = Node(name="variable_definitions", node_type=NodeType.TASK,
                                    description="Robot Framework variable definitions")
                    wf.add_node(var_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=var_node.id))
                    prev = var_node

                task_blocks = re.findall(r'^(\w+(?:\s+\w+)*)\s*\n((?:\s+[^\n]*\n)*)', content, re.MULTILINE)
                for task_name, task_body in task_blocks:
                    if task_name.startswith("*") or not task_body.strip():
                        continue
                    task_node = Node(name=f"task_{task_name.strip()}", node_type=NodeType.TASK,
                                     description=f"Robot task: {task_name.strip()}")
                    wf.add_node(task_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))

                    step_lines = task_body.strip().split("\n")
                    for step_line in step_lines:
                        step_line = step_line.strip()
                        if step_line and not step_line.startswith("["):
                            step_node = Node(name=f"step_{task_name.strip()}_{step_lines.index(step_line)}",
                                             node_type=NodeType.SCRIPT,
                                             description=step_line[:80],
                                             script_content=step_line)
                            wf.add_node(step_node)
                            wf.add_edge(Edge(source_id=task_node.id, target_id=step_node.id))

                    if "Wait Until" in task_body or "Wait For" in task_body:
                        from ..ir.models import TimeoutConfig
                        task_node.timeout = TimeoutConfig(duration_ms=60000)
                    if "Retry" in task_body:
                        from ..ir.models import RetryConfig
                        task_node.retry = RetryConfig(max_attempts=3)

                    prev = task_node

                keyword_blocks = re.findall(r'^(\w+(?:\s+\w+)*)\s*\n((?:\s+[^\n]*\n)*)', content, re.MULTILINE)
                kw_count = 0
                for kw_name, kw_body in keyword_blocks:
                    if kw_name.strip().startswith("*") or not kw_body.strip():
                        continue
                    kw_node = Node(name=f"keyword_{kw_name.strip()}", node_type=NodeType.SUBFLOW,
                                   description=f"Robot keyword: {kw_name.strip()}")
                    wf.add_node(kw_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=kw_node.id))
                    kw_count += 1
                    if kw_count <= 3:
                        prev = kw_node

                if not tasks_config:
                    tasks_config = robot_yaml.get("Tasks", {}) if robot_yaml else {}
                for task_name, task_info in tasks_config.items():
                    if isinstance(task_info, dict):
                        shell_cmd = task_info.get("shell", task_info.get("command", ""))
                        if shell_cmd:
                            cmd_node = Node(name=f"shell_{task_name}", node_type=NodeType.SCRIPT,
                                            description=f"Shell command: {shell_cmd[:60]}",
                                            script_content=shell_cmd)
                            wf.add_node(cmd_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=cmd_node.id))
                            prev = cmd_node

                artifact_paths = robot_yaml.get("artifacts", []) if robot_yaml else []
                if artifact_paths:
                    art_node = Node(name="artifacts", node_type=NodeType.FILESYSTEM,
                                    description=f"Artifact paths: {artifact_paths}")
                    wf.add_node(art_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=art_node.id))
                    prev = art_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="robocorp",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
