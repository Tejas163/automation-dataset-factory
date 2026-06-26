import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class StackStormParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yaml", ".yml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"action.yaml", "workflow.yaml", "rule.yaml"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".yaml", ".yml")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'pack:\s*\S+|action:\s*\d+|workflow:\s*\w+|st2', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        st2_files = [f for f in files if self.detect(f)]
        for fp in st2_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                pack = data.get("pack", "default")
                name = data.get("name", os.path.basename(fp).replace(".yaml", ""))
                wf = self._make_workflow(f"{pack}.{name}", backend="stackstorm",
                                         domain="event_driven")
                prev = wf.nodes[wf.start_node_id]

                workflow_def = data.get("workflow", {})
                if isinstance(workflow_def, dict):
                    chain = workflow_def.get("chain", [])
                    if isinstance(chain, list):
                        for step in chain:
                            step_name = step.get("name", "step")
                            step_fn = step.get("ref", step.get("function", ""))
                            step_node = Node(name=step_name, node_type=NodeType.TASK,
                                             description=f"StackStorm action: {step_fn}")
                            wf.add_node(step_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=step_node.id))

                            on_success = step.get("on-success", "")
                            if on_success:
                                on_node = Node(name=f"{step_name}_on_success",
                                               node_type=NodeType.CONDITION,
                                               description=f"On success -> {on_success}")
                                wf.add_node(on_node)
                                wf.add_edge(Edge(source_id=step_node.id, target_id=on_node.id,
                                                 edge_type=EdgeType.CONDITIONAL_TRUE))

                            on_failure = step.get("on-failure", "")
                            if on_failure:
                                err_node = Node(name=f"{step_name}_on_failure",
                                                node_type=NodeType.CATCH,
                                                description=f"On failure -> {on_failure}")
                                wf.add_node(err_node)
                                wf.add_edge(Edge(source_id=step_node.id, target_id=err_node.id,
                                                 edge_type=EdgeType.ERROR))

                            if step.get("retry"):
                                from ..ir.models import RetryConfig
                                retry = step.get("retry", {})
                                step_node.retry = RetryConfig(
                                    max_attempts=retry.get("count", 3) + 1,
                                    delay=retry.get("delay", 5) * 1000,
                                )

                            publish = step.get("publish", {})
                            if publish:
                                pub_node = Node(name=f"{step_name}_publish",
                                                node_type=NodeType.NOTIFICATION,
                                                description=f"Publish: {list(publish.keys())[:3]}")
                                wf.add_node(pub_node)
                                wf.add_edge(Edge(source_id=step_node.id, target_id=pub_node.id))

                            prev = step_node

                    tasks = workflow_def.get("tasks", {})
                    if isinstance(tasks, dict):
                        for task_name, task_def in tasks.items():
                            if isinstance(task_def, dict):
                                task_node = Node(name=task_name, node_type=NodeType.TASK,
                                                 description=f"Task: {task_def.get('action', '')}")
                                wf.add_node(task_node)
                                wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                                prev = task_node

                actions = data.get("actions", {})
                if isinstance(actions, dict):
                    action_node = Node(name="action_definitions", node_type=NodeType.PARALLEL,
                                       description=f"{len(actions)} action definitions")
                    wf.add_node(action_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=action_node.id))
                    prev = action_node

                rules = data.get("rules", {})
                if isinstance(rules, dict):
                    for rule_name, rule_def in rules.items():
                        if isinstance(rule_def, dict):
                            trigger = rule_def.get("trigger", {})
                            rule_node = Node(name=f"rule_{rule_name}", node_type=NodeType.EVENT_WAIT,
                                             description=f"Rule trigger: {trigger.get('type', '')}")
                            wf.add_node(rule_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=rule_node.id))
                            prev = rule_node

                runners = data.get("runner_type", "")
                if runners:
                    runner_node = Node(name=f"runner_{runners}", node_type=NodeType.SCRIPT,
                                       description=f"StackStorm runner: {runners}")
                    wf.add_node(runner_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=runner_node.id))
                    prev = runner_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="stackstorm",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
