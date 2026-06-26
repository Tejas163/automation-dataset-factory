import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class AnsibleParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".yml", ".yaml")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            if not re.search(r'---', content):
                return False
            return bool(re.search(r'hosts:\s*\S+', content) or re.search(r'become:\s*(yes|true)', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        for fp in files:
            if not fp.endswith((".yml", ".yaml")):
                continue
            if not self.detect(fp):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                docs = list(yaml.safe_load_all(content))
                for doc_idx, doc in enumerate(docs):
                    if not doc or not isinstance(doc, dict):
                        continue
                    if "hosts" not in doc and "tasks" not in doc:
                        continue
                    name = doc.get("name", f"ansible_playbook_{doc_idx}")
                    wf = self._make_workflow(name, backend="ansible", domain="infrastructure")
                    prev = wf.nodes[wf.start_node_id]

                    hosts = doc.get("hosts", "all")
                    host_node = Node(name=f"hosts_{hosts}", node_type=NodeType.TASK,
                                     description=f"Target hosts: {hosts}")
                    wf.add_node(host_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=host_node.id))

                    if doc.get("become"):
                        become_node = Node(name="become_privilege_escalation",
                                           node_type=NodeType.TASK,
                                           description="Privilege escalation via become")
                        wf.add_node(become_node)
                        wf.add_edge(Edge(source_id=host_node.id, target_id=become_node.id))
                        prev = become_node
                    else:
                        prev = host_node

                    vars_data = doc.get("vars", {})
                    if isinstance(vars_data, dict) and vars_data:
                        var_node = Node(name="set_variables", node_type=NodeType.TASK,
                                        description=f"Set {len(vars_data)} variables")
                        wf.add_node(var_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=var_node.id))
                        prev = var_node

                    pre_tasks = doc.get("pre_tasks", [])
                    if isinstance(pre_tasks, list):
                        for task in pre_tasks:
                            task_node = self._ansible_task_to_node(task)
                            wf.add_node(task_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                            if task.get("when"):
                                cond_node = Node(name=f"{task.get('name', 'task')}_condition",
                                                 node_type=NodeType.CONDITION,
                                                 description=str(task["when"]))
                                wf.add_node(cond_node)
                                wf.add_edge(Edge(source_id=task_node.id, target_id=cond_node.id))
                            prev = task_node

                    roles = doc.get("roles", [])
                    if isinstance(roles, list):
                        for role in roles:
                            role_name = role if isinstance(role, str) else role.get("role", "role")
                            role_node = Node(name=f"role_{role_name}", node_type=NodeType.SUBFLOW,
                                             description=f"Ansible role: {role_name}")
                            wf.add_node(role_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=role_node.id))
                            prev = role_node

                    tasks = doc.get("tasks", [])
                    if isinstance(tasks, list):
                        for task in tasks:
                            task_node = self._ansible_task_to_node(task)
                            wf.add_node(task_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                            if task.get("when"):
                                cond_node = Node(name=f"{task.get('name', 'task')}_condition",
                                                 node_type=NodeType.CONDITION,
                                                 description=str(task["when"]))
                                wf.add_node(cond_node)
                                wf.add_edge(Edge(source_id=task_node.id, target_id=cond_node.id))
                            if task.get("loop") or task.get("with_items"):
                                from ..ir.models import LoopConfig, LoopType
                                loop_items = task.get("loop") or task.get("with_items", [])
                                task_node.loop = LoopConfig(
                                    loop_type=LoopType.FOR_EACH,
                                    collection=str(loop_items)[:200],
                                    variable="item"
                                )
                            if task.get("retries"):
                                from ..ir.models import RetryConfig
                                task_node.retry = RetryConfig(
                                    max_attempts=int(task["retries"]) + 1,
                                    delay=task.get("delay", 5)
                                )
                            if task.get("until"):
                                from ..ir.models import RetryConfig
                                task_node.retry = RetryConfig(
                                    max_attempts=10,
                                    retryable_errors=[str(task.get("until", ""))]
                                )
                            if task.get("throttle"):
                                from ..ir.models import ParallelConfig, ParallelType
                                task_node.parallel = ParallelConfig(
                                    parallel_type=ParallelType.FAN_OUT_WAIT_ALL,
                                    max_concurrency=int(task["throttle"])
                                )
                            prev = task_node

                    post_tasks = doc.get("post_tasks", [])
                    if isinstance(post_tasks, list):
                        for task in post_tasks:
                            task_node = self._ansible_task_to_node(task)
                            wf.add_node(task_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                            prev = task_node

                    handlers = doc.get("handlers", [])
                    if isinstance(handlers, list) and handlers:
                        handler_node = Node(name="handlers", node_type=NodeType.PARALLEL,
                                            description="Notification handlers")
                        wf.add_node(handler_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=handler_node.id))
                        for handler in handlers:
                            h_node = self._ansible_task_to_node(handler or {})
                            wf.add_node(h_node)
                            wf.add_edge(Edge(source_id=handler_node.id, target_id=h_node.id))

                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                    yield ParseResult(workflow=wf, technology="ansible",
                                      confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue

    def _ansible_task_to_node(self, task: dict) -> Node:
        if not isinstance(task, dict):
            return Node(name="task", node_type=NodeType.TASK)
        task_name = task.get("name", "")
        module_keys = [k for k in task if k not in ("name", "when", "loop", "with_items", "retries",
                                                      "delay", "until", "throttle", "register",
                                                      "ignore_errors", "notify", "tags", "become")]
        module_name = module_keys[0] if module_keys else "command"
        module_args = task.get(module_name, "")
        return Node(name=task_name or module_name, node_type=NodeType.SCRIPT,
                    description=f"Ansible: {module_name}",
                    script_content=str(module_args)[:512])
