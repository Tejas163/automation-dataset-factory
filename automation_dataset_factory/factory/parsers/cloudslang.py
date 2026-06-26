import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class CloudSlangParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".sl", ".sl.yaml", ".yaml", ".yml"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if file_path.endswith(".sl") or file_path.endswith(".sl.yaml"):
            return True
        if file_path.endswith((".yaml", ".yml")):
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read(4096)
                return re.search(r'namespace:\s*\S+', content) and re.search(r'workflow:', content)
            except Exception:
                pass
        return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        sl_files = [f for f in files if self.detect(f)]
        for fp in sl_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                wf_name = data.get("namespace", os.path.basename(fp))
                wf = self._make_workflow(wf_name, backend="cloudslang")
                prev = wf.nodes[wf.start_node_id]

                workflows = data.get("workflow", {})
                if isinstance(workflows, dict):
                    for step_name, step_data in workflows.items():
                        if isinstance(step_data, dict):
                            desc = step_data.get("description", "")
                            node = Node(name=step_name, node_type=NodeType.TASK,
                                        description=desc)
                            wf.add_node(node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=node.id))

                            do = step_data.get("do", {})
                            if isinstance(do, dict):
                                for action_name, action_data in do.items():
                                    act_node = Node(name=f"{step_name}_{action_name}",
                                                    node_type=NodeType.SCRIPT,
                                                    script_content=str(action_data))
                                    wf.add_node(act_node)
                                    wf.add_edge(Edge(source_id=node.id, target_id=act_node.id))

                            if step_data.get("on_failure"):
                                err_node = Node(name=f"{step_name}_error", node_type=NodeType.CATCH,
                                                description="Error handler")
                                wf.add_node(err_node)
                                wf.add_edge(Edge(source_id=node.id, target_id=err_node.id,
                                                 edge_type=EdgeType.ERROR))
                                prev = node
                            elif step_data.get("navigate"):
                                nav_node = Node(name=f"{step_name}_navigate", node_type=NodeType.SWITCH)
                                wf.add_node(nav_node)

                            prev = node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="cloudslang",
                                  confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
