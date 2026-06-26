import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class LangGraphParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py", ".ts", ".js"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".py", ".ts", ".js")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'StateGraph|StateGraph\b|Graph\b', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        lg_files = [f for f in files if self.detect(f)]
        for fp in lg_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("langgraph_workflow", backend="langgraph",
                                         domain="ai_workflow")
                prev = wf.nodes[wf.start_node_id]

                graph_nodes = re.findall(r'(?:\.add_node\s*\(\s*["\'](\w+)["\']|@node\s*\n\s*(?:async\s+)?def\s+(\w+))', content)
                node_names = [n[0] or n[1] for n in graph_nodes if any(n)]

                simple_nodes = re.findall(r'\.add_node\s*\(\s*["\']([^"\']+)["\']', content)
                if simple_nodes:
                    node_names = list(set(node_names + simple_nodes))

                for node_name in node_names:
                    graph_node = Node(name=f"graph_node_{node_name}", node_type=NodeType.TASK,
                                      description=f"LangGraph node: {node_name}")
                    wf.add_node(graph_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=graph_node.id))
                    prev = graph_node

                edges_found = re.findall(r'\.add_edge\s*\(\s*["\']([^"\']+)["\']\s*,\s*["\']([^"\']+)["\']', content)
                for src, tgt in edges_found:
                    src_node = next((n for nid, n in wf.nodes.items()
                                     if n.name.endswith(src)), None)
                    tgt_node = next((n for nid, n in wf.nodes.items()
                                     if n.name.endswith(tgt)), None)
                    if src_node and tgt_node:
                        wf.add_edge(Edge(source_id=src_node.id, target_id=tgt_node.id,
                                         edge_type=EdgeType.SEQUENCE))

                conditional = re.findall(r'\.add_conditional_edges\s*\(\s*["\']([^"\']+)["\'].*?(?:path|router)\s*=\s*(\w+)', content)
                for cond_src, cond_fn in conditional:
                    src_node = next((n for nid, n in wf.nodes.items()
                                     if n.name.endswith(cond_src)), None)
                    if src_node:
                        cond_node = Node(name=f"conditional_{cond_fn}",
                                         node_type=NodeType.SWITCH,
                                         description=f"Conditional routing: {cond_fn}")
                        wf.add_node(cond_node)
                        wf.add_edge(Edge(source_id=src_node.id, target_id=cond_node.id))

                state_def = re.search(r'class\s+(\w+State)\b', content)
                if state_def:
                    state_node = Node(name="state_schema", node_type=NodeType.TASK,
                                      description=f"State schema: {state_def.group(1)}")
                    wf.add_node(state_node)
                    wf.add_edge(Edge(source_id=wf.nodes[wf.start_node_id].id, target_id=state_node.id))

                checkpointers = re.findall(r'\.compile\s*\(\s*checkpointer\s*=', content)
                if checkpointers:
                    check_node = Node(name="state_checkpointer", node_type=NodeType.TASK,
                                      description="State persistence via checkpointer")
                    wf.add_node(check_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=check_node.id))
                    prev = check_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="langgraph",
                                  confidence=0.8, raw_content=content, file_path=fp)
            except Exception:
                continue
