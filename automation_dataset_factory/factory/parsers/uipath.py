import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class UiPathParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".xaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"Main.xaml"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith(".xaml"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(2048)
            return ("Activity" in content and "x:Class" in content) or "UiPath" in content
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        xaml_files = [f for f in files if self.detect(f)]
        for fp in xaml_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                root = ET.fromstring(content)

                xaml_ns = "http://schemas.microsoft.com/winfx/2006/xaml"
                act_ns = "http://schemas.microsoft.com/netfx/2009/xaml/activities"

                class_match = re.search(r'x:Class\s*=\s*["\']([^"\']+)["\']', content)
                wf_name = class_match.group(1).split(".")[-1] if class_match else os.path.basename(fp).replace(".xaml", "")
                wf = self._make_workflow(wf_name, backend="uipath", domain="rpa")
                prev = wf.nodes[wf.start_node_id]
                activity_count = 0

                for elem in root.iter():
                    tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                    display_name = elem.get("{http://schemas.microsoft.com/netfx/2009/xaml/activities}DisplayName") or \
                                   elem.get("DisplayName") or tag

                    if tag in ("Sequence", "Flowchart", "StateMachine"):
                        seq_node = Node(name=display_name, node_type=NodeType.TASK,
                                        description=f"UiPath {tag}: {display_name}")
                        wf.add_node(seq_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=seq_node.id))
                        prev = seq_node
                        activity_count += 1

                    elif tag in ("WriteLine", "LogMessage"):
                        log_node = Node(name=display_name, node_type=NodeType.NOTIFICATION,
                                        description=f"Log: {display_name}")
                        wf.add_node(log_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=log_node.id))
                        prev = log_node
                        activity_count += 1

                    elif tag in ("If", "Condition", "Switch"):
                        cond_node = Node(name=display_name, node_type=NodeType.CONDITION,
                                         description=f"Condition: {display_name}")
                        wf.add_node(cond_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=cond_node.id))
                        prev = cond_node
                        activity_count += 1

                    elif tag in ("ForEach", "While", "DoWhile"):
                        loop_node = Node(name=display_name, node_type=NodeType.LOOP,
                                         description=f"Loop: {display_name}")
                        wf.add_node(loop_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=loop_node.id))
                        prev = loop_node
                        activity_count += 1

                    elif tag in ("Parallel", "ParallelForEach"):
                        par_node = Node(name=display_name, node_type=NodeType.PARALLEL,
                                        description=f"Parallel: {display_name}")
                        wf.add_node(par_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=par_node.id))
                        prev = par_node
                        activity_count += 1

                    elif tag in ("InvokeWorkflowFile", "InvokeWorkflow", "InvokeCode"):
                        invoke_node = Node(name=display_name, node_type=NodeType.SUBFLOW,
                                           description=f"Invoke: {display_name}")
                        wf.add_node(invoke_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=invoke_node.id))
                        prev = invoke_node
                        activity_count += 1

                    elif tag in ("HttpClient", "HttpRequest"):
                        http_node = Node(name=display_name, node_type=NodeType.API,
                                         description=f"HTTP: {display_name}")
                        wf.add_node(http_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=http_node.id))
                        prev = http_node
                        activity_count += 1

                    elif tag in ("GetRobotCredential", "GetCredential"):
                        cred_node = Node(name=display_name, node_type=NodeType.TASK,
                                         description=f"Credential: {display_name}")
                        wf.add_node(cred_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=cred_node.id))
                        prev = cred_node
                        activity_count += 1

                    elif tag in ("TryCatch", "Catch", "Throw"):
                        err_node = Node(name=display_name, node_type=NodeType.TRY,
                                        description=f"Error handling: {display_name}")
                        wf.add_node(err_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=err_node.id))
                        prev = err_node
                        activity_count += 1

                    elif tag in ("RetryScope", "Retry"):
                        from ..ir.models import RetryConfig
                        retry_node = Node(name=display_name, node_type=NodeType.RETRY,
                                          description=f"Retry scope: {display_name}")
                        retry_node.retry = RetryConfig(max_attempts=3)
                        wf.add_node(retry_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=retry_node.id))
                        prev = retry_node
                        activity_count += 1

                    elif tag in ("Delay",):
                        from ..ir.models import TimeoutConfig
                        delay_node = Node(name=display_name, node_type=NodeType.TIMEOUT,
                                          description=f"Delay: {display_name}")
                        delay_node.timeout = TimeoutConfig(duration_ms=5000)
                        wf.add_node(delay_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=delay_node.id))
                        prev = delay_node
                        activity_count += 1

                    elif tag in ("Assign",):
                        assign_node = Node(name=display_name, node_type=NodeType.TASK,
                                           description=f"Variable assignment")
                        wf.add_node(assign_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=assign_node.id))
                        prev = assign_node
                        activity_count += 1

                if activity_count > 0:
                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                    yield ParseResult(workflow=wf, technology="uipath",
                                      confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
