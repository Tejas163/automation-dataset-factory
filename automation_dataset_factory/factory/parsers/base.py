import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set

from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType, WorkflowMetadata


@dataclass
class ParseResult:
    workflow: Workflow
    technology: str
    confidence: float
    raw_content: str = ""
    file_path: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseParser(ABC):
    @staticmethod
    @abstractmethod
    def extensions() -> Set[str]:
        ...

    @staticmethod
    @abstractmethod
    def filenames() -> Set[str]:
        ...

    def detect(self, file_path: str) -> bool:
        ext_match = any(file_path.endswith(ext) for ext in self.extensions())
        name_match = os.path.basename(file_path) in self.filenames()
        return ext_match or name_match

    @abstractmethod
    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        ...

    def _make_workflow(self, name: str, domain: str = "", backend: str = "",
                       description: str = "") -> Workflow:
        wf = Workflow()
        wf.metadata = WorkflowMetadata(
            name=name,
            domain=domain or "infrastructure",
            backend=backend,
            description=description or f"Parsed {backend} workflow from repository",
        )
        start = Node(name="Start", node_type=NodeType.START)
        end = Node(name="End", node_type=NodeType.END)
        wf.add_node(start)
        wf.add_node(end)
        wf.start_node_id = start.id
        wf.end_node_ids = [end.id]
        return wf

    def _add_task(self, workflow: Workflow, name: str, node_type: NodeType = NodeType.TASK,
                  prev_node: Optional[Node] = None, description: str = "") -> Node:
        node = Node(name=name, node_type=node_type, description=description)
        workflow.add_node(node)
        if prev_node:
            workflow.add_edge(Edge(source_id=prev_node.id, target_id=node.id))
        return node



