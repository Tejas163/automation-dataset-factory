from abc import ABC, abstractmethod
from typing import Any, List, Optional
from .models import Workflow, Node, Edge


class IRVisitor(ABC):
    @abstractmethod
    def visit_workflow(self, workflow: Workflow) -> Any:
        ...

    @abstractmethod
    def visit_node(self, node: Node) -> Any:
        ...

    @abstractmethod
    def visit_edge(self, edge: Edge) -> Any:
        ...


class IRWalker:
    def __init__(self, visitor: IRVisitor):
        self.visitor = visitor

    def walk(self, workflow: Workflow):
        self.visitor.visit_workflow(workflow)
        for node in workflow.nodes.values():
            self.visitor.visit_node(node)
        for edge in workflow.edges:
            self.visitor.visit_edge(edge)
        for subflow in workflow.subflows.values():
            self.walk(subflow)


class IRTransformer(ABC):
    @abstractmethod
    def transform_workflow(self, workflow: Workflow) -> Workflow:
        ...

    @abstractmethod
    def transform_node(self, node: Node) -> Node:
        ...

    @abstractmethod
    def transform_edge(self, edge: Edge) -> Edge:
        ...
