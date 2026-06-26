from typing import Any, Dict, List, Optional
from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType


class WorkflowRenderer:
    def render(self, workflow: Workflow, fmt: str = "mermaid") -> str:
        if fmt == "mermaid":
            return MermaidRenderer().render(workflow)
        elif fmt == "graphviz":
            return GraphVizRenderer().render(workflow)
        elif fmt == "text":
            return self._render_text(workflow)
        return ""

    def _render_text(self, workflow: Workflow) -> str:
        lines = [f"Workflow: {workflow.metadata.name or 'Unnamed'}", f"Domain: {workflow.metadata.domain}", f"Nodes: {len(workflow.nodes)}, Edges: {len(workflow.edges)}", ""]
        for nid, node in workflow.nodes.items():
            lines.append(f"  [{node.node_type.name if node.node_type else '?'}] {node.name} ({nid[:8]})")
            if node.description:
                lines.append(f"       {node.description}")
        lines.append("")
        for edge in workflow.edges:
            src_name = workflow.nodes.get(edge.source_id, Node(name="?")).name if edge.source_id else "?"
            tgt_name = workflow.nodes.get(edge.target_id, Node(name="?")).name if edge.target_id else "?"
            lines.append(f"  {src_name} --[{edge.edge_type.name if edge.edge_type else '?'}]--> {tgt_name}")
        return "\n".join(lines)


class MermaidRenderer:
    def render(self, workflow: Workflow) -> str:
        lines = ["graph TD;"]
        style_map = {
            NodeType.TASK: "fill:#e1f5fe", NodeType.CONDITION: "fill:#fff3e0", NodeType.PARALLEL: "fill:#e8f5e9",
            NodeType.LOOP: "fill:#fce4ec", NodeType.HUMAN_APPROVAL: "fill:#f3e5f5", NodeType.COMPENSATION: "fill:#ffebee",
            NodeType.NOTIFICATION: "fill:#e0f2f1", NodeType.DATABASE: "fill:#f9fbe7", NodeType.SCRIPT: "fill:#fff8e1",
            NodeType.API: "fill:#e0f7fa", NodeType.START: "fill:#c8e6c9", NodeType.END: "fill:#ffcdd2",
        }
        for nid, node in workflow.nodes.items():
            label = node.name.replace('"', "'") or nid[:8]
            style = style_map.get(node.node_type, "fill:#f5f5f5")
            node_id = nid.replace("-", "_").replace(".", "_")
            lines.append(f'    {node_id}["{label}"];')
            lines.append(f'    style {node_id} {style};')
        for edge in workflow.edges:
            src = edge.source_id.replace("-", "_").replace(".", "_") if edge.source_id else ""
            tgt = edge.target_id.replace("-", "_").replace(".", "_") if edge.target_id else ""
            if src and tgt:
                label = edge.edge_type.name if edge.edge_type else ""
                if label == "SEQUENCE":
                    lines.append(f"    {src} --> {tgt};")
                elif label == "CONDITIONAL_TRUE":
                    lines.append(f"    {src} -->|yes| {tgt};")
                elif label == "CONDITIONAL_FALSE":
                    lines.append(f"    {src} -->|no| {tgt};")
                elif label == "PARALLEL_FANOUT":
                    lines.append(f"    {src} -.->|fan| {tgt};")
                elif label == "PARALLEL_JOIN":
                    lines.append(f"    {src} -.->|join| {tgt};")
                elif label == "COMPENSATION":
                    lines.append(f"    {src} ==x|compensate| {tgt};")
                elif label == "ERROR":
                    lines.append(f"    {src} --x|error| {tgt};")
                else:
                    lines.append(f"    {src} -->|{label}| {tgt};")
        return "\n".join(lines)


class GraphVizRenderer:
    def render(self, workflow: Workflow) -> str:
        lines = ["digraph G {", '    rankdir="TB";', '    node [shape=box, style="rounded,filled"];']
        for nid, node in workflow.nodes.items():
            label = node.name.replace('"', "'") or nid[:8]
            node_id = nid.replace("-", "_")
            fillcolor = "#e1f5fe"
            lines.append(f'    {node_id} [label="{label}", fillcolor="{fillcolor}"];')
        for edge in workflow.edges:
            src = edge.source_id.replace("-", "_") if edge.source_id else ""
            tgt = edge.target_id.replace("-", "_") if edge.target_id else ""
            if src and tgt:
                el = edge.edge_type.name if edge.edge_type else ""
                if el and el != "SEQUENCE":
                    lines.append(f'    {src} -> {tgt} [label="{el}"];')
                else:
                    lines.append(f"    {src} -> {tgt};")
        lines.append("}")
        return "\n".join(lines)
