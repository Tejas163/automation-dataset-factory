import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class TerraformParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".tf", ".tf.json"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        return file_path.endswith((".tf", ".tf.json"))

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        tf_files = [f for f in files if f.endswith((".tf", ".tf.json")) and "terraform" in repo_path.lower() or
                    (f.endswith(".tf") and not f.endswith(".tf.json"))]
        for fp in tf_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("terraform_provisioning", backend="terraform",
                                         domain="infrastructure")
                prev = wf.nodes[wf.start_node_id]

                resources = re.findall(r'resource\s+["\'](\w+)["\']\s+["\'](\w+)["\']\s*{', content)
                for res_type, res_name in resources:
                    res_node = Node(name=f"{res_type}.{res_name}", node_type=NodeType.TASK,
                                    description=f"Terraform resource: {res_type}.{res_name}")
                    wf.add_node(res_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=res_node.id))
                    prev = res_node

                data_sources = re.findall(r'data\s+["\'](\w+)["\']\s+["\'](\w+)["\']\s*{', content)
                for ds_type, ds_name in data_sources:
                    ds_node = Node(name=f"data.{ds_type}.{ds_name}", node_type=NodeType.API,
                                   description=f"Terraform data source: {ds_type}.{ds_name}")
                    wf.add_node(ds_node)
                    wf.add_edge(Edge(source_id=wf.nodes[wf.start_node_id].id, target_id=ds_node.id))

                modules = re.findall(r'module\s+["\'](\w+)["\']\s*{', content)
                for mod_name in modules:
                    mod_node = Node(name=f"module.{mod_name}", node_type=NodeType.SUBFLOW,
                                    description=f"Terraform module: {mod_name}")
                    wf.add_node(mod_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=mod_node.id))
                    prev = mod_node

                variables = re.findall(r'variable\s+["\'](\w+)["\']\s*{', content)
                if variables:
                    for var_name in variables:
                        from ..ir.models import Parameter
                        wf.inputs[var_name] = Parameter(name=var_name, type="any")

                outputs = re.findall(r'output\s+["\'](\w+)["\']\s*{', content)
                if outputs:
                    for out_name in outputs:
                        from ..ir.models import Parameter
                        wf.outputs[out_name] = Parameter(name=out_name, type="any")

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="terraform",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
