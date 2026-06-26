import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class JenkinsParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return set()

    @staticmethod
    def filenames() -> Set[str]:
        return {"Jenkinsfile", "Jenkinsfile.groovy"}

    def detect(self, file_path: str) -> bool:
        basename = os.path.basename(file_path)
        return basename == "Jenkinsfile" or basename == "Jenkinsfile.groovy"

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        jk_files = [f for f in files if os.path.basename(f) in ("Jenkinsfile", "Jenkinsfile.groovy")]
        for fp in jk_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("jenkins_pipeline", backend="jenkins", domain="ci_cd",
                                         description="Jenkins declarative pipeline")
                prev = wf.nodes[wf.start_node_id]

                stages = re.findall(r'stage\s*\(\s*["\']([^"\']+)["\']\s*\)\s*{', content)
                for stage_name in stages:
                    stage_node = Node(name=f"stage_{stage_name}", node_type=NodeType.PARALLEL,
                                      description=f"Jenkins stage: {stage_name}")
                    wf.add_node(stage_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=stage_node.id))

                    stage_pattern = re.escape(stage_name)
                    stage_section = re.search(
                        r'stage\s*\(\s*["\']' + stage_pattern + r'["\']\s*\)\s*{(.*?)(?=stage\s*\(|\s*}\s*$)', content, re.DOTALL
                    )
                    if stage_section:
                        stage_body = stage_section.group(1)
                        steps = re.findall(r'(sh|echo|script|withCredentials|dir|checkout|timeout|retry|parallel)\s*\(', stage_body)
                        for step_cmd in steps:
                            step_node = Node(name=f"{stage_name}_{step_cmd}",
                                             node_type=NodeType.SCRIPT,
                                             description=f"Jenkins step: {step_cmd}",
                                             script_content=step_cmd)
                            wf.add_node(step_node)
                            wf.add_edge(Edge(source_id=stage_node.id, target_id=step_node.id))

                        retry_block = re.search(r'retry\s*\((\d+)\)\s*{', stage_body)
                        if retry_block:
                            from ..ir.models import RetryConfig
                            stage_node.retry = RetryConfig(
                                max_attempts=int(retry_block.group(1)) + 1,
                                strategy=RetryConfig.strategy.__class__(),
                            )
                            stage_node.retry.strategy = RetryConfig.strategy.__class__()

                        timeout_block = re.search(r'timeout\s*\(\s*time:\s*(\d+)\s*,\s*unit:\s*["\'](\w+)["\']\s*\)', stage_body)
                        if timeout_block:
                            from ..ir.models import TimeoutConfig
                            val = int(timeout_block.group(1))
                            unit = timeout_block.group(2).upper()
                            ms = val * 60000 if unit == "MINUTES" else val * 1000 if unit == "SECONDS" else val * 3600000
                            stage_node.timeout = TimeoutConfig(duration_ms=ms)

                    prev = stage_node

                post_actions = re.findall(r'(success|failure|always|aborted|unstable)\s*{', content)
                if post_actions:
                    post_node = Node(name="post_actions", node_type=NodeType.SWITCH,
                                     description=f"Post actions: {', '.join(post_actions)}")
                    wf.add_node(post_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=post_node.id))
                    prev = post_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="jenkins",
                                  confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
