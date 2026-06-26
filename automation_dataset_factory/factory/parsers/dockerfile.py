import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class DockerfileParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return set()

    @staticmethod
    def filenames() -> Set[str]:
        return {"Dockerfile", "Dockerfile.dockerignore"}

    def detect(self, file_path: str) -> bool:
        basename = os.path.basename(file_path)
        if basename == "Dockerfile":
            return True
        if basename.startswith("Dockerfile.") and not basename.endswith(".dockerignore"):
            return True
        return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        df_files = [f for f in files if os.path.basename(f) == "Dockerfile" or
                    (os.path.basename(f).startswith("Dockerfile.") and
                     not os.path.basename(f).endswith(".dockerignore"))]
        for fp in df_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("docker_build", backend="dockerfile", domain="docker",
                                         description="Docker image build process")
                prev = wf.nodes[wf.start_node_id]
                stage_count = 0

                lines = content.split("\n")
                for line in lines:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    upper = stripped.upper()

                    if upper.startswith("FROM "):
                        base_image = stripped[5:].strip()
                        from_node = Node(name=f"base_image_{stage_count}",
                                         node_type=NodeType.TASK,
                                         description=f"Base image: {base_image}")
                        wf.add_node(from_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=from_node.id))
                        prev = from_node
                        stage_count += 1

                    elif upper.startswith("RUN "):
                        run_cmd = stripped[4:].strip()
                        run_node = Node(name=f"run_{stage_count}",
                                        node_type=NodeType.SCRIPT,
                                        description=f"Execute: {run_cmd[:80]}",
                                        script_content=run_cmd)
                        wf.add_node(run_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=run_node.id))
                        prev = run_node
                        stage_count += 1

                    elif upper.startswith("COPY ") or upper.startswith("ADD "):
                        parts = stripped.split()
                        src = parts[1] if len(parts) > 1 else ""
                        dst = parts[-1] if len(parts) > 2 else ""
                        copy_node = Node(name=f"copy_{parts[0].lower()}_{stage_count}",
                                         node_type=NodeType.FILESYSTEM,
                                         description=f"Copy {src} -> {dst}")
                        wf.add_node(copy_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=copy_node.id))
                        prev = copy_node
                        stage_count += 1

                    elif upper.startswith("WORKDIR "):
                        workdir = stripped[8:].strip()
                        wd_node = Node(name=f"workdir_{stage_count}",
                                       node_type=NodeType.TASK,
                                       description=f"Set working directory: {workdir}")
                        wf.add_node(wd_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=wd_node.id))
                        prev = wd_node
                        stage_count += 1

                    elif upper.startswith("ENV "):
                        env_parts = stripped[4:].strip().split("=", 1)
                        env_key = env_parts[0].strip()
                        env_node = Node(name=f"env_{env_key}_{stage_count}",
                                        node_type=NodeType.TASK,
                                        description=f"Set env: {env_key}")
                        wf.add_node(env_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=env_node.id))
                        prev = env_node
                        stage_count += 1

                    elif upper.startswith("EXPOSE "):
                        ports = stripped[7:].strip()
                        exp_node = Node(name=f"expose_{stage_count}",
                                        node_type=NodeType.API,
                                        description=f"Expose ports: {ports}")
                        wf.add_node(exp_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=exp_node.id))
                        prev = exp_node
                        stage_count += 1

                    elif upper.startswith("CMD ") or upper.startswith("ENTRYPOINT "):
                        cmd_type = "CMD" if upper.startswith("CMD ") else "ENTRYPOINT"
                        cmd_node = Node(name=f"{cmd_type.lower()}_{stage_count}",
                                        node_type=NodeType.SCRIPT,
                                        description=f"{cmd_type}: {stripped}")
                        wf.add_node(cmd_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=cmd_node.id))
                        prev = cmd_node
                        stage_count += 1

                    elif upper.startswith("VOLUME "):
                        vol_node = Node(name=f"volume_{stage_count}",
                                        node_type=NodeType.FILESYSTEM,
                                        description=stripped)
                        wf.add_node(vol_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=vol_node.id))
                        prev = vol_node
                        stage_count += 1

                    elif upper.startswith("LABEL "):
                        label_node = Node(name=f"label_{stage_count}",
                                          node_type=NodeType.TASK,
                                          description="Image metadata label")
                        wf.add_node(label_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=label_node.id))
                        prev = label_node
                        stage_count += 1

                    elif upper.startswith("ARG "):
                        arg_node = Node(name=f"build_arg_{stage_count}",
                                        node_type=NodeType.TASK,
                                        description=f"Build argument: {stripped[4:].strip()}")
                        wf.add_node(arg_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=arg_node.id))
                        prev = arg_node
                        stage_count += 1

                    elif upper.startswith("HEALTHCHECK "):
                        hc_node = Node(name=f"healthcheck_{stage_count}",
                                       node_type=NodeType.VALIDATE,
                                       description="Container health check")
                        wf.add_node(hc_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=hc_node.id))
                        prev = hc_node
                        stage_count += 1

                    elif upper.startswith("USER "):
                        user_node = Node(name=f"user_{stage_count}",
                                         node_type=NodeType.TASK,
                                         description=f"Set user: {stripped[5:].strip()}")
                        wf.add_node(user_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=user_node.id))
                        prev = user_node
                        stage_count += 1

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="dockerfile",
                                  confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
