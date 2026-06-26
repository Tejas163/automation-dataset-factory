import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class DockerComposeParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"}

    def detect(self, file_path: str) -> bool:
        basename = os.path.basename(file_path).lower()
        return basename in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        dc_files = [f for f in files if os.path.basename(f).lower()
                    in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")]
        for fp in dc_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                data = yaml.safe_load(content)
                if not data or not isinstance(data, dict):
                    continue
                wf = self._make_workflow("docker_compose_stack", backend="docker_compose",
                                         domain="docker")
                prev = wf.nodes[wf.start_node_id]

                services = data.get("services", {})
                if isinstance(services, dict):
                    for svc_name, svc_config in services.items():
                        svc_node = Node(name=f"service_{svc_name}", node_type=NodeType.TASK,
                                        description=f"Docker service: {svc_name}")
                        wf.add_node(svc_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=svc_node.id))

                        image = svc_config.get("image", "")
                        if image:
                            image_node = Node(name=f"{svc_name}_image", node_type=NodeType.TASK,
                                              description=f"Image: {image}")
                            wf.add_node(image_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=image_node.id))

                        build = svc_config.get("build", {})
                        if build:
                            build_path = build if isinstance(build, str) else build.get("context", "")
                            build_node = Node(name=f"{svc_name}_build", node_type=NodeType.SCRIPT,
                                              description=f"Build from: {build_path}")
                            wf.add_node(build_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=build_node.id))

                        depends_on = svc_config.get("depends_on", [])
                        if isinstance(depends_on, list):
                            for dep in depends_on:
                                dep_name = dep if isinstance(dep, str) else dep.get("service", "")
                                if dep_name and dep_name in wf.nodes:
                                    wf.add_edge(Edge(source_id=wf.nodes[dep_name].id,
                                                     target_id=svc_node.id,
                                                     edge_type=EdgeType.CONDITIONAL_TRUE))

                        ports = svc_config.get("ports", [])
                        if ports:
                            port_node = Node(name=f"{svc_name}_ports", node_type=NodeType.API,
                                             description=f"Ports: {ports}")
                            wf.add_node(port_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=port_node.id))

                        volumes = svc_config.get("volumes", [])
                        if volumes:
                            vol_node = Node(name=f"{svc_name}_volumes", node_type=NodeType.TASK,
                                            description=f"Volumes: {len(volumes)} mounts")
                            wf.add_node(vol_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=vol_node.id))

                        environment = svc_config.get("environment", {})
                        if isinstance(environment, dict) and environment:
                            env_node = Node(name=f"{svc_name}_env", node_type=NodeType.TASK,
                                            description=f"{len(environment)} environment variables")
                            wf.add_node(env_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=env_node.id))

                        healthcheck = svc_config.get("healthcheck", {})
                        if healthcheck:
                            hc_node = Node(name=f"{svc_name}_healthcheck", node_type=NodeType.VALIDATE,
                                           description=f"Health check configured")
                            wf.add_node(hc_node)
                            wf.add_edge(Edge(source_id=svc_node.id, target_id=hc_node.id))

                        deploy = svc_config.get("deploy", {})
                        if deploy:
                            replicas = deploy.get("replicas", 1)
                            if replicas > 1:
                                par_node = Node(name=f"{svc_name}_replicas", node_type=NodeType.PARALLEL,
                                                description=f"{replicas} replicas")
                                wf.add_node(par_node)
                                wf.add_edge(Edge(source_id=svc_node.id, target_id=par_node.id))
                            resources = deploy.get("resources", {})
                            if resources:
                                res_node = Node(name=f"{svc_name}_resources", node_type=NodeType.TASK,
                                                description="Resource limits configured")
                                wf.add_node(res_node)
                                wf.add_edge(Edge(source_id=svc_node.id, target_id=res_node.id))

                        prev = svc_node

                networks = data.get("networks", {})
                if isinstance(networks, dict) and networks:
                    net_node = Node(name="networks", node_type=NodeType.API,
                                    description=f"{len(networks)} networks defined")
                    wf.add_node(net_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=net_node.id))
                    prev = net_node

                volumes = data.get("volumes", {})
                if isinstance(volumes, dict) and volumes:
                    vol_node = Node(name="named_volumes", node_type=NodeType.TASK,
                                    description=f"{len(volumes)} named volumes")
                    wf.add_node(vol_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=vol_node.id))
                    prev = vol_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="docker_compose",
                                  confidence=0.95, raw_content=content, file_path=fp)
            except Exception:
                continue
