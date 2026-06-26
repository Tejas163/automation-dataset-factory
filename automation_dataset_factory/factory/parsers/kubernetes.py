import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class KubernetesParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".yaml", ".yml"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".yaml", ".yml")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'apiVersion:\s*\S+/v\d', content) and
                        re.search(r'kind:\s*\w+', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        k8s_files = [f for f in files if self.detect(f)]
        for fp in k8s_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                docs = list(yaml.safe_load_all(content))
                for doc in docs:
                    if not doc or not isinstance(doc, dict):
                        continue
                    kind = doc.get("kind", "")
                    name = doc.get("metadata", {}).get("name", "unknown")
                    wf = self._make_workflow(f"k8s_{kind}_{name}", backend="kubernetes",
                                             domain="kubernetes",
                                             description=f"Kubernetes {kind}: {name}")
                    prev = wf.nodes[wf.start_node_id]

                    if kind == "Deployment":
                        replicas = doc.get("spec", {}).get("replicas", 1)
                        strategy = doc.get("spec", {}).get("strategy", {})
                        if strategy.get("type") == "RollingUpdate" or True:
                            rolling_node = Node(name="rolling_update", node_type=NodeType.PARALLEL,
                                                description="Rolling update strategy")
                            wf.add_node(rolling_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=rolling_node.id))
                            prev = rolling_node

                        containers = doc.get("spec", {}).get("template", {}).get("spec", {}).get("containers", [])
                        for ctr in containers:
                            ctr_name = ctr.get("name", "container")
                            ctr_node = Node(name=f"container_{ctr_name}", node_type=NodeType.TASK,
                                            description=f"Container: {ctr_name}, image: {ctr.get('image', '')}")
                            wf.add_node(ctr_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=ctr_node.id))

                            probes = []
                            if ctr.get("livenessProbe"):
                                probes.append("liveness")
                            if ctr.get("readinessProbe"):
                                probes.append("readiness")
                            if ctr.get("startupProbe"):
                                probes.append("startup")
                            if probes:
                                health_node = Node(name=f"{ctr_name}_health_checks",
                                                   node_type=NodeType.VALIDATE,
                                                   description=f"Health probes: {', '.join(probes)}")
                                wf.add_node(health_node)
                                wf.add_edge(Edge(source_id=ctr_node.id, target_id=health_node.id))

                            resources = ctr.get("resources", {})
                            if resources:
                                res_node = Node(name=f"{ctr_name}_resources",
                                                node_type=NodeType.TASK,
                                                description=f"Resource limits/requests configured")
                                wf.add_node(res_node)
                                wf.add_edge(Edge(source_id=ctr_node.id, target_id=res_node.id))

                    elif kind in ("Service", "Ingress"):
                        expose_node = Node(name=f"expose_{name}", node_type=NodeType.API,
                                           description=f"Kubernetes {kind} networking")
                        wf.add_node(expose_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=expose_node.id))
                        prev = expose_node

                    elif kind in ("ConfigMap", "Secret"):
                        data_keys = list(doc.get("data", {}).keys())
                        data_desc = f"{len(data_keys)} keys" if data_keys else "empty"
                        config_node = Node(name=f"{kind.lower()}_{name}", node_type=NodeType.TASK,
                                           description=f"{kind} with {data_desc}")
                        wf.add_node(config_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=config_node.id))
                        prev = config_node

                    elif kind in ("StatefulSet", "DaemonSet", "Job", "CronJob"):
                        spec = doc.get("spec", {})
                        if kind == "CronJob":
                            cron_node = Node(name=f"cron_{name}", node_type=NodeType.CRON_TRIGGER,
                                             description=f"Schedule: {spec.get('schedule', '')}")
                            wf.add_node(cron_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=cron_node.id))
                            prev = cron_node
                        if spec.get("replicas") and spec["replicas"] > 1:
                            scale_node = Node(name=f"scale_{name}", node_type=NodeType.PARALLEL,
                                              description=f"{spec['replicas']} replicas")
                            wf.add_node(scale_node)
                            wf.add_edge(Edge(source_id=prev.id, target_id=scale_node.id))
                            prev = scale_node
                        main_node = Node(name=name, node_type=NodeType.TASK,
                                         description=f"{kind}: {name}")
                        wf.add_node(main_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=main_node.id))
                        prev = main_node

                    elif kind in ("HorizontalPodAutoscaler", "PodDisruptionBudget"):
                        policy_node = Node(name=f"{kind.lower()}_{name}", node_type=NodeType.TASK,
                                           description=f"Autoscaling/availability policy")
                        wf.add_node(policy_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=policy_node.id))
                        prev = policy_node

                    elif kind in ("Namespace", "ResourceQuota", "LimitRange", "NetworkPolicy"):
                        policy_node = Node(name=f"{kind.lower()}_{name}", node_type=NodeType.VALIDATE,
                                           description=f"Kubernetes policy: {kind}")
                        wf.add_node(policy_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=policy_node.id))
                        prev = policy_node

                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                    yield ParseResult(workflow=wf, technology="kubernetes",
                                      confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
