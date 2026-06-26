import os
import re
import xml.etree.ElementTree as ET
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class CamundaParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".bpmn", ".bpmn20.xml", ".xml"}

    @staticmethod
    def filenames() -> Set[str]:
        return set()

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".bpmn", ".bpmn20.xml", ".xml")):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return "bpmn:definitions" in content or "definitions" in content
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        bpmn_files = [f for f in files if self.detect(f)]
        for fp in bpmn_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                root = ET.fromstring(content)
                ns = {"bpmn": "http://www.omg.org/spec/BPMN/20100524/MODEL"}
                try:
                    root.tag.split("}")[0] + "}"
                    actual_ns = root.tag.split("}")[0].lstrip("{")
                    ns = {"bpmn": actual_ns} if actual_ns else ns
                except Exception:
                    pass

                processes = root.findall(".//bpmn:process", ns) or root.findall(".//process")
                for proc in processes:
                    proc_id = proc.get("id", proc.get("name", "bpmn_process"))
                    proc_name = proc.get("name", proc_id)
                    wf = self._make_workflow(proc_name, backend="camunda", domain="workflow_orchestration")
                    prev = wf.nodes[wf.start_node_id]
                    node_map = {}

                    start_events = proc.findall(".//bpmn:startEvent", ns) or []
                    for start in start_events:
                        sid = start.get("id")
                        sn = Node(name=f"start_{sid}", node_type=NodeType.START,
                                  description="BPMN start event")
                        wf.add_node(sn)
                        node_map[sid] = sn
                        wf.start_node_id = sn.id

                    end_events = proc.findall(".//bpmn:endEvent", ns) or []
                    for end in end_events:
                        eid = end.get("id")
                        en = Node(name=f"end_{eid}", node_type=NodeType.END,
                                  description="BPMN end event")
                        wf.add_node(en)
                        node_map[eid] = en
                        wf.end_node_ids.append(en.id)

                    tasks = proc.findall(".//bpmn:serviceTask", ns) or []
                    for task in tasks:
                        tid = task.get("id")
                        tname = task.get("name", tid)
                        tn = Node(name=tname, node_type=NodeType.TASK,
                                  description=f"Service task: {tname}")
                        wf.add_node(tn)
                        node_map[tid] = tn

                    user_tasks = proc.findall(".//bpmn:userTask", ns) or []
                    for task in user_tasks:
                        tid = task.get("id")
                        tname = task.get("name", tid)
                        tn = Node(name=tname, node_type=NodeType.HUMAN_APPROVAL,
                                  description=f"User task: {tname}")
                        wf.add_node(tn)
                        node_map[tid] = tn

                    gateways = proc.findall(".//bpmn:exclusiveGateway", ns) or []
                    for gw in gateways:
                        gid = gw.get("id")
                        gname = gw.get("name", gid)
                        gn = Node(name=gname, node_type=NodeType.CONDITION,
                                  description=f"Exclusive gateway: {gname}")
                        wf.add_node(gn)
                        node_map[gid] = gn

                    parallel_gws = proc.findall(".//bpmn:parallelGateway", ns) or []
                    for gw in parallel_gws:
                        gid = gw.get("id")
                        gn = Node(name=f"parallel_gw_{gid}", node_type=NodeType.PARALLEL,
                                  description="Parallel gateway")
                        wf.add_node(gn)
                        node_map[gid] = gn

                    call_activities = proc.findall(".//bpmn:callActivity", ns) or []
                    for ca in call_activities:
                        cid = ca.get("id")
                        cname = ca.get("name", cid)
                        cn = Node(name=cname, node_type=NodeType.SUBFLOW,
                                  description=f"Call activity: {cname}")
                        wf.add_node(cn)
                        node_map[cid] = cn

                    seq_flows = proc.findall(".//bpmn:sequenceFlow", ns) or []
                    for flow in seq_flows:
                        fid = flow.get("id")
                        src = flow.get("sourceRef")
                        tgt = flow.get("targetRef")
                        if src in node_map and tgt in node_map:
                            condition_el = flow.find("bpmn:conditionExpression", ns)
                            et = EdgeType.CONDITIONAL_TRUE if condition_el is not None else EdgeType.SEQUENCE
                            e = Edge(id=fid or "", source_id=node_map[src].id,
                                     target_id=node_map[tgt].id, edge_type=et)
                            if condition_el is not None and condition_el.text:
                                from ..ir.models import Condition
                                e.condition = Condition(expression=condition_el.text.strip())
                            wf.add_edge(e)

                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.start_node_id))
                    wf.add_edge(Edge(source_id=node_map.get(list(node_map.keys())[-1], prev).id
                                     if node_map else prev.id,
                                     target_id=wf.end_node_ids[0] if wf.end_node_ids else prev.id))

                    yield ParseResult(workflow=wf, technology="camunda",
                                      confidence=0.9, raw_content=content, file_path=fp)
            except Exception:
                continue
