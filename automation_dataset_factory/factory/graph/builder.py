import random
from typing import Any, Dict, List, Optional, Set
from ..ir.models import Workflow, Node, Edge, NodeType, EdgeType
from ..ir.models import ParallelConfig, LoopConfig, Condition, CompensationConfig, ApprovalConfig


class GraphBuilder:
    def create_linear(self, node_types: List[NodeType], name_prefix: str = "step") -> Workflow:
        wf = Workflow(); prev = None
        for i, nt in enumerate(node_types):
            n = Node(name=f"{name_prefix}_{i+1}", node_type=nt)
            nid = wf.add_node(n)
            if prev:
                wf.add_edge(Edge(source_id=prev, target_id=nid, edge_type=EdgeType.SEQUENCE))
            prev = nid
        if wf.nodes:
            wf.start_node_id = list(wf.nodes.keys())[0]
            wf.end_node_ids = [list(wf.nodes.keys())[-1]]
        return wf

    def create_fan_out_join(self, task_type: NodeType = NodeType.TASK, num_branches: int = 3) -> Workflow:
        wf = Workflow()
        start = Node(name="start", node_type=NodeType.START); sid = wf.add_node(start)
        fo = Node(name="parallel_split", node_type=NodeType.PARALLEL); fid = wf.add_node(fo)
        wf.add_edge(Edge(source_id=sid, target_id=fid, edge_type=EdgeType.SEQUENCE))
        bids = []
        for i in range(num_branches):
            b = Node(name=f"branch_{i+1}", node_type=task_type); bid = wf.add_node(b)
            wf.add_edge(Edge(source_id=fid, target_id=bid, edge_type=EdgeType.PARALLEL_FANOUT))
            bids.append(bid)
        jn = Node(name="parallel_join", node_type=NodeType.MERGE); jid = wf.add_node(jn)
        for bid in bids:
            wf.add_edge(Edge(source_id=bid, target_id=jid, edge_type=EdgeType.PARALLEL_JOIN))
        end = Node(name="end", node_type=NodeType.END); eid = wf.add_node(end)
        wf.add_edge(Edge(source_id=jid, target_id=eid, edge_type=EdgeType.SEQUENCE))
        wf.start_node_id = sid; wf.end_node_ids = [eid]
        return wf

    def create_conditional(self, condition_expr: str = "{{ result.status }} == 'success'") -> Workflow:
        wf = Workflow()
        start = Node(name="start", node_type=NodeType.START); sid = wf.add_node(start)
        cond = Node(name="check", node_type=NodeType.CONDITION, condition=Condition(expression=condition_expr, type="expression"))
        cid = wf.add_node(cond)
        wf.add_edge(Edge(source_id=sid, target_id=cid, edge_type=EdgeType.SEQUENCE))
        tb = Node(name="on_true", node_type=NodeType.TASK); tid = wf.add_node(tb)
        wf.add_edge(Edge(source_id=cid, target_id=tid, edge_type=EdgeType.CONDITIONAL_TRUE))
        fb = Node(name="on_false", node_type=NodeType.TASK); fid = wf.add_node(fb)
        wf.add_edge(Edge(source_id=cid, target_id=fid, edge_type=EdgeType.CONDITIONAL_FALSE))
        end = Node(name="end", node_type=NodeType.END); eid = wf.add_node(end)
        wf.add_edge(Edge(source_id=tid, target_id=eid, edge_type=EdgeType.SEQUENCE))
        wf.add_edge(Edge(source_id=fid, target_id=eid, edge_type=EdgeType.SEQUENCE))
        wf.start_node_id = sid; wf.end_node_ids = [eid]
        return wf

    def create_loop_workflow(self, loop_type: str = "FOR_EACH", collection: str = "items") -> Workflow:
        wf = Workflow()
        start = Node(name="start", node_type=NodeType.START); sid = wf.add_node(start)
        loop = Node(name="loop", node_type=NodeType.LOOP, loop=LoopConfig(loop_type=loop_type, collection=collection, variable="item", max_iterations=100))
        lid = wf.add_node(loop)
        wf.add_edge(Edge(source_id=sid, target_id=lid, edge_type=EdgeType.SEQUENCE))
        body = Node(name="loop_body", node_type=NodeType.TASK); bid = wf.add_node(body)
        wf.add_edge(Edge(source_id=lid, target_id=bid, edge_type=EdgeType.SEQUENCE))
        end = Node(name="end", node_type=NodeType.END); eid = wf.add_node(end)
        wf.add_edge(Edge(source_id=bid, target_id=eid, edge_type=EdgeType.SEQUENCE))
        wf.start_node_id = sid; wf.end_node_ids = [eid]
        return wf

    def create_approval_workflow(self) -> Workflow:
        wf = Workflow()
        start = Node(name="start", node_type=NodeType.START); sid = wf.add_node(start)
        req = Node(name="submit_request", node_type=NodeType.TASK); rid = wf.add_node(req)
        wf.add_edge(Edge(source_id=sid, target_id=rid, edge_type=EdgeType.SEQUENCE))
        ap = Node(name="human_approval", node_type=NodeType.HUMAN_APPROVAL, approval=ApprovalConfig(required_approvers=1, justification_required=True))
        aid = wf.add_node(ap)
        wf.add_edge(Edge(source_id=rid, target_id=aid, edge_type=EdgeType.SEQUENCE))
        ex = Node(name="execute", node_type=NodeType.TASK); eid = wf.add_node(ex)
        wf.add_edge(Edge(source_id=aid, target_id=eid, edge_type=EdgeType.SEQUENCE))
        cp = Node(name="compensate", node_type=NodeType.COMPENSATION, compensation=CompensationConfig(strategy="ROLLBACK", description="Rollback"))
        cid = wf.add_node(cp)
        wf.add_edge(Edge(source_id=aid, target_id=cid, edge_type=EdgeType.COMPENSATION))
        end = Node(name="end", node_type=NodeType.END); enid = wf.add_node(end)
        wf.add_edge(Edge(source_id=eid, target_id=enid, edge_type=EdgeType.SEQUENCE))
        wf.add_edge(Edge(source_id=cid, target_id=enid, edge_type=EdgeType.SEQUENCE))
        wf.start_node_id = sid; wf.end_node_ids = [enid]
        return wf

    def combine(self, workflows: List[Workflow], connect: bool = True) -> Workflow:
        combined = Workflow(); id_map: Dict[str, str] = {}
        for wf in workflows:
            for nid, node in wf.nodes.items():
                new_n = Node(id=nid, name=node.name, node_type=node.node_type, description=node.description)
                new_nid = combined.add_node(new_n)
                id_map[nid] = new_nid
        for wf in workflows:
            for edge in wf.edges:
                ns = id_map.get(edge.source_id); nt = id_map.get(edge.target_id)
                if ns and nt:
                    combined.add_edge(Edge(source_id=ns, target_id=nt, edge_type=edge.edge_type))
        return combined

    def random_workflow(self, num_nodes: int = 5) -> Workflow:
        rng = random.Random()
        wf = Workflow()
        types = [rng.choice([NodeType.TASK, NodeType.TASK, NodeType.TASK, NodeType.CONDITION, NodeType.NOTIFICATION]) for _ in range(num_nodes)]
        prev = None
        for i, nt in enumerate(types):
            n = Node(name=f"node_{i+1}", node_type=nt)
            nid = wf.add_node(n)
            if prev:
                wf.add_edge(Edge(source_id=prev, target_id=nid, edge_type=EdgeType.SEQUENCE))
            prev = nid
        if wf.nodes:
            wf.start_node_id = list(wf.nodes.keys())[0]
            wf.end_node_ids = [list(wf.nodes.keys())[-1]]
        return wf
