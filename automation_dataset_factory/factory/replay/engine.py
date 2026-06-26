import json
import hashlib
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional
from ..ir.models import Workflow, NodeType


class ReplayStatus(Enum):
    PENDING = auto(); RUNNING = auto(); COMPLETED = auto(); FAILED = auto()


@dataclass
class ReplayRecord:
    workflow_id: str
    seed: int
    version: str
    template_id: str
    mutation_history: List[str]
    signature: str
    replay_data: Dict[str, Any] = field(default_factory=dict)


class ReplayEngine:
    def __init__(self):
        self.records: Dict[str, ReplayRecord] = {}

    def record(self, workflow: Workflow):
        sig = self._compute_signature(workflow)
        rec = ReplayRecord(
            workflow_id=workflow.id,
            seed=workflow.metadata.seed,
            version=workflow.metadata.version,
            template_id=workflow.metadata.template_id,
            mutation_history=list(workflow.metadata.mutation_history),
            signature=sig,
            replay_data={
                "node_count": len(workflow.nodes),
                "edge_count": len(workflow.edges),
                "domain": workflow.metadata.domain,
                "difficulty": workflow.metadata.difficulty.name if workflow.metadata.difficulty else "",
                "complexity": workflow.metadata.complexity_score,
                "node_types": {n.node_type.name if n.node_type else "UNKNOWN": sum(1 for nn in workflow.nodes.values() if nn.node_type == n.node_type) for n in workflow.nodes.values()},
            },
        )
        self.records[workflow.id] = rec
        return rec

    def get_record(self, workflow_id: str) -> Optional[ReplayRecord]:
        return self.records.get(workflow_id)

    def replay(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        rec = self.records.get(workflow_id)
        if not rec:
            return None
        return {"status": "can_replay", "record": rec.__dict__}

    def export(self, path: str):
        data = {rid: {
            "workflow_id": r.workflow_id, "seed": r.seed, "version": r.version,
            "template_id": r.template_id, "mutation_history": r.mutation_history,
            "signature": r.signature, "replay_data": r.replay_data,
        } for rid, r in self.records.items()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def load(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for rid, item in data.items():
            self.records[rid] = ReplayRecord(**item)

    def find_by_seed(self, seed: int) -> List[ReplayRecord]:
        return [r for r in self.records.values() if r.seed == seed]

    def find_by_template(self, template_id: str) -> List[ReplayRecord]:
        return [r for r in self.records.values() if r.template_id == template_id]

    def _compute_signature(self, workflow: Workflow) -> str:
        parts = []
        for nid in sorted(workflow.nodes.keys()):
            n = workflow.nodes[nid]
            parts.append(f"{nid}:{n.node_type.name}:{n.name}")
        for e in sorted(workflow.edges, key=lambda x: x.source_id + x.target_id):
            parts.append(f"{e.source_id}-{e.edge_type.name}-{e.target_id}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    def count(self) -> int:
        return len(self.records)

    def clear(self):
        self.records.clear()
