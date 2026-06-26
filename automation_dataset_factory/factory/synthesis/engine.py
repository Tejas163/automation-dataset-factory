import copy
import hashlib
import random
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from ..ir.models import (
    Workflow, Node, Edge, NodeType, EdgeType,
    WorkflowMetadata, DatasetType, Difficulty,
)
from ..ontology.loader import OntologyLoader
from ..planning.planner import WorkflowPlanner, PlanStrategy
from ..templates.engine import TemplateEngine
from ..mutation.engine import MutationEngine, MutationType
from ..validators.base import WorkflowValidator


@dataclass
class SynthesisConfig:
    num_workflows: int = 100
    batch_size: int = 10
    seed: int = 42
    strategy: str = "balanced"
    domains: List[str] = field(default_factory=lambda: ["cloud_compute", "cloud_networking", "cloud_storage", "devops_pipeline", "security_operations", "monitoring_incident"])
    difficulty_distribution: Dict[str, float] = field(default_factory=lambda: {"BEGINNER": 0.2, "INTERMEDIATE": 0.4, "ADVANCED": 0.3, "EXPERT": 0.1})
    mutation_probability: float = 0.7
    max_mutations_per_workflow: int = 5
    validate: bool = True
    repair: bool = True
    deduplicate: bool = True
    checkpoint_frequency: int = 1000
    checkpoint_dir: str = "checkpoints"
    output_format: str = "jsonl"
    output_path: str = "dataset.jsonl"
    llm_paraphrasing: bool = False
    curriculum_generation: bool = False
    streaming: bool = True


class SynthesisEngine:
    def __init__(self, config: SynthesisConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.ontology = OntologyLoader()
        self.ontology.load_defaults()
        self.planner = WorkflowPlanner(self.ontology)
        self.templates = TemplateEngine()
        self.mutation = MutationEngine(seed=config.seed)
        self.validator = WorkflowValidator()
        self.stats: Dict[str, Any] = {
            "total_generated": 0, "total_valid": 0, "total_repaired": 0,
            "total_deduped": 0, "total_failed": 0,
            "by_domain": {}, "by_difficulty": {}, "by_dataset_type": {},
            "generation_time_seconds": 0.0,
            "validation_stats": {"passed": 0, "repaired": 0, "failed": 0},
        }
        self._seen_signatures: Set[str] = set()

    def generate(self, count: Optional[int] = None) -> Iterator[Workflow]:
        num = count or self.config.num_workflows
        start_time = time.time()
        generated = 0
        batch = []
        strategies = self._build_strategy_sequence(num)
        for strategy_idx, (strategy_name, strategy_count) in enumerate(strategies):
            for i in range(strategy_count):
                wf = self._generate_single(strategy_name, strategy_idx * strategy_count + i)
                if wf is None:
                    continue
                valid, results = self.validator.validate(wf)
                if not valid and self.config.repair:
                    wf, repaired = self._attempt_repair(wf, results)
                    if repaired:
                        self.stats["total_repaired"] += 1
                        self.stats["validation_stats"]["repaired"] += 1
                valid, results = self.validator.validate(wf)
                if not valid:
                    self.stats["total_failed"] += 1
                    self.stats["validation_stats"]["failed"] += 1
                    continue
                self.stats["validation_stats"]["passed"] += 1
                sig = self._compute_signature(wf)
                if self.config.deduplicate and sig in self._seen_signatures:
                    self.stats["total_deduped"] += 1
                    continue
                self._seen_signatures.add(sig)
                wf.metadata.complexity_score = self._compute_complexity(wf)
                wf.metadata.token_count = self._estimate_tokens(wf)
                self._update_stats(wf)
                generated += 1
                batch.append(wf)
                if self.config.streaming or len(batch) >= self.config.batch_size:
                    for w in batch:
                        yield w
                    batch = []
                if generated >= num:
                    break
            if generated >= num:
                break
        for w in batch:
            yield w
        self.stats["total_generated"] = generated
        self.stats["generation_time_seconds"] = time.time() - start_time

    def _build_strategy_sequence(self, total: int) -> List[Tuple[str, int]]:
        s = self.config.strategy
        if s == "template_only":
            return [("template", total)]
        elif s == "mutation_only":
            return [("mutation", total)]
        elif s == "planning_only":
            return [("planning", total)]
        else:
            t = total // 3; m = total // 3; p = total - t - m
            return [("template", t), ("mutation", m), ("planning", p)]

    def _generate_single(self, strategy: str, idx: int) -> Optional[Workflow]:
        try:
            domain = self.rng.choice(self.config.domains)
            difficulty = self._sample_difficulty()
            if strategy == "template":
                template = self.rng.choice(self.templates.templates)
                wf = template.instantiate(self.rng)
            elif strategy == "mutation":
                template = self.rng.choice(self.templates.templates)
                base = template.instantiate(self.rng)
                wf = self.mutation.apply_multiple(base, min(self.rng.randint(1, self.config.max_mutations_per_workflow), self.config.max_mutations_per_workflow))
            elif strategy == "planning":
                ps = self.rng.choice(list(PlanStrategy))
                steps = self.planner.generate_plan(ps, domain, self.rng.randint(3, 8))
                wf = self.planner.to_ir(steps, WorkflowMetadata(name=f"planned_{domain}_{idx}", domain=domain, difficulty=difficulty, backend="ir", seed=self.config.seed + idx), domain)
            else:
                return None
            wf.metadata.name = f"{strategy}_{domain}_{idx}"
            wf.metadata.domain = domain
            wf.metadata.difficulty = difficulty
            wf.metadata.seed = self.config.seed + idx
            wf.metadata.created_at = datetime.utcnow().isoformat()
            wf.metadata.dataset_type = DatasetType.WORKFLOW_GENERATION
            if not wf.start_node_id and wf.nodes:
                wf.start_node_id = list(wf.nodes.keys())[0]
            if not wf.end_node_ids and wf.nodes:
                wf.end_node_ids = [list(wf.nodes.keys())[-1]]
            return wf
        except Exception:
            return None

    def _attempt_repair(self, workflow: Workflow, validation_results: List[Any]) -> Tuple[Workflow, bool]:
        wf = copy.deepcopy(workflow)
        repaired = False
        for result in validation_results:
            msg = str(result)
            if "start_node_id" in msg and wf.nodes:
                wf.start_node_id = list(wf.nodes.keys())[0]; repaired = True
            if "end_node_ids" in msg and wf.nodes:
                wf.end_node_ids = [list(wf.nodes.keys())[-1]]; repaired = True
            if "no nodes" in msg.lower():
                node = Node(name="default_task", node_type=NodeType.TASK)
                wf.add_node(node); wf.start_node_id = node.id; wf.end_node_ids = [node.id]; repaired = True
        return wf, repaired

    def _compute_signature(self, workflow: Workflow) -> str:
        parts = []
        for nid in sorted(workflow.nodes.keys()):
            n = workflow.nodes[nid]
            parts.append(f"{nid}:{n.node_type.name}:{n.name}")
        for e in sorted(workflow.edges, key=lambda x: x.source_id + x.target_id):
            parts.append(f"{e.source_id}-{e.edge_type.name}-{e.target_id}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()

    def _compute_complexity(self, workflow: Workflow) -> float:
        if not workflow.nodes:
            return 0.0
        nc = len(workflow.nodes); ec = len(workflow.edges)
        nt = len(set(n.node_type for n in workflow.nodes.values()))
        rc = sum(1 for n in workflow.nodes.values() if n.retry)
        pc = sum(1 for n in workflow.nodes.values() if n.parallel)
        lc = sum(1 for n in workflow.nodes.values() if n.loop)
        ac = sum(1 for n in workflow.nodes.values() if n.approval)
        return round(nc * 0.15 + ec * 0.1 + nt * 0.2 + rc * 0.08 + pc * 0.15 + lc * 0.12 + ac * 0.2, 2)

    def _estimate_tokens(self, workflow: Workflow) -> int:
        tc = 0
        for n in workflow.nodes.values():
            tc += len(n.name.split()) + 2 + len(n.description.split()) + 2 + len(n.parameters) * 3
            if n.condition: tc += len(n.condition.expression.split()) + 3
            if n.retry: tc += 5
            if n.timeout: tc += 3
            if n.loop: tc += 5
        tc += len(workflow.edges) * 2
        return tc

    def _sample_difficulty(self) -> Difficulty:
        dist = self.config.difficulty_distribution
        r = self.rng.random(); cum = 0.0
        for dn, p in dist.items():
            cum += p
            if r <= cum:
                return Difficulty[dn]
        return Difficulty.INTERMEDIATE

    def _update_stats(self, workflow: Workflow):
        d = workflow.metadata.domain; df = workflow.metadata.difficulty.name
        dt = workflow.metadata.dataset_type.name if workflow.metadata.dataset_type else "UNKNOWN"
        self.stats["by_domain"][d] = self.stats["by_domain"].get(d, 0) + 1
        self.stats["by_difficulty"][df] = self.stats["by_difficulty"].get(df, 0) + 1
        self.stats["by_dataset_type"][dt] = self.stats["by_dataset_type"].get(dt, 0) + 1

    def get_stats(self) -> Dict[str, Any]:
        return self.stats
