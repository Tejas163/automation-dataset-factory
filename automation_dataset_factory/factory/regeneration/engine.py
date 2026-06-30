import copy
import json
import os
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class RegenerationStrategy(str, Enum):
    DIFFICULTY_INCREASE = "difficulty_increase"
    DOMAIN_INCREASE = "domain_increase"
    MUTATION_INCREASE = "mutation_increase"
    ALTERNATIVE_PLANNING = "alternative_planning"
    ALTERNATIVE_BACKEND = "alternative_backend"
    ALTERNATIVE_REASONING = "alternative_reasoning"


REGENERATION_STRATEGIES = [
    RegenerationStrategy.DIFFICULTY_INCREASE,
    RegenerationStrategy.DOMAIN_INCREASE,
    RegenerationStrategy.MUTATION_INCREASE,
    RegenerationStrategy.ALTERNATIVE_PLANNING,
    RegenerationStrategy.ALTERNATIVE_BACKEND,
    RegenerationStrategy.ALTERNATIVE_REASONING,
]


@dataclass
class FailureReport:
    category: str
    count: int = 0
    percentage: float = 0.0
    severity: str = "medium"
    description: str = ""
    suggestion: str = ""


@dataclass
class RegenerationConfig:
    max_samples_per_strategy: int = 50
    difficulty_multiplier: float = 1.5
    domain_shift: bool = True
    mutation_count: int = 3
    streaming: bool = True
    resume_path: Optional[str] = None
    output_dir: str = "regenerated"


@dataclass
class RegenerationResult:
    samples: List[Dict[str, Any]]
    by_strategy: Dict[str, List[Dict[str, Any]]]
    total_samples: int
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "by_strategy": {k: len(v) for k, v in self.by_strategy.items()},
            "samples": self.samples,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def summary(self) -> str:
        lines = ["Regeneration Results"]
        lines.append(f"  Total samples: {self.total_samples}")
        lines.append(f"  Elapsed: {self.elapsed_seconds:.1f}s")
        for strategy, items in self.by_strategy.items():
            lines.append(f"  {strategy}: {len(items)}")
        return "\n".join(lines)


DOMAIN_MAP = {
    "it": "healthcare",
    "healthcare": "finance",
    "finance": "retail",
    "retail": "manufacturing",
    "manufacturing": "logistics",
    "logistics": "energy",
    "energy": "telecom",
    "telecom": "it",
}

DOMAIN_ENTITIES = {
    "it": {"server", "database", "api", "endpoint", "container", "cluster", "deployment", "service"},
    "healthcare": {"patient", "record", "claim", "appointment", "prescription", "lab", "provider", "diagnosis"},
    "finance": {"account", "transaction", "invoice", "payment", "ledger", "portfolio", "audit", "balance"},
    "retail": {"order", "inventory", "customer", "product", "cart", "checkout", "shipment", "store"},
    "manufacturing": {"assembly", "part", "batch", "quality", "machine", "inspection", "workorder", "supplier"},
    "logistics": {"shipment", "warehouse", "carrier", "route", "parcel", "dock", "inventory", "fleet"},
    "energy": {"meter", "grid", "turbine", "substation", "load", "generator", "transformer", "feeder"},
    "telecom": {"tower", "router", "switch", "bandwidth", "subscriber", "cell", "fiber", "modem"},
}

PRIORITY_KEYWORDS = ["urgent", "critical", "high", "medium", "low", "p0", "p1", "p2", "p3"]
COMPLEXITY_MODIFIERS = ["validate", "approve", "check", "verify", "audit", "reconcile", "transform"]
SEQUENTIAL_MARKERS = ["first", "then", "next", "after", "finally"]
PARALLEL_MARKERS = ["simultaneously", "concurrently", "in_parallel", "independent", "fan_out"]
BACKEND_FORMATS = ["cloudslang", "uipath", "camunda", "temporal", "langgraph"]


class RegenerationEngine:
    def __init__(self, config: Optional[RegenerationConfig] = None):
        self.config = config or RegenerationConfig()
        self.rng = random.Random()

    def regenerate(
        self,
        failure_reports: List[FailureReport],
        base_samples: List[Dict],
    ) -> RegenerationResult:
        start = time.time()
        all_samples: List[Dict[str, Any]] = []
        by_strategy: Dict[str, List[Dict[str, Any]]] = {}
        resume_ids: set = set()
        if self.config.resume_path and os.path.exists(self.config.resume_path):
            with open(self.config.resume_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            sid = entry.get("sample_id", "")
                            if sid:
                                resume_ids.add(sid)
                        except json.JSONDecodeError:
                            continue

        assigned: Dict[str, List[RegenerationStrategy]] = {}
        for report in failure_reports:
            strategies = self._select_strategy(report)
            assigned[report.category] = strategies

        strategy_list = list(REGENERATION_STRATEGIES)
        total_strategies = len(strategy_list)

        for idx, strategy in enumerate(strategy_list):
            progress = int((idx + 1) / total_strategies * 100)
            if self.config.streaming:
                yield (progress, str(strategy.value))

            method_name = f"_regenerate_{strategy.value}"
            method = getattr(self, method_name, None)
            if not method:
                continue

            strategy_samples = []
            for sample in base_samples:
                if len(strategy_samples) >= self.config.max_samples_per_strategy:
                    break
                sid = sample.get("sample_id", sample.get("id", ""))
                if sid in resume_ids:
                    continue
                transformed = method(sample)
                if transformed:
                    transformed["regeneration_strategy"] = strategy.value
                    strategy_samples.append(transformed)

            by_strategy[strategy.value] = strategy_samples
            all_samples.extend(strategy_samples)

        elapsed = time.time() - start
        return RegenerationResult(
            samples=all_samples,
            by_strategy=by_strategy,
            total_samples=len(all_samples),
            elapsed_seconds=elapsed,
        )

    def _regenerate_difficulty_increase(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        instruction = transformed.get("instruction", transformed.get("input", ""))
        output = transformed.get("output", transformed.get("reference", ""))
        parts = [p.strip() for p in instruction.split(".") if p.strip()]
        extra_count = max(1, int(len(parts) * (self.config.difficulty_multiplier - 1.0)))
        for _ in range(extra_count):
            modifier = self.rng.choice(COMPLEXITY_MODIFIERS)
            entity = self.rng.choice(list(DOMAIN_ENTITIES.get("it", {"item"})))
            parts.append(f"{modifier} {entity}")
        new_instruction = ". ".join(parts) + "."
        if "instruction" in transformed:
            transformed["instruction"] = new_instruction
        elif "input" in transformed:
            transformed["input"] = new_instruction
        difficulty = int(len(parts) * 10)
        transformed["difficulty_score"] = min(difficulty, 100)
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        if "output" in transformed:
            transformed["output"] = output + "\n# Additional validations applied"
        elif "reference" in transformed:
            transformed["reference"] = output + "\n# Additional validations applied"
        return transformed

    def _regenerate_domain_increase(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        current_domain = "it"
        parts = json.dumps(sample).lower()
        for domain in DOMAIN_MAP:
            if domain in parts:
                current_domain = domain
                break
        target_domain = DOMAIN_MAP.get(current_domain, "healthcare")
        domain_entities = DOMAIN_ENTITIES.get(target_domain, {"item"})
        instruction = transformed.get("instruction", transformed.get("input", ""))
        new_instruction = f"[{target_domain.upper()}] " + instruction
        if "instruction" in transformed:
            transformed["instruction"] = new_instruction
        elif "input" in transformed:
            transformed["input"] = new_instruction
        output = transformed.get("output", transformed.get("reference", ""))
        entity = self.rng.choice(list(domain_entities))
        if "output" in transformed:
            transformed["output"] = f"Processed {entity}: " + output
        elif "reference" in transformed:
            transformed["reference"] = f"Processed {entity}: " + output
        transformed["domain"] = target_domain
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        return transformed

    def _regenerate_mutation_increase(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        count = self.config.mutation_count
        mutations = []
        for _ in range(count):
            mutation_type = self.rng.choice([
                "parameter", "control_flow", "domain", "entity", "constraint", "graph", "template", "semantic",
            ])
            mutations.append(mutation_type)
            instruction = transformed.get("instruction", transformed.get("input", ""))
            if mutation_type == "parameter":
                parts = instruction.split(" ")
                if len(parts) > 5:
                    idx = self.rng.randint(0, len(parts) - 1)
                    parts[idx] = parts[idx].upper() if self.rng.random() < 0.5 else parts[idx].lower()
                    new_instruction = " ".join(parts)
                else:
                    new_instruction = "[mutated] " + instruction
            elif mutation_type == "control_flow":
                marker = self.rng.choice(["sequentially", "in parallel", "with retry", "on failure"])
                new_instruction = f"{instruction} ({marker})"
            elif mutation_type == "domain":
                dom = self.rng.choice(list(DOMAIN_MAP.keys()))
                new_instruction = f"[{dom}] {instruction}"
            elif mutation_type == "constraint":
                constraint = self.rng.choice(["timeout", "rate limit", "max retries", "deadline"])
                new_instruction = f"{instruction} [constraint: {constraint}]"
            elif mutation_type == "semantic":
                new_instruction = f"Carefully {instruction.lower()}"
            else:
                new_instruction = instruction
            if "instruction" in transformed:
                transformed["instruction"] = new_instruction
            elif "input" in transformed:
                transformed["input"] = new_instruction
        transformed["mutation_history"] = mutations
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        return transformed

    def _regenerate_alternative_planning(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        instruction = transformed.get("instruction", transformed.get("input", ""))
        has_sequential = any(m in instruction.lower() for m in SEQUENTIAL_MARKERS)
        has_parallel = any(m in instruction.lower() for m in PARALLEL_MARKERS)
        if has_sequential and not has_parallel:
            new_instruction = instruction + " Execute these steps in parallel where possible."
        elif has_parallel:
            new_instruction = instruction + " Convert to sequential execution with dependency checks."
        else:
            plan_type = self.rng.choice(["sequential", "parallel", "state_machine", "pipeline"])
            new_instruction = f"[{plan_type}] " + instruction
        if "instruction" in transformed:
            transformed["instruction"] = new_instruction
        elif "input" in transformed:
            transformed["input"] = new_instruction
        output = transformed.get("output", transformed.get("reference", ""))
        if "output" in transformed:
            transformed["output"] = f"# Planning approach: restructured\n{output}"
        elif "reference" in transformed:
            transformed["reference"] = f"# Planning approach: restructured\n{output}"
        transformed["planning_type"] = "alternative"
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        return transformed

    def _regenerate_alternative_backend(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        current_backend = transformed.get("backend", "cloudslang")
        if current_backend in BACKEND_FORMATS:
            choices = [b for b in BACKEND_FORMATS if b != current_backend]
        else:
            choices = BACKEND_FORMATS
        new_backend = self.rng.choice(choices)
        transformed["backend"] = new_backend
        instruction = transformed.get("instruction", transformed.get("input", ""))
        if not instruction.startswith(f"[{new_backend}]"):
            new_instruction = f"[{new_backend}] {instruction}"
            if "instruction" in transformed:
                transformed["instruction"] = new_instruction
            elif "input" in transformed:
                transformed["input"] = new_instruction
        output = transformed.get("output", transformed.get("reference", ""))
        converted = f"# Converted to {new_backend} format\n" + output
        if "output" in transformed:
            transformed["output"] = converted
        elif "reference" in transformed:
            transformed["reference"] = converted
        transformed["original_backend"] = current_backend
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        return transformed

    def _regenerate_alternative_reasoning(self, sample: Dict) -> Dict:
        transformed = copy.deepcopy(sample)
        instruction = transformed.get("instruction", transformed.get("input", ""))
        reasoning_paths = [
            "chain_of_thought",
            "tree_of_thought",
            "re_a_ct",
            "step_back",
            "decomposition",
            "analogical",
        ]
        path = self.rng.choice(reasoning_paths)
        new_instruction = f"[{path}] " + instruction
        if "instruction" in transformed:
            transformed["instruction"] = new_instruction
        elif "input" in transformed:
            transformed["input"] = new_instruction
        output = transformed.get("output", transformed.get("reference", ""))
        reasoning_text = {
            "chain_of_thought": "# Reasoning: step by step\n" + output,
            "tree_of_thought": "# Reasoning: exploring branches\n" + output,
            "re_a_ct": "# Reasoning: observation -> action\n" + output,
            "step_back": "# Reasoning: abstract first\n" + output,
            "decomposition": "# Reasoning: decomposed into subtasks\n" + output,
            "analogical": "# Reasoning: by analogy\n" + output,
        }
        if "output" in transformed:
            transformed["output"] = reasoning_text.get(path, output)
        elif "reference" in transformed:
            transformed["reference"] = reasoning_text.get(path, output)
        transformed["reasoning_path"] = path
        transformed["original_sample_id"] = sample.get("sample_id", sample.get("id", ""))
        return transformed

    def _select_strategy(self, report: FailureReport) -> List[RegenerationStrategy]:
        category = report.category.lower()
        if "confidence" in category or "low" in category:
            return [RegenerationStrategy.DIFFICULTY_INCREASE, RegenerationStrategy.MUTATION_INCREASE]
        elif "reasoning" in category:
            return [RegenerationStrategy.ALTERNATIVE_REASONING, RegenerationStrategy.DIFFICULTY_INCREASE]
        elif "validation" in category or "syntax" in category:
            return [RegenerationStrategy.ALTERNATIVE_PLANNING, RegenerationStrategy.DOMAIN_INCREASE]
        elif "execution" in category or "runtime" in category:
            return [RegenerationStrategy.ALTERNATIVE_BACKEND, RegenerationStrategy.MUTATION_INCREASE]
        elif "benchmark" in category or "accuracy" in category:
            return [RegenerationStrategy.ALTERNATIVE_REASONING, RegenerationStrategy.DIFFICULTY_INCREASE]
        elif "domain" in category:
            return [RegenerationStrategy.DOMAIN_INCREASE, RegenerationStrategy.MUTATION_INCREASE]
        elif "edit" in category or "repair" in category:
            return [RegenerationStrategy.MUTATION_INCREASE, RegenerationStrategy.ALTERNATIVE_PLANNING]
        else:
            return [RegenerationStrategy.MUTATION_INCREASE, RegenerationStrategy.DIFFICULTY_INCREASE]

    def export_jsonl(self, result: RegenerationResult, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for sample in result.samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def export_json(self, result: RegenerationResult, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(result.to_json())
