import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional
from ..ir.models import Workflow, SFTRecord, SFTMetadata
from ..synthesis.engine import SynthesisEngine, SynthesisConfig
from ..instructions.generators import InstructionEngine


@dataclass
class BenchmarkConfig:
    num_workflows: int = 100
    seed: int = 42
    domains: List[str] = field(default_factory=lambda: ["cloud_compute", "devops_pipeline", "security_operations", "monitoring_incident"])
    held_out_domains: List[str] = field(default_factory=lambda: ["database", "kubernetes", "finops"])
    output_dir: str = "benchmarks"
    num_instructions_per_workflow: int = 5


@dataclass
class BenchmarkSet:
    name: str
    records: List[SFTRecord]
    description: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


class BenchmarkGenerator:
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or BenchmarkConfig()
        self.rng = random.Random(config.seed)
        self.instruction_engine = InstructionEngine(seed=config.seed)

    def generate_planning_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed, strategy="planning_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("workflow_planning"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="workflow_planning", records=records, description="Workflow planning from natural language")

    def generate_repair_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 1, strategy="template_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("workflow_repair"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="workflow_repair", records=records, description="Workflow repair and bug detection")

    def generate_translation_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 2, strategy="template_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        families = ["graph_backend_translation", "backend_translate_cloudslang_langgraph", "backend_translate_cloudslang_camunda"]
        for wf in engine.generate():
            fam = self.rng.choice(families)
            try:
                tf = TaskFamily(fam)
                gen = self.instruction_engine._generator_for_family(tf)
                if gen:
                    wf_dict = wf.to_dict()
                    for rec in gen.generate(wf, wf.id, wf_dict):
                        records.append(rec)
                        if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                            break
            except Exception:
                continue
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="workflow_translation", records=records, description="Cross-backend workflow translation")

    def generate_optimization_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 3, strategy="template_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("workflow_optimization"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="workflow_optimization", records=records, description="Workflow optimization and cost analysis")

    def generate_execution_prediction_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 4, strategy="template_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("execution_prediction"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="execution_prediction", records=records, description="Execution path prediction")

    def generate_failure_analysis_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 5, strategy="template_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("trace_failure_analysis"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="failure_analysis", records=records, description="Failure analysis from execution traces")

    def generate_tool_selection_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 6, strategy="planning_only", validate=False, repair=False, deduplicate=False, domains=self.config.domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("tool_selection"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="tool_selection", records=records, description="Tool and API selection")

    def generate_graph_reasoning_benchmark(self) -> BenchmarkSet:
        config = SynthesisConfig(num_workflows=self.config.num_workflows, seed=self.config.seed + 7, strategy="balanced", validate=False, repair=False, deduplicate=False, domains=self.config.domains + self.config.held_out_domains)
        engine = SynthesisEngine(config)
        records = []
        for wf in engine.generate():
            gen = self.instruction_engine._generator_for_family(TaskFamily("graph_reasoning"))
            if gen:
                wf_dict = wf.to_dict()
                for rec in gen.generate(wf, wf.id, wf_dict):
                    records.append(rec)
                    if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                        break
            if len(records) >= self.config.num_instructions_per_workflow * self.config.num_workflows:
                break
        return BenchmarkSet(name="graph_reasoning", records=records, description="Graph structure reasoning and analysis")

    def generate_all(self) -> List[BenchmarkSet]:
        return [
            self.generate_planning_benchmark(),
            self.generate_repair_benchmark(),
            self.generate_translation_benchmark(),
            self.generate_optimization_benchmark(),
            self.generate_execution_prediction_benchmark(),
            self.generate_failure_analysis_benchmark(),
            self.generate_tool_selection_benchmark(),
            self.generate_graph_reasoning_benchmark(),
        ]

    def export_benchmark(self, benchmark: BenchmarkSet, path: str):
        import json
        with open(path, 'w', encoding='utf-8') as f:
            for rec in benchmark.records:
                f.write(json.dumps(rec.to_dict(), default=str) + '\n')


from ..instructions.base import TaskFamily
