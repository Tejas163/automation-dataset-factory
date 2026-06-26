import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable


BENCHMARK_TASKS = [
    "planning",
    "ir_generation",
    "cloudslang_generation",
    "uipath_generation",
    "camunda_generation",
    "temporal_generation",
    "langgraph_generation",
    "workflow_repair",
    "security_review",
    "finops_optimization",
    "execution_prediction",
    "tool_selection",
    "graph_reasoning",
    "backend_translation",
]


@dataclass
class TaskBenchmark:
    task_name: str
    num_samples: int = 0
    accuracy: float = 0.0
    bleu: float = 0.0
    rouge_l: float = 0.0
    exact_match: float = 0.0
    latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    passed: int = 0
    total: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "num_samples": self.num_samples,
            "accuracy": round(self.accuracy, 4),
            "bleu": round(self.bleu, 4),
            "rouge_l": round(self.rouge_l, 4),
            "exact_match": round(self.exact_match, 4),
            "latency_ms": round(self.latency_ms, 1),
            "tokens_per_second": round(self.tokens_per_second, 1),
            "passed": self.passed,
            "total": self.total,
        }


@dataclass
class BenchmarkResult:
    tasks: Dict[str, TaskBenchmark] = field(default_factory=dict)
    overall_accuracy: float = 0.0
    overall_latency_ms: float = 0.0
    total_tokens: int = 0
    total_time_seconds: float = 0.0
    num_tasks: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tasks": {k: v.to_dict() for k, v in self.tasks.items()},
            "overall_accuracy": round(self.overall_accuracy, 4),
            "overall_latency_ms": round(self.overall_latency_ms, 1),
            "total_tokens": self.total_tokens,
            "total_time_seconds": round(self.total_time_seconds, 2),
            "num_tasks": self.num_tasks,
        }

    def to_markdown(self) -> str:
        lines = ["# Benchmark Results\n"]
        lines.append(f"**Overall Accuracy:** {self.overall_accuracy:.2%}")
        lines.append(f"**Overall Latency:** {self.overall_latency_ms:.1f}ms")
        lines.append(f"**Total Tokens:** {self.total_tokens:,}")
        lines.append(f"**Total Time:** {self.total_time_seconds:.1f}s")
        lines.append("")
        lines.append("## Per-Task Results\n")
        lines.append("| Task | Samples | Accuracy | BLEU | ROUGE-L | EM | Latency (ms) | Tok/s |")
        lines.append("|------|---------|----------|------|---------|----|-------------|-------|")
        for name, task in sorted(self.tasks.items()):
            lines.append(
                f"| {name} | {task.num_samples} | {task.accuracy:.2%} | "
                f"{task.bleu:.4f} | {task.rouge_l:.4f} | {task.exact_match:.2%} | "
                f"{task.latency_ms:.1f} | {task.tokens_per_second:.1f} |"
            )
        return "\n".join(lines)


@dataclass
class BenchmarkConfig:
    tasks: List[str] = field(default_factory=lambda: BENCHMARK_TASKS.copy())
    num_samples_per_task: int = 20
    max_length: int = 2048
    max_new_tokens: int = 512
    temperature: float = 0.0
    batch_size: int = 1


class BenchmarkSuite:
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or BenchmarkConfig()
        self.result = BenchmarkResult()

    def run(
        self,
        model,
        tokenizer,
        task_data: Optional[Dict[str, List[Dict]]] = None,
        predict_fn: Optional[Callable] = None,
    ) -> BenchmarkResult:
        start = time.time()
        total_tokens = 0

        for task_name in self.config.tasks:
            data = (task_data or {}).get(task_name, [])
            if not data:
                samples = self._generate_dummy_samples(task_name)
            else:
                samples = data[:self.config.num_samples_per_task]

            task_result = self._run_task(model, tokenizer, task_name, samples, predict_fn)
            self.result.tasks[task_name] = task_result
            total_tokens += task_result.num_samples * 50

        self.result.total_tokens = total_tokens
        self.result.total_time_seconds = time.time() - start
        self.result.num_tasks = len(self.result.tasks)

        if self.result.tasks:
            self.result.overall_accuracy = sum(
                t.accuracy for t in self.result.tasks.values()
            ) / len(self.result.tasks)
            self.result.overall_latency_ms = sum(
                t.latency_ms for t in self.result.tasks.values()
            ) / len(self.result.tasks)

        return self.result

    def _run_task(
        self,
        model,
        tokenizer,
        task_name: str,
        samples: List[Dict],
        predict_fn: Optional[Callable],
    ) -> TaskBenchmark:
        passed = 0
        total = len(samples)
        total_latency = 0.0
        total_tokens_generated = 0

        for sample in samples:
            prompt = sample.get("instruction", sample.get("input", ""))
            reference = sample.get("output", sample.get("reference", ""))
            start = time.time()

            if predict_fn:
                prediction = predict_fn(prompt)
            elif model is not None and tokenizer is not None:
                try:
                    import torch
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.max_length)
                    device = next(model.parameters()).device
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=self.config.max_new_tokens,
                        temperature=self.config.temperature or 1.0,
                        do_sample=self.config.temperature > 0,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
                    prediction = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                    total_tokens_generated += gen[0].shape[0] - inputs["input_ids"].shape[1]
                except Exception:
                    prediction = ""
            else:
                prediction = ""

            elapsed = (time.time() - start) * 1000
            total_latency += elapsed

            if prediction.strip().lower() == reference.strip().lower():
                passed += 1

        latency_ms = total_latency / max(total, 1)
        tokens_per_second = total_tokens_generated / max(total_latency / 1000, 0.001)

        accuracy = passed / max(total, 1)

        return TaskBenchmark(
            task_name=task_name,
            num_samples=total,
            accuracy=accuracy,
            passed=passed,
            total=total,
            latency_ms=latency_ms,
            tokens_per_second=tokens_per_second,
        )

    def _generate_dummy_samples(self, task_name: str) -> List[Dict]:
        return [
            {
                "instruction": f"Perform {task_name} task",
                "output": f"Executed {task_name} successfully",
            }
        ]

    def add_custom_task(self, name: str, data: List[Dict]):
        self.config.tasks.append(name)

    def save_result(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.result.to_markdown())

    def save_result_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.result.to_dict(), f, indent=2)

    def reset(self):
        self.result = BenchmarkResult()
