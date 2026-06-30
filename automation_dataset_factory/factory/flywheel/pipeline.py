import json
import os
import time
import copy
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Dict, List, Generator, Optional, Tuple


class FlywheelStage(str, Enum):
    MODEL = "model"
    BENCHMARK = "benchmark"
    FAILURE_ANALYSIS = "failure_analysis"
    HARD_EXAMPLE_MINING = "hard_example_mining"
    TARGETED_GENERATION = "targeted_generation"
    TRAINING_DATASET = "training_dataset"
    FINE_TUNE = "fine_tune"
    BENCHMARK_AGAIN = "benchmark_again"


@dataclass
class FlywheelConfig:
    model_name: str = ""
    dataset_version: str = ""
    max_iterations: int = 5
    improvement_threshold: float = 0.01
    output_dir: str = "flywheel"
    resume_path: Optional[str] = None
    streaming: bool = True
    memory_limit_mb: int = 1024
    eval_batch_size: int = 32
    hard_examples_per_type: int = 50
    regenerate_samples: int = 100


@dataclass
class FlywheelResult:
    iterations: List[Dict[str, Any]] = field(default_factory=list)
    total_iterations: int = 0
    initial_score: float = 0.0
    final_score: float = 0.0
    improvement: float = 0.0
    converged: bool = False
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def summary(self) -> Dict[str, Any]:
        return {
            "total_iterations": self.total_iterations,
            "initial_score": round(self.initial_score, 4),
            "final_score": round(self.final_score, 4),
            "improvement": round(self.improvement, 4),
            "converged": self.converged,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


class DataFlywheel:
    def __init__(self, config: Optional[FlywheelConfig] = None):
        self.config = config or FlywheelConfig()
        self.result = FlywheelResult()

    def run(
        self,
        model,
        tokenizer,
        eval_samples: List[Dict],
        train_samples: List[Dict],
        callbacks: Optional[Dict[str, Callable]] = None,
    ) -> FlywheelResult:
        start_time = time.time()
        callbacks = callbacks or {}
        prev_score = 0.0
        current_train = list(train_samples)
        current_eval = list(eval_samples)

        if self.config.resume_path and os.path.exists(self.config.resume_path):
            state = self.load_checkpoint(self.config.resume_path)
            self.result = state.get("result", FlywheelResult())
            prev_score = state.get("prev_score", 0.0)
            current_train = state.get("train_samples", current_train)
            current_eval = state.get("eval_samples", current_eval)
            iteration_start = self.result.total_iterations
        else:
            iteration_start = 0

        for iteration in range(iteration_start, self.config.max_iterations):
            iter_result = self.run_iteration(model, tokenizer, current_eval, current_train, iteration, callbacks)

            self.result.iterations.append(iter_result)
            self.result.total_iterations = iteration + 1

            current_score = iter_result.get("overall_score", 0.0)
            if iteration == 0:
                self.result.initial_score = current_score
            self.result.final_score = current_score

            if iteration > 0 and prev_score > 0:
                improvement = (current_score - prev_score) / prev_score
                if improvement < self.config.improvement_threshold:
                    self.result.converged = True
                    break

            prev_score = current_score

            checkpoint_state = {
                "result": asdict(self.result),
                "prev_score": prev_score,
                "iteration": iteration,
                "train_samples": current_train,
                "eval_samples": current_eval,
            }
            self.save_checkpoint(checkpoint_state, os.path.join(self.config.output_dir, f"checkpoint_iter_{iteration}.json"))

            new_samples = iter_result.get("new_samples", [])
            if new_samples:
                current_train.extend(new_samples)

        self.result.elapsed_seconds = time.time() - start_time
        self.result.improvement = self.result.final_score - self.result.initial_score
        return self.result

    def run_iteration(
        self,
        model,
        tokenizer,
        eval_samples: List[Dict],
        train_samples: List[Dict],
        iteration: int,
        callbacks: Optional[Dict[str, Callable]] = None,
    ) -> Dict:
        callbacks = callbacks or {}
        result = {"iteration": iteration}

        eval_result = self._benchmark(model, tokenizer, eval_samples)
        result.update(eval_result)
        result["stage"] = FlywheelStage.BENCHMARK.value

        analysis = self._analyze_failures(eval_result, eval_samples)
        result["failure_analysis"] = analysis

        hard_examples = self._mine_hard_examples(eval_result, analysis, eval_samples)
        result["hard_examples"] = hard_examples

        new_samples = self._generate_targeted(analysis, hard_examples, eval_samples)
        result["new_samples"] = new_samples

        enhanced_dataset = self._build_training_dataset(train_samples, new_samples)
        result["enhanced_size"] = len(enhanced_dataset)

        fine_tune_fn = callbacks.get("fine_tune")
        if fine_tune_fn:
            fine_tune_fn(model, tokenizer, enhanced_dataset, iteration)
            result["fine_tuned"] = True

        final_eval = self._benchmark(model, tokenizer, eval_samples)
        result["final_score"] = final_eval.get("overall_score", 0.0)
        result["score_delta"] = result["final_score"] - result.get("overall_score", 0.0)
        result["stage"] = FlywheelStage.BENCHMARK_AGAIN.value

        return result

    def _benchmark(self, model, tokenizer, samples) -> Dict:
        from ..evaluation import ModelEvaluator, EvaluationConfig

        config = EvaluationConfig(
            batch_size=self.config.eval_batch_size,
            memory_limit_mb=self.config.memory_limit_mb,
        )
        evaluator = ModelEvaluator(config=config)
        backend_scores = {}
        all_scores = []

        batch_size = self.config.eval_batch_size
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            try:
                result = evaluator.evaluate(model, tokenizer, batch)
                if hasattr(result, "to_dict"):
                    rdict = result.to_dict()
                else:
                    rdict = result
                for backend, metrics in rdict.get("per_backend", {}).items():
                    if backend not in backend_scores:
                        backend_scores[backend] = []
                    if isinstance(metrics, dict):
                        backend_scores[backend].append(metrics.get("f1", metrics.get("accuracy", 0.0)))
                    else:
                        backend_scores[backend].append(float(metrics))
                if isinstance(result, (int, float)):
                    all_scores.append(float(result))
            except Exception:
                continue

        avg_backend_scores = {}
        for backend, scores in backend_scores.items():
            avg_backend_scores[backend] = sum(scores) / len(scores) if scores else 0.0

        overall = sum(avg_backend_scores.values()) / len(avg_backend_scores) if avg_backend_scores else 0.0
        if all_scores:
            overall = sum(all_scores) / len(all_scores)

        return {
            "overall_score": overall,
            "per_backend": avg_backend_scores,
            "num_evaluated": len(samples),
        }

    def _analyze_failures(self, eval_result: Dict, samples: List[Dict]) -> Dict:
        from ..error_analysis import ErrorAnalyzer, AnalysisConfig

        config = AnalysisConfig()
        analyzer = ErrorAnalyzer(config=config)

        failures = {}
        per_backend = eval_result.get("per_backend", {})
        for backend, score in per_backend.items():
            if isinstance(score, dict):
                backend_score = score.get("f1", score.get("accuracy", 0.0))
            else:
                backend_score = score
            if backend_score < 0.7:
                backend_samples = [s for s in samples if s.get("backend", s.get("domain", "")) == backend]
                try:
                    report = analyzer.analyze(backend_samples)
                    failures[backend] = {
                        "score": backend_score,
                        "num_failures": len(backend_samples),
                        "categories": report.categories if hasattr(report, "categories") else {},
                    }
                except Exception:
                    failures[backend] = {
                        "score": backend_score,
                        "num_failures": len(backend_samples),
                        "categories": {},
                    }

        return {
            "total_failures": sum(f["num_failures"] for f in failures.values()),
            "failed_backends": list(failures.keys()),
            "details": failures,
        }

    def _mine_hard_examples(self, eval_result: Dict, analysis_result: Dict, samples: List[Dict]) -> Dict:
        hard_examples = {}
        failed_backends = analysis_result.get("failed_backends", [])

        hard_count = self.config.hard_examples_per_type
        if not failed_backends:
            sorted_by_score = sorted(
                eval_result.get("per_backend", {}).items(),
                key=lambda x: x[1] if not isinstance(x[1], dict) else x[1].get("f1", x[1].get("accuracy", 0.0)),
            )
            if sorted_by_score:
                worst_backend = sorted_by_score[0][0]
                failed_backends = [worst_backend]

        for backend in failed_backends:
            backend_samples = [s for s in samples if s.get("backend", s.get("domain", "")) == backend]
            hard_examples[backend] = backend_samples[:hard_count]

        return {
            "num_hard_examples": sum(len(v) for v in hard_examples.values()),
            "per_backend": {k: len(v) for k, v in hard_examples.items()},
            "examples": hard_examples,
        }

    def _generate_targeted(self, analysis_result: Dict, hard_examples: Dict, samples: List[Dict]) -> List[Dict]:
        from ..regeneration import RegenerationEngine

        engine = RegenerationEngine(config={})
        new_samples = []
        examples = hard_examples.get("examples", {})
        regenerate_count = self.config.regenerate_samples

        for backend, backend_examples in examples.items():
            if not backend_examples:
                continue
            per_backend_count = max(1, regenerate_count // max(len(examples), 1))
            for i in range(per_backend_count):
                template = backend_examples[i % len(backend_examples)]
                try:
                    generated = engine.regenerate(template, backend=backend)
                    if isinstance(generated, dict):
                        generated["backend"] = backend
                        new_samples.append(generated)
                    elif isinstance(generated, list):
                        for g in generated:
                            if isinstance(g, dict):
                                g.setdefault("backend", backend)
                                new_samples.append(g)
                except Exception:
                    continue

        return new_samples

    def _build_training_dataset(self, original_samples: List[Dict], new_samples: List[Dict]) -> List[Dict]:
        combined = list(original_samples)
        seen_prompts = set()
        for s in original_samples:
            p = s.get("prompt", s.get("instruction", s.get("input", "")))
            if isinstance(p, str):
                seen_prompts.add(p)

        for s in new_samples:
            p = s.get("prompt", s.get("instruction", s.get("input", "")))
            if isinstance(p, str) and p not in seen_prompts:
                seen_prompts.add(p)
                combined.append(s)

        return combined

    def _check_convergence(self, prev_score: float, current_score: float) -> bool:
        if prev_score <= 0:
            return False
        improvement = (current_score - prev_score) / prev_score
        return improvement < self.config.improvement_threshold

    def save_checkpoint(self, state: Dict, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

    def load_checkpoint(self, path: str) -> Dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
