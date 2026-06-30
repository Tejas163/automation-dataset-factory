import csv
import json
import os
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Tuple


class ExampleType(str, Enum):
    LOWEST_CONFIDENCE = "lowest_confidence"
    LONGEST_REASONING = "longest_reasoning"
    MOST_EDITS_REQUIRED = "most_edits_required"
    VALIDATION_FAILURE = "validation_failure"
    EXECUTION_FAILURE = "execution_failure"
    BENCHMARK_FAILURE = "benchmark_failure"


EXAMPLE_TYPES = [
    ExampleType.LOWEST_CONFIDENCE,
    ExampleType.LONGEST_REASONING,
    ExampleType.MOST_EDITS_REQUIRED,
    ExampleType.VALIDATION_FAILURE,
    ExampleType.EXECUTION_FAILURE,
    ExampleType.BENCHMARK_FAILURE,
]


@dataclass
class EvaluationSample:
    sample_id: str = ""
    prompt: str = ""
    reference: str = ""
    prediction: str = ""
    backend: str = ""
    confidence: float = 1.0
    reasoning_length: int = 0
    edits_required: int = 0
    validation_passed: bool = True
    execution_passed: bool = True
    benchmark_passed: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HardExample:
    sample_id: str
    prompt: str
    reference: str
    prediction: str
    example_type: ExampleType
    score: float
    backend: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    reasoning_length: int = 0
    edits_required: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "prompt": self.prompt,
            "reference": self.reference,
            "prediction": self.prediction,
            "example_type": self.example_type.value,
            "score": round(self.score, 4),
            "backend": self.backend,
            "metadata": self.metadata,
            "confidence": round(self.confidence, 4),
            "reasoning_length": self.reasoning_length,
            "edits_required": self.edits_required,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class MiningConfig:
    max_examples_per_type: int = 100
    confidence_threshold: float = 0.3
    min_reasoning_length: int = 100
    min_edits_required: int = 3
    streaming: bool = True
    resume_path: Optional[str] = None


@dataclass
class MiningResult:
    examples: List[HardExample]
    by_type: Dict[str, List[HardExample]]
    total_examples: int
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_examples": self.total_examples,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "by_type": {k: len(v) for k, v in self.by_type.items()},
            "examples": [e.to_dict() for e in self.examples],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def summary(self) -> str:
        lines = ["Hard Example Mining Results"]
        lines.append(f"  Total examples: {self.total_examples}")
        lines.append(f"  Elapsed: {self.elapsed_seconds:.1f}s")
        for etype, items in self.by_type.items():
            lines.append(f"  {etype}: {len(items)}")
        return "\n".join(lines)


class HardExampleMiner:
    def __init__(self, config: Optional[MiningConfig] = None):
        self.config = config or MiningConfig()

    def mine(
        self,
        samples: List[EvaluationSample],
        evaluation_results: Optional[Dict] = None,
    ) -> MiningResult:
        start = time.time()
        seen_ids: set = set()
        all_examples: List[HardExample] = []
        total_types = len(EXAMPLE_TYPES)
        resume_data: Dict[str, set] = {}
        if self.config.resume_path and os.path.exists(self.config.resume_path):
            with open(self.config.resume_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            entry = json.loads(line)
                            et = entry.get("example_type", "")
                            sid = entry.get("sample_id", "")
                            if et not in resume_data:
                                resume_data[et] = set()
                            resume_data[et].add(sid)
                        except json.JSONDecodeError:
                            continue

        miners: List[Tuple[str, str, str]] = [
            ("lowest_confidence", "mine_lowest_confidence", ExampleType.LOWEST_CONFIDENCE.value),
            ("longest_reasoning", "mine_longest_reasoning", ExampleType.LONGEST_REASONING.value),
            ("most_edits_required", "mine_most_edits_required", ExampleType.MOST_EDITS_REQUIRED.value),
            ("validation_failure", "mine_validation_failures", ExampleType.VALIDATION_FAILURE.value),
            ("execution_failure", "mine_execution_failures", ExampleType.EXECUTION_FAILURE.value),
            ("benchmark_failure", "mine_benchmark_failures", ExampleType.BENCHMARK_FAILURE.value),
        ]

        mined_by_type: Dict[str, List[HardExample]] = {}

        for idx, (method_name, _, etype_val) in enumerate(miners):
            progress = int((idx + 1) / total_types * 100)
            if self.config.streaming:
                yield (progress, str(etype_val))

            method = getattr(self, f"mine_{method_name}")
            mined = method(samples)
            skipped_ids = resume_data.get(etype_val, set())
            filtered = [ex for ex in mined if ex.sample_id not in skipped_ids and ex.sample_id not in seen_ids]
            for ex in filtered:
                seen_ids.add(ex.sample_id)
            mined_by_type[etype_val] = filtered
            all_examples.extend(filtered)

        elapsed = time.time() - start
        return MiningResult(
            examples=all_examples,
            by_type=mined_by_type,
            total_examples=len(all_examples),
            elapsed_seconds=elapsed,
        )

    def mine_lowest_confidence(self, samples: List[EvaluationSample]) -> List[HardExample]:
        threshold = self.config.confidence_threshold
        candidates = [s for s in samples if s.confidence < threshold]
        candidates.sort(key=lambda s: s.confidence)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.LOWEST_CONFIDENCE,
                score=1.0 - s.confidence,
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def mine_longest_reasoning(self, samples: List[EvaluationSample]) -> List[HardExample]:
        threshold = self.config.min_reasoning_length
        candidates = [s for s in samples if s.reasoning_length > threshold]
        candidates.sort(key=lambda s: s.reasoning_length, reverse=True)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.LONGEST_REASONING,
                score=s.reasoning_length / max(s.reasoning_length, 1),
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def mine_most_edits_required(self, samples: List[EvaluationSample]) -> List[HardExample]:
        threshold = self.config.min_edits_required
        candidates = [s for s in samples if s.edits_required > threshold]
        candidates.sort(key=lambda s: s.edits_required, reverse=True)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.MOST_EDITS_REQUIRED,
                score=s.edits_required / max(s.edits_required, 1),
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def mine_validation_failures(self, samples: List[EvaluationSample]) -> List[HardExample]:
        candidates = [s for s in samples if not s.validation_passed]
        candidates.sort(key=lambda s: s.sample_id)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.VALIDATION_FAILURE,
                score=1.0,
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def mine_execution_failures(self, samples: List[EvaluationSample]) -> List[HardExample]:
        candidates = [s for s in samples if not s.execution_passed]
        candidates.sort(key=lambda s: s.sample_id)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.EXECUTION_FAILURE,
                score=1.0,
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def mine_benchmark_failures(self, samples: List[EvaluationSample]) -> List[HardExample]:
        candidates = [s for s in samples if not s.benchmark_passed]
        candidates.sort(key=lambda s: s.sample_id)
        top = candidates[: self.config.max_examples_per_type]
        return [
            HardExample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                reference=s.reference,
                prediction=s.prediction,
                example_type=ExampleType.BENCHMARK_FAILURE,
                score=1.0,
                backend=s.backend,
                metadata=s.metadata,
                confidence=s.confidence,
                reasoning_length=s.reasoning_length,
                edits_required=s.edits_required,
            )
            for s in top
        ]

    def export_jsonl(self, result: MiningResult, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for ex in result.examples:
                f.write(ex.to_json() + "\n")

    def export_csv(self, result: MiningResult, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        if not result.examples:
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
            return
        keys = list(result.examples[0].to_dict().keys())
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for ex in result.examples:
                writer.writerow(ex.to_dict())
