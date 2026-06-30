import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from ..training.curriculum import CurriculumPlanner, CurriculumStage, DIFFICULTY_ORDER
from ..training.sequence_builder import SequenceBuilder, TrainingSequence
from ..training.packing import SequencePacker, PackedSequence
from ..training.tokenizer import TrainingTokenizer
from ..training.statistics import TrainingStatistics
from ..training.validation import TrainingValidator
from ..ir.models import SFTRecord


@dataclass
class StageResult:
    """Result metrics for a single curriculum training stage."""

    stage_name: str
    sequence_length: int
    records_processed: int
    sequences_generated: int
    packed_sequences: int
    total_tokens: int
    loss: Optional[float] = None
    elapsed_seconds: float = 0.0
    completed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert stage result to a serializable dictionary."""
        return {
            "stage_name": self.stage_name,
            "sequence_length": self.sequence_length,
            "records_processed": self.records_processed,
            "sequences_generated": self.sequences_generated,
            "packed_sequences": self.packed_sequences,
            "total_tokens": self.total_tokens,
            "loss": self.loss,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "completed": self.completed,
        }


@dataclass
class CurriculumSummary:
    """Aggregated summary of all curriculum training stages."""

    stages: List[StageResult] = field(default_factory=list)
    total_records: int = 0
    total_sequences: int = 0
    total_tokens: int = 0
    total_elapsed: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stages": [s.to_dict() for s in self.stages],
            "total_records": self.total_records,
            "total_sequences": self.total_sequences,
            "total_tokens": self.total_tokens,
            "total_elapsed": round(self.total_elapsed, 1),
        }

    def to_markdown(self) -> str:
        lines = ["# Curriculum Training Summary\n"]
        for s in self.stages:
            lines.append(f"## Stage: {s.stage_name}")
            lines.append(f"- Sequence Length: {s.sequence_length}")
            lines.append(f"- Records: {s.records_processed}")
            lines.append(f"- Sequences: {s.sequences_generated}")
            lines.append(f"- Packed Sequences: {s.packed_sequences}")
            lines.append(f"- Total Tokens: {s.total_tokens:,}")
            if s.loss is not None:
                lines.append(f"- Loss: {s.loss:.4f}")
            lines.append(f"- Elapsed: {s.elapsed_seconds:.1f}s")
            lines.append("")
        lines.append(f"**Total Records:** {self.total_records}")
        lines.append(f"**Total Sequences:** {self.total_sequences}")
        lines.append(f"**Total Tokens:** {self.total_tokens:,}")
        lines.append(f"**Total Elapsed:** {self.total_elapsed:.1f}s")
        return "\n".join(lines)


@dataclass
class CurriculumRunnerConfig:
    sequence_lengths: List[int] = field(default_factory=lambda: [1024, 2048, 4096, 8192])
    difficulty_progression: List[str] = field(default_factory=lambda: ["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"])
    epochs_per_stage: int = 1
    save_every_stage: bool = True
    eval_after_stage: bool = True
    max_seq_length: int = 8192


class CurriculumRunner:
    def __init__(
        self,
        planner: CurriculumPlanner,
        tokenizer: TrainingTokenizer,
        packer: SequencePacker,
        config: Optional[CurriculumRunnerConfig] = None,
    ):
        self.planner = planner
        self.tokenizer = tokenizer
        self.packer = packer
        self.config = config or CurriculumRunnerConfig()
        self.summary = CurriculumSummary()
        self.stats = TrainingStatistics()

    def build_auto_stages(self):
        self.planner.clear()
        for i, length in enumerate(self.config.sequence_lengths):
            max_diff_idx = min(i, len(self.config.difficulty_progression) - 1)
            stage = CurriculumStage(
                name=f"stage_{i + 1}",
                difficulty_levels=self.config.difficulty_progression[:max_diff_idx + 1],
                sequence_length=length,
                proportion=1.0 / len(self.config.sequence_lengths),
                order=i + 1,
            )
            self.planner.add_stage(stage)

    def assign_stage(self, record: SFTRecord) -> Optional[CurriculumStage]:
        return self.planner.assign(record)

    def get_stage_sequence_length(self, record: SFTRecord, default: int = 2048) -> int:
        return self.planner.get_sequence_length(record, default)

    def stage_stream(
        self,
        records: Iterator[SFTRecord],
        stage: CurriculumStage,
        sequence_format: str = "chat",
    ) -> Iterator[PackedSequence]:
        builder = SequenceBuilder(self.tokenizer, format=sequence_format, max_length=stage.sequence_length)
        packer = SequencePacker(
            max_length=stage.sequence_length,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            eos_token_id=self.tokenizer.eos_token_id or 50256,
        )

        for record in records:
            seq = builder.build(record)
            if seq is not None:
                yield from packer.pack(iter([seq]))

    def execute_stage(
        self,
        records: Iterator[SFTRecord],
        stage: CurriculumStage,
        sequence_format: str = "chat",
    ) -> StageResult:
        start = time.time()
        records_processed = 0
        sequences_generated = 0
        packed_sequences = 0
        total_tokens = 0

        for packed in self.stage_stream(records, stage, sequence_format):
            packed_sequences += 1
            total_tokens += packed.sequence_length
            sequences_generated += packed.num_sequences
            records_processed += packed.num_sequences

        elapsed = time.time() - start
        result = StageResult(
            stage_name=stage.name,
            sequence_length=stage.sequence_length,
            records_processed=records_processed,
            sequences_generated=sequences_generated,
            packed_sequences=packed_sequences,
            total_tokens=total_tokens,
            elapsed_seconds=elapsed,
            completed=True,
        )
        self.summary.stages.append(result)
        self.summary.total_records += records_processed
        self.summary.total_sequences += sequences_generated
        self.summary.total_tokens += total_tokens
        self.summary.total_elapsed += elapsed
        return result

    def run_all_stages(
        self,
        records_by_difficulty: Dict[str, List[SFTRecord]],
        sequence_format: str = "chat",
    ) -> CurriculumSummary:
        self.build_auto_stages()
        for stage in self.planner.stages:
            stage_records = []
            for diff in stage.difficulty_levels:
                stage_records.extend(records_by_difficulty.get(diff, []))
            if not stage_records:
                continue
            self.execute_stage(iter(stage_records), stage, sequence_format)
        return self.summary

    def save_summary(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.summary.to_markdown())

    def save_summary_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.summary.to_dict(), f, indent=2)

    def reset(self):
        self.summary = CurriculumSummary()
        self.stats = TrainingStatistics()
