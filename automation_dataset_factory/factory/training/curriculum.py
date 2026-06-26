from dataclasses import dataclass, field
from typing import Dict, List, Iterator, Optional, Set, Tuple

from ..ir.models import SFTRecord


DIFFICULTY_ORDER = ["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]
SUPPORTED_SEQUENCE_LENGTHS = [1024, 2048, 4096, 8192]


@dataclass
class CurriculumStage:
    name: str
    difficulty_levels: List[str] = field(default_factory=lambda: ["BEGINNER"])
    domains: List[str] = field(default_factory=list)
    sequence_length: int = 1024
    proportion: float = 1.0
    order: int = 0


@dataclass
class CurriculumSchedule:
    stages: List[CurriculumStage] = field(default_factory=list)
    total_records: int = 0

    def to_dict(self) -> List[Dict]:
        return [{
            "name": s.name,
            "difficulty_levels": s.difficulty_levels,
            "domains": s.domains,
            "sequence_length": s.sequence_length,
            "proportion": s.proportion,
            "order": s.order,
        } for s in self.stages]

    def to_markdown(self) -> str:
        lines = ["# Curriculum Schedule\n"]
        for s in self.stages:
            lines.append(f"## Stage {s.order}: {s.name}")
            lines.append(f"- Difficulties: {', '.join(s.difficulty_levels)}")
            lines.append(f"- Sequence Length: {s.sequence_length}")
            lines.append(f"- Proportion: {s.proportion:.0%}")
            if s.domains:
                lines.append(f"- Domains: {', '.join(s.domains)}")
            lines.append("")
        return "\n".join(lines)


class CurriculumPlanner:
    def __init__(self):
        self.stages: List[CurriculumStage] = []

    def build_default_stages(self, max_sequence_length: int = 8192):
        lengths = [sl for sl in SUPPORTED_SEQUENCE_LENGTHS if sl <= max_sequence_length]
        if not lengths:
            lengths = [8192]

        self.stages = []
        for i, length in enumerate(lengths):
            max_diff_idx = min(i, len(DIFFICULTY_ORDER) - 1)
            stage = CurriculumStage(
                name=f"stage_{i + 1}",
                difficulty_levels=DIFFICULTY_ORDER[:max_diff_idx + 1],
                sequence_length=length,
                proportion=1.0 / len(lengths),
                order=i + 1,
            )
            self.stages.append(stage)

    def build_difficulty_stages(self):
        self.stages = []
        for i, diff in enumerate(DIFFICULTY_ORDER):
            length_idx = min(i, len(SUPPORTED_SEQUENCE_LENGTHS) - 1)
            stage = CurriculumStage(
                name=f"difficulty_{diff.lower()}",
                difficulty_levels=[diff],
                sequence_length=SUPPORTED_SEQUENCE_LENGTHS[length_idx],
                proportion=0.25,
                order=i + 1,
            )
            self.stages.append(stage)

    def build_domain_stages(self, domains: List[str]):
        self.stages = []
        for i, domain in enumerate(domains):
            stage = CurriculumStage(
                name=f"domain_{domain.lower().replace(' ', '_')}",
                difficulty_levels=list(DIFFICULTY_ORDER),
                domains=[domain],
                sequence_length=SUPPORTED_SEQUENCE_LENGTHS[0],
                proportion=1.0 / len(domains),
                order=i + 1,
            )
            self.stages.append(stage)

    def add_stage(self, stage: CurriculumStage):
        stage.order = len(self.stages) + 1
        self.stages.append(stage)

    def assign(self, record: SFTRecord) -> Optional[CurriculumStage]:
        for stage in self.stages:
            if record.difficulty in stage.difficulty_levels:
                if not stage.domains or record.domain in stage.domains:
                    return stage
            if stage.domains and record.domain in stage.domains:
                if not stage.difficulty_levels or record.difficulty in stage.difficulty_levels:
                    return stage
        if self.stages:
            return self.stages[-1]
        return None

    def get_stage(self, name: str) -> Optional[CurriculumStage]:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None

    def get_sequence_length(self, record: SFTRecord, default: int = 2048) -> int:
        stage = self.assign(record)
        if stage:
            return stage.sequence_length
        return default

    def split_by_stage(
        self,
        records: Iterator[Tuple[SFTRecord, int, int]],
    ) -> Dict[str, List[Tuple[SFTRecord, int, int]]]:
        result: Dict[str, List[Tuple[SFTRecord, int, int]]] = {}
        for record, token_count, output_tokens in records:
            stage = self.assign(record)
            stage_name = stage.name if stage else "default"
            if stage_name not in result:
                result[stage_name] = []
            result[stage_name].append((record, token_count, output_tokens))
        return result

    def clear(self):
        self.stages.clear()

    @property
    def stage_count(self) -> int:
        return len(self.stages)

    def get_schedule(self) -> CurriculumSchedule:
        return CurriculumSchedule(stages=self.stages)
