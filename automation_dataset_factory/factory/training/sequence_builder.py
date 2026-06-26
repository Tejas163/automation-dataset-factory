from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Any

from ..ir.models import SFTRecord
from .tokenizer import TrainingTokenizer


@dataclass
class TrainingSequence:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]
    record_id: str = ""
    domain: str = ""
    difficulty: str = ""
    task_family: str = ""
    backend: str = ""
    length: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "record_id": self.record_id,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "task_family": self.task_family,
            "backend": self.backend,
            "length": len(self.input_ids),
        }


class SequenceBuilder:
    def __init__(
        self,
        tokenizer: TrainingTokenizer,
        format: str = "chat",
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.format = format
        self.max_length = max_length

    def build(self, record: SFTRecord) -> Optional[TrainingSequence]:
        if self.format == "chat":
            return self._build_chat(record)
        elif self.format == "instruction":
            return self._build_instruction(record)
        elif self.format == "text":
            return self._build_text(record)
        return self._build_chat(record)

    def build_stream(self, records: Iterator[SFTRecord]) -> Iterator[TrainingSequence]:
        for record in records:
            seq = self.build(record)
            if seq is not None:
                yield seq

    def build_from_chat(self, messages: List[Dict[str, str]], record: SFTRecord) -> Optional[TrainingSequence]:
        try:
            encoded = self.tokenizer.encode_chat(messages, max_length=self.max_length)
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            labels = input_ids.copy()
            return TrainingSequence(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                record_id=record.id,
                domain=record.domain,
                difficulty=record.difficulty,
                task_family=record.metadata.task_family,
                backend=record.metadata.backend,
                length=len(input_ids),
            )
        except Exception:
            return None

    def _build_chat(self, record: SFTRecord) -> Optional[TrainingSequence]:
        messages = [
            {"role": "user", "content": record.instruction},
        ]
        if record.input:
            messages.append({"role": "user", "content": record.input})
        messages.append({"role": "assistant", "content": record.output})

        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages[:-1], add_generation_prompt=True
            )
            full_text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=False)

            prompt_ids = self.tokenizer.encode(prompt_text)
            full_ids = self.tokenizer.encode(full_text)

            if len(full_ids) > self.max_length:
                full_ids = full_ids[:self.max_length]
                prompt_ids = prompt_ids[:self.max_length]

            input_ids = full_ids
            attention_mask = [1] * len(input_ids)
            labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]

            if len(input_ids) == 0:
                return None

            return TrainingSequence(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                record_id=record.id,
                domain=record.domain,
                difficulty=record.difficulty,
                task_family=record.metadata.task_family,
                backend=record.metadata.backend,
                length=len(input_ids),
            )
        except Exception:
            return None

    def _build_instruction(self, record: SFTRecord) -> Optional[TrainingSequence]:
        sep = "\n\n"
        input_text = record.input or ""
        if input_text:
            prompt = f"Instruction:\n{record.instruction}{sep}Input:\n{input_text}{sep}Response:\n"
        else:
            prompt = f"Instruction:\n{record.instruction}{sep}Response:\n"
        full = prompt + record.output

        try:
            prompt_ids = self.tokenizer.encode(prompt)
            full_ids = self.tokenizer.encode(full)

            if len(full_ids) > self.max_length:
                full_ids = full_ids[:self.max_length]
                prompt_ids = prompt_ids[:self.max_length]

            input_ids = full_ids
            attention_mask = [1] * len(input_ids)
            labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]

            if len(input_ids) == 0:
                return None

            return TrainingSequence(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                record_id=record.id,
                domain=record.domain,
                difficulty=record.difficulty,
                task_family=record.metadata.task_family,
                backend=record.metadata.backend,
                length=len(input_ids),
            )
        except Exception:
            return None

    def _build_text(self, record: SFTRecord) -> Optional[TrainingSequence]:
        text = f"{record.instruction}\n{record.input}\n{record.output}" if record.input else f"{record.instruction}\n{record.output}"
        try:
            ids = self.tokenizer.encode(text)
            if len(ids) > self.max_length:
                ids = ids[:self.max_length]
            if len(ids) == 0:
                return None
            return TrainingSequence(
                input_ids=ids,
                attention_mask=[1] * len(ids),
                labels=ids.copy(),
                record_id=record.id,
                domain=record.domain,
                difficulty=record.difficulty,
                task_family=record.metadata.task_family,
                backend=record.metadata.backend,
                length=len(ids),
            )
        except Exception:
            return None
