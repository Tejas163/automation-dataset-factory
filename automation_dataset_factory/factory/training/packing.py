from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

from .sequence_builder import TrainingSequence


@dataclass
class PackedSequence:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]
    sequence_length: int
    num_sequences: int
    record_ids: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "sequence_length": self.sequence_length,
            "num_sequences": self.num_sequences,
            "record_ids": self.record_ids,
            "domains": self.domains,
        }


class SequencePacker:
    def __init__(
        self,
        max_length: int = 2048,
        pad_token_id: int = 0,
        eos_token_id: int = 50256,
    ):
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def pack(self, sequences: Iterator[TrainingSequence]) -> Iterator[PackedSequence]:
        buffer: List[TrainingSequence] = []
        current_length = 0

        for seq in sequences:
            seq_len = seq.length + 1
            if current_length + seq_len > self.max_length:
                if buffer:
                    yield self._pack_buffer(buffer)
                buffer = [seq]
                current_length = seq_len
            else:
                buffer.append(seq)
                current_length += seq_len

        if buffer:
            yield self._pack_buffer(buffer)

    def _pack_buffer(self, buffer: List[TrainingSequence]) -> PackedSequence:
        input_ids: List[int] = []
        attention_mask: List[int] = []
        labels: List[int] = []
        record_ids: List[str] = []
        domains: List[str] = []

        for seq in buffer:
            input_ids.extend(seq.input_ids)
            input_ids.append(self.eos_token_id)
            attention_mask.extend(seq.attention_mask)
            attention_mask.append(1)
            labels.extend(seq.labels)
            labels.append(self.eos_token_id)
            record_ids.append(seq.record_id)
            if seq.domain:
                domains.append(seq.domain)

        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            labels = labels[:self.max_length]

        if len(input_ids) < self.max_length:
            pad_len = self.max_length - len(input_ids)
            input_ids.extend([self.pad_token_id] * pad_len)
            attention_mask.extend([0] * pad_len)
            labels.extend([-100] * pad_len)

        return PackedSequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            sequence_length=self.max_length,
            num_sequences=len(buffer),
            record_ids=record_ids,
            domains=domains,
        )


class FixedLengthPacker:
    def __init__(
        self,
        max_length: int = 2048,
        pad_token_id: int = 0,
        eos_token_id: int = 50256,
    ):
        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def pack(self, seq: TrainingSequence) -> PackedSequence:
        input_ids = seq.input_ids + [self.eos_token_id]
        attention_mask = seq.attention_mask + [1]
        labels = seq.labels + [self.eos_token_id]

        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            attention_mask = attention_mask[:self.max_length]
            labels = labels[:self.max_length]

        if len(input_ids) < self.max_length:
            pad_len = self.max_length - len(input_ids)
            input_ids.extend([self.pad_token_id] * pad_len)
            attention_mask.extend([0] * pad_len)
            labels.extend([-100] * pad_len)

        return PackedSequence(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            sequence_length=self.max_length,
            num_sequences=1,
            record_ids=[seq.record_id],
            domains=[seq.domain] if seq.domain else [],
        )
