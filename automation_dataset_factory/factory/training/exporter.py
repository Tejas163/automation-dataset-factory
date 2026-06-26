import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..ir.models import SFTRecord
from .tokenizer import TrainingTokenizer
from .sequence_builder import TrainingSequence, SequenceBuilder
from .packing import SequencePacker, FixedLengthPacker, PackedSequence


@dataclass
class SplitInfo:
    name: str = ""
    num_shards: int = 0
    num_records: int = 0
    num_sequences: int = 0
    total_tokens: int = 0
    output_paths: List[str] = field(default_factory=list)


@dataclass
class ExportResult:
    output_dir: str = ""
    formats: List[str] = field(default_factory=list)
    splits: Dict[str, SplitInfo] = field(default_factory=dict)
    total_records: int = 0
    total_sequences: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "formats": self.formats,
            "splits": {k: v.__dict__ for k, v in self.splits.items()},
            "total_records": self.total_records,
            "total_sequences": self.total_sequences,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


class TrainingExporter:
    def __init__(self, output_dir: str = "training_data"):
        self.output_dir = output_dir
        self._split_info: Dict[str, SplitInfo] = {}

    def export_to_huggingface(
        self,
        train: Iterator[TrainingSequence],
        validation: Optional[Iterator[TrainingSequence]] = None,
        test: Optional[Iterator[TrainingSequence]] = None,
    ) -> ExportResult:
        try:
            from datasets import Dataset, DatasetDict, Features, Value, Sequence as HFSquence
        except ImportError:
            raise ImportError("datasets library required. Install with: pip install datasets")

        os.makedirs(self.output_dir, exist_ok=True)
        result = ExportResult(output_dir=self.output_dir, formats=["huggingface"])
        dataset_dict = {}

        splits_to_process = [("train", train)]
        if validation is not None:
            splits_to_process.append(("validation", validation))
        if test is not None:
            splits_to_process.append(("test", test))

        for split_name, split_iter in splits_to_process:
            sequences = list(split_iter)
            if not sequences:
                continue

            data = {
                "input_ids": [s.input_ids for s in sequences],
                "attention_mask": [s.attention_mask for s in sequences],
                "labels": [s.labels for s in sequences],
            }

            hf_dataset = Dataset.from_dict(data)
            split_path = os.path.join(self.output_dir, split_name)
            hf_dataset.save_to_disk(split_path)

            seq_count = len(sequences)
            tok_count = sum(s.length for s in sequences)
            info = SplitInfo(
                name=split_name,
                num_records=seq_count,
                num_sequences=seq_count,
                total_tokens=tok_count,
                output_paths=[split_path],
            )
            self._split_info[split_name] = info
            dataset_dict[split_name] = hf_dataset

            result.total_records += seq_count
            result.total_sequences += seq_count
            result.total_tokens += tok_count

        if len(dataset_dict) > 1:
            dd = DatasetDict(dataset_dict)
            dd.save_to_disk(os.path.join(self.output_dir, "dataset_dict"))
            result.splits = self._split_info

        return result

    def export_to_arrow(
        self,
        train: Iterator[TrainingSequence],
        validation: Optional[Iterator[TrainingSequence]] = None,
        test: Optional[Iterator[TrainingSequence]] = None,
    ) -> ExportResult:
        try:
            import pyarrow as pa
            import pyarrow.feather as feather
        except ImportError:
            raise ImportError("pyarrow required. Install with: pip install pyarrow")

        os.makedirs(self.output_dir, exist_ok=True)
        result = ExportResult(output_dir=self.output_dir, formats=["arrow"])

        splits_to_process = [("train", train)]
        if validation is not None:
            splits_to_process.append(("validation", validation))
        if test is not None:
            splits_to_process.append(("test", test))

        for split_name, split_iter in splits_to_process:
            sequences = list(split_iter)
            if not sequences:
                continue

            batch_size = 10000
            split_dir = os.path.join(self.output_dir, split_name)
            os.makedirs(split_dir, exist_ok=True)

            shard_paths = []
            total_seq = 0
            total_tok = 0

            for batch_idx in range(0, len(sequences), batch_size):
                batch = sequences[batch_idx:batch_idx + batch_size]
                rows = [s.to_dict() for s in batch]
                table = pa.Table.from_pylist(rows)
                shard_path = os.path.join(split_dir, f"data-{batch_idx:05d}.arrow")
                with pa.ipc.new_file(pa.OSFile(shard_path, "wb"), table.schema) as writer:
                    writer.write_table(table)
                shard_paths.append(shard_path)
                total_seq += len(batch)
                total_tok += sum(s.length for s in batch)

            info = SplitInfo(
                name=split_name,
                num_records=total_seq,
                num_shards=len(shard_paths),
                num_sequences=total_seq,
                total_tokens=total_tok,
                output_paths=shard_paths,
            )
            self._split_info[split_name] = info
            result.total_records += total_seq
            result.total_sequences += total_seq
            result.total_tokens += total_tok

            self._write_split_index(split_name, shard_paths, total_seq, total_tok)

        result.splits = self._split_info
        return result

    def export_pretokenized(
        self,
        sequences: Iterator[TrainingSequence],
        output_path: str,
        format: str = "jsonl",
    ) -> str:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if format == "jsonl":
            with open(output_path, "w", encoding="utf-8") as f:
                for seq in sequences:
                    f.write(json.dumps(seq.to_dict()) + "\n")
        elif format == "json":
            all_seqs = list(sequences)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump([s.to_dict() for s in all_seqs], f)
        return output_path

    def _write_split_index(self, split: str, paths: List[str], records: int, tokens: int):
        index_path = os.path.join(self.output_dir, f"{split}_index.json")
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump({
                "split": split,
                "num_shards": len(paths),
                "num_records": records,
                "total_tokens": tokens,
                "shards": [os.path.relpath(p, self.output_dir) for p in paths],
            }, f, indent=2)
