import json
import os
import threading
from dataclasses import dataclass
from typing import Optional

from ..ir.models import SFTRecord
from ..exporters.base import get_sft_exporter


@dataclass
class StreamStats:
    records_written: int = 0
    bytes_written: int = 0
    current_file: str = ""


class StreamWriter:
    def __init__(self, output_path: str, fmt: str = "jsonl",
                 batch_size: int = 100, max_file_size_mb: int = 500):
        self.output_path = os.path.abspath(output_path)
        self.fmt = fmt
        self.batch_size = batch_size
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self._lock = threading.Lock()
        self._stats = StreamStats(current_file=self.output_path)
        self._batch: list = []
        self._file_index = 0
        self._current_size = 0
        os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)

    def write(self, record: SFTRecord) -> bool:
        with self._lock:
            self._batch.append(record)
            if len(self._batch) >= self.batch_size:
                self._flush_batch()
            return True

    def write_batch(self, records: list) -> int:
        count = 0
        for record in records:
            if self.write(record):
                count += 1
        return count

    def flush(self):
        with self._lock:
            self._flush_batch()

    def get_stats(self) -> StreamStats:
        with self._lock:
            return StreamStats(
                records_written=self._stats.records_written,
                bytes_written=self._stats.bytes_written,
                current_file=self._stats.current_file,
            )

    def _flush_batch(self):
        if not self._batch:
            return
        try:
            exporter = get_sft_exporter(self.fmt)
            current_path = self._get_output_path()

            if self.fmt == "jsonl":
                with open(current_path, "a", encoding="utf-8") as f:
                    for rec in self._batch:
                        line = json.dumps(rec.to_dict(), default=str) + "\n"
                        f.write(line)
                        self._stats.bytes_written += len(line.encode("utf-8"))
                        self._stats.records_written += 1
            elif self.fmt == "parquet":
                exporter.export_records_batch(self._batch, current_path)
                self._stats.records_written += len(self._batch)
            elif self.fmt in ("sqlite", "duckdb"):
                exporter.export_records_batch(self._batch, current_path)
                self._stats.records_written += len(self._batch)
            else:
                with open(current_path, "a", encoding="utf-8") as f:
                    for rec in self._batch:
                        f.write(json.dumps(rec.to_dict(), default=str) + "\n")
                        self._stats.records_written += 1

            self._current_size = os.path.getsize(current_path)
            if self._current_size > self.max_file_size_bytes:
                self._file_index += 1

            self._stats.current_file = current_path
        except Exception:
            pass
        self._batch.clear()

    def _get_output_path(self) -> str:
        if self._file_index == 0:
            return self.output_path
        base, ext = os.path.splitext(self.output_path)
        return f"{base}_{self._file_index:04d}{ext}"
