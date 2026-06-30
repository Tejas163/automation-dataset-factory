import json
import os
import threading
from dataclasses import dataclass
from typing import Optional

from ..ir.models import SFTRecord
from ..exporters.base import get_sft_exporter


@dataclass
class StreamStats:
    """Statistics for the stream writer.

    Attributes:
        records_written: Total number of records written.
        bytes_written: Total bytes written to output.
        current_file: Path to the current output file.
    """
    records_written: int = 0
    bytes_written: int = 0
    current_file: str = ""


class StreamWriter:
    def __init__(self, output_path: str, fmt: str = "jsonl",
                 batch_size: int = 100, max_file_size_mb: int = 500):
        """Initialize the stream writer.

        Creates the output directory if it does not exist.

        Args:
            output_path: Path for the output file.
            fmt: Output format (jsonl, parquet, sqlite, duckdb).
            batch_size: Number of records to buffer before writing.
            max_file_size_mb: Maximum file size in MB before rotating.
        """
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
        """Write a single record to the output stream.

        Buffers records and flushes when the batch size is reached.

        Args:
            record: The SFTRecord to write.

        Returns:
            True if the record was accepted.
        """
        with self._lock:
            self._batch.append(record)
            if len(self._batch) >= self.batch_size:
                self._flush_batch()
            return True

    def write_batch(self, records: list) -> int:
        """Write a batch of records to the output stream.

        Args:
            records: List of SFTRecord instances to write.

        Returns:
            Number of records successfully written.
        """
        count = 0
        for record in records:
            if self.write(record):
                count += 1
        return count

    def flush(self):
        """Flush any buffered records to disk immediately.
        """
        with self._lock:
            self._flush_batch()

    def get_stats(self) -> StreamStats:
        """Get current stream writer statistics.

        Returns:
            StreamStats with records written, bytes written, and current file.
        """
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
