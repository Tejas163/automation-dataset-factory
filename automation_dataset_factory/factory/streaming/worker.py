import os
import time
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional


@dataclass
class WorkerResult:
    """Result produced by a parallel worker after processing an item.

    Attributes:
        repo_url: URL or identifier of the processed item.
        success: Whether processing succeeded.
        records_generated: Number of records produced.
        workflows_found: Number of workflows discovered.
        error: Error message if processing failed.
        elapsed_seconds: Time spent processing.
        metadata: Additional worker-specific metadata.
    """
    repo_url: str
    success: bool
    records_generated: int = 0
    workflows_found: int = 0
    error: str = ""
    elapsed_seconds: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ParallelWorker:
    def __init__(self, num_workers: int = 4,
                 process_fn: Optional[Callable] = None):
        """Initialize the parallel worker pool.

        Args:
            num_workers: Number of worker threads (1-8).
            process_fn: Optional callable to process each submitted item.
        """
        self.num_workers = max(1, min(num_workers, 8))
        self.process_fn = process_fn
        self._input_queue: queue.Queue = queue.Queue()
        self._output_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []

    def start(self):
        """Start the worker threads.
        """
        self._stop_event.clear()
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, args=(i,), daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self):
        """Stop all worker threads and wait for them to finish.
        """
        self._stop_event.set()
        for _ in self._workers:
            self._input_queue.put(None)
        for t in self._workers:
            t.join(timeout=5)
        self._workers.clear()

    def submit(self, item: Any):
        """Submit a single item to the worker queue.

        Args:
            item: The item to be processed by a worker.
        """
        self._input_queue.put(item)

    def submit_batch(self, items: list):
        """Submit multiple items to the worker queue.

        Args:
            items: List of items to be processed.
        """
        for item in items:
            self.submit(item)

    def results(self, timeout: Optional[float] = None) -> Iterator[WorkerResult]:
        """Iterate over worker results as they become available.

        Args:
            timeout: Optional maximum time in seconds to wait for results.

        Yields:
            WorkerResult instances from completed work items.
        """
        deadline = time.time() + timeout if timeout else None
        active = len(self._workers)
        while active > 0:
            try:
                remaining = max(0.1, deadline - time.time()) if deadline else 0.1
                result = self._output_queue.get(timeout=min(remaining, 1.0))
                if result is None:
                    active -= 1
                else:
                    yield result
            except queue.Empty:
                if deadline and time.time() >= deadline:
                    break
                if self._input_queue.empty() and all(not t.is_alive() for t in self._workers):
                    break

    def _worker_loop(self, worker_id: int):
        while not self._stop_event.is_set():
            try:
                item = self._input_queue.get(timeout=1.0)
                if item is None:
                    self._output_queue.put(None)
                    return
            except queue.Empty:
                continue

            try:
                if self.process_fn:
                    result = self.process_fn(item)
                    if result is not None:
                        self._output_queue.put(result)
                else:
                    self._output_queue.put(WorkerResult(
                        repo_url=str(item), success=True
                    ))
            except Exception as e:
                self._output_queue.put(WorkerResult(
                    repo_url=str(item), success=False, error=str(e)
                ))
