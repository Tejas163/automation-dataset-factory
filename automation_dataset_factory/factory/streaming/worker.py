import os
import time
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional


@dataclass
class WorkerResult:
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
        self.num_workers = max(1, min(num_workers, 8))
        self.process_fn = process_fn
        self._input_queue: queue.Queue = queue.Queue()
        self._output_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []

    def start(self):
        self._stop_event.clear()
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker_loop, args=(i,), daemon=True)
            t.start()
            self._workers.append(t)

    def stop(self):
        self._stop_event.set()
        for _ in self._workers:
            self._input_queue.put(None)
        for t in self._workers:
            t.join(timeout=5)
        self._workers.clear()

    def submit(self, item: Any):
        self._input_queue.put(item)

    def submit_batch(self, items: list):
        for item in items:
            self.submit(item)

    def results(self, timeout: Optional[float] = None) -> Iterator[WorkerResult]:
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
