# Streaming

Parallel streaming and buffering utilities for memory-efficient pipeline execution. Enables workflows to flow through pipeline stages in parallel without loading the entire dataset into memory.

## Major Classes

- **StreamBuffer**: Bounded buffer for producer-consumer streaming between pipeline stages with backpressure
- **StreamWriter**: Async writer that buffers records and writes them in configurable-size batches
- **ParallelWorker**: Thread pool-based parallel worker for executing pipeline stages concurrently across multiple workers
- **StreamConfig**: Configuration for buffer size, batch size, number of workers, and timeout

## Extension Points

- Custom stream processors can be added by implementing the processing function interface
- Alternative parallel execution backends (e.g., multiprocessing, distributed) can be integrated

## Design Notes

- StreamBuffer implements bounded blocking for automatic backpressure between stages
- ParallelWorker uses ThreadPoolExecutor for I/O-bound parallel processing
- StreamWriter supports configurable batch sizes for efficient disk I/O
- All streaming components are thread-safe for concurrent pipeline execution
