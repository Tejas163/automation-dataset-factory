# V14 Corpus Ingestion Pipeline

Multi-source repository ingestion with technology detection, workflow/doc extraction, instruction generation, and deduplicated streaming output.

```mermaid
flowchart TD
    subgraph Sources["Data Sources"]
        direction TB
        Git[Git Repositories]
        Local[Local Paths]
        ZIP[ZIP Files]
        List[List Files<br/>(URL list)]
    end

    subgraph Pipeline["Ingestion Pipeline"]
        direction TB
        RF[RepositoryFetcher<br/>clone / fetch / sparse checkout]
        RS[RepositoryScanner<br/>file scan / toy detection]
        TD[TechnologyDetector<br/>language / framework detection]
        WE[WorkflowExtractor<br/>parse workflows from source]
        DE[DocExtractor<br/>docstring / comment pairs]
    end

    subgraph Knowledge["Knowledge Extraction"]
        direction TB
        API[APIExtractor]
        PE[PatternExtractor]
        EE[ErrorExtractor]
        KE[KnowledgeExtractionEngine<br/>extract_all()]
    end

    subgraph Processing["Processing Pipeline"]
        direction TB
        IE[InstructionEngine<br/>SFT task template generation]
        QS[QualityScorer<br/>score + threshold filter]
        CA[CurriculumAssigner<br/>difficulty level assignment]
        DEDUP[Deduplicator<br/>content signature dedup]
        BAL[Balancer<br/>domain / difficulty balancing]
    end

    subgraph Output["Output Layer"]
        direction TB
        SW[StreamWriter<br/>batch write]
        JSONL[JSONL]
        Parquet[Parquet]
        SQLite[SQLite]
    end

    subgraph Management["Management"]
        direction LR
        DM[DiskMonitor<br/>free space / pause threshold]
        RC[RepositoryCleanup<br/>cleanup on exit]
        CM[CheckpointManager<br/>resume / failure recovery]
    end

    subgraph Parallel["Parallelism"]
        PW[ParallelWorker pool]
    end

    Sources --> RF
    RF --> RS
    RS --> TD
    TD --> WE
    TD --> DE
    WE --> IE
    DE --> IE
    WE --> KE
    DE --> KE
    TD --> KE
    KE --> IE
    IE --> QS
    QS --> CA
    CA --> DEDUP
    DEDUP --> BAL
    BAL --> SW
    SW --> JSONL
    SW --> Parquet
    SW --> SQLite

    DM -.-> RF
    RC -.-> RF
    CM -.-> RF
    PW -.-> WE
    PW -.-> IE

    Management -.-> Pipeline
```
