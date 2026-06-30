# Complete Dataset Lifecycle

End-to-end flow from raw data sources through V12/V13/V14/V16/V21 pipeline phases to training, evaluation, and deployment.

```mermaid
flowchart TD
    subgraph Raw["Raw Data Sources"]
        SWG[Synthetic Workflows<br/>V12 generation]
        Git[Git Repositories<br/>V14 corpus]
        KD[Knowledge Docs<br/>V15 extraction]
        OY[Ontology / YAML<br/>V12 ontology]
    end

    subgraph V12["V12: Synthetic Generation"]
        Synth["SynthesisEngine<br/>template / mutation / planning"]
        WIR["Workflow IR<br/>(Intermediate Representation)"]
        Val["Validation + Repair<br/>schema / graph / IR / backend"]
    end

    subgraph V13["V13: Production Pipeline"]
        QS13[Quality Scoring]
        CURR[Curriculum Assignment]
        BAL13[Domain / Difficulty Balancing]
        BMK[Benchmark Split]
    end

    subgraph V14_V16["V14 / V16: Corpus & Knowledge"]
        ING[Corpus Ingestion<br/>repos / ZIP / list files]
        KX[Knowledge Extraction<br/>API / Pattern / Error / Config]
        SHARD[Sharding<br/>size-based partitioning]
        SPLIT[Train / Eval / Test Splits]
    end

    subgraph V21["V21: Builder Pipeline (8 record types)"]
        SFT[SFT Records<br/>supervised fine-tuning]
        DPO[DPO Records<br/>direct preference optimization]
        ORPO[ORPO Records<br/>odds ratio preference]
        KTO[KTO Records<br/>Kahneman-Tversky]
        GRPO[GRPO Records<br/>group relative policy]
        RLVR[RLVR Records<br/>reinforcement learning]
        EVAL[Evaluation Records<br/>benchmark samples]
    end

    subgraph TrainingPhase["Training Phase"]
        TRAIN[Training<br/>UnslothTrainer]
        EV[Evaluation<br/>Multi-backend eval]
        BENCH[Benchmarking<br/>BenchmarkSuite]
    end

    subgraph Flywheel["Flywheel"]
        EA[Error Analysis<br/>ErrorAnalysisEngine]
        HM[Hard Example Mining<br/>HardExampleMiner]
        RE[Regeneration<br/>RegenerationEngine]
        IMP[Improved Dataset]
    end

    subgraph Export["Export & Deploy"]
        MERGE[LoRA Merger]
        QUANT[Quantization<br/>GGUF]
        DEPLOY[Deployment<br/>HuggingFace Hub]
    end

    Raw --> V12
    OY --> V12
    Synth --> WIR
    WIR --> Val
    Val --> V13

    Git --> V14_V16
    KD --> V14_V16
    V12 --> V14_V16
    V13 -.-> V14_V16

    V14_V16 --> ING
    V14_V16 --> KX
    ING --> SHARD
    KX --> SHARD
    SHARD --> SPLIT

    SPLIT --> V21
    V21 --> SFT
    V21 --> DPO
    V21 --> ORPO
    V21 --> KTO
    V21 --> GRPO
    V21 --> RLVR
    V21 --> EVAL

    SFT --> TRAIN
    DPO --> TRAIN
    ORPO --> TRAIN
    KTO --> TRAIN
    GRPO --> TRAIN
    RLVR --> TRAIN
    EVAL --> EV

    TRAIN --> EV
    EV --> BENCH
    BENCH --> Flywheel

    Flywheel --> EA
    Flywheel --> HM
    EA --> RE
    HM --> RE
    RE --> IMP
    IMP -.-> V21

    BENCH --> MERGE
    MERGE --> QUANT
    QUANT --> DEPLOY
```
