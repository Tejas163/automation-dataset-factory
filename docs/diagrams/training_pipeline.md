# V18 Training Pipeline

Curriculum-based training with Unsloth, evaluation, benchmarking, and model export to GGUF.

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        Dataset[Dataset<br/>(SFT / DPO / GRPO / etc.)]
        Model[Base Model<br/>(HuggingFace)]
        TConfig[Training Config<br/>(configs.py)]
    end

    subgraph Training["Training Pipeline"]
        direction TB
        CR[CurriculumRunner<br/>CurriculumSchedule<br/>stage progression]
        UT[UnslothTrainer<br/>LoRA / QLoRA<br/>4-bit quantization]
        Eval[Evaluator<br/>per-stage eval]
        BM[BenchmarkSuite<br/>Multi-backend benchmarks]
    end

    subgraph Export["Model Export"]
        direction TB
        LM[LoRAMerger<br/>merge adapter weights]
        Q[Quantizer<br/>GGUF quantization]
        GF[GGUFFactory<br/>GGUF format conversion]
        ME[ModelExporter<br/>HuggingFace Hub upload]
    end

    subgraph Artifacts["Artifacts"]
        CKPT[Checkpoints<br/>(training/checkpoints/)]
        ERes[Eval Results<br/>(JSON + Markdown)]
        BRes[Benchmark Results<br/>per-backend scores]
        MC[Model Card<br/>(README.md)]
        GGUFFile[GGUF File<br/>(qwen2.5-coder-1.5b-instruct.Q4_K_M.gguf)]
    end

    subgraph Monitoring["Monitoring"]
        ET[Experiment Tracking V20<br/>(experiments/)]
        CP[Checkpointing<br/>(checkpoints/)]
    end

    Dataset --> CR
    Model --> UT
    TConfig --> CR
    TConfig --> UT
    CR --> UT
    UT --> Eval
    Eval --> BM
    BM --> LM
    LM --> Q
    Q --> GF
    GF --> ME

    UT --> CKPT
    Eval --> ERes
    BM --> BRes
    ME --> MC
    GF --> GGUFFile

    Monitoring -.-> Training
    Monitoring -.-> Export
```
