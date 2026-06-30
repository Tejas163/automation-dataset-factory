# V19 Evaluation Pipeline

Multi-backend evaluation with error analysis, hard example mining, and targeted data regeneration flywheel.

```mermaid
flowchart TD
    subgraph Inputs["Inputs"]
        Model[Model<br/>(trained)]
        EvalDS[Evaluation Dataset<br/>(SFTRecord samples)]
        EConfig[EvaluationConfig<br/>batch_size / temperature / max_length]
    end

    subgraph Backends["Evaluation Backends (7)"]
        CS[CloudSlang]
        UP[UiPath]
        LG[LangGraph]
        CA[Camunda]
        TE[Temporal]
        CR[CrewAI]
        OA[OpenAI Agents]
    end

    subgraph PerBackend["Per-Backend Pipeline"]
        direction TB
        Gen["Sample Generation<br/>(predict_fn / model.generate)"]
        Exec["Execution<br/>(batch processing)"]
        Score["Scoring<br/>(compute_all_metrics)"]
    end

    subgraph Metrics["Metrics Collected"]
        EM[Exact Match]
        BLEU[BLEU / Edit Distance]
        ROUGE[ROUGE-L]
        AST[AST Similarity]
        GraphSim[Graph Similarity]
        IF[Instruction Following<br/>(structural validity)]
        ExecSuccess[Execution Success]
        PRF1[Precision / Recall / F1]
        PassK[Pass@1 / Pass@5]
    end

    subgraph Analysis["Error Analysis"]
        EA[ErrorAnalysisEngine]
        Categories[categories]
        Severity[severity levels]
        Examples[misclassified examples]
    end

    subgraph HardMining["Hard Example Mining"]
        HM[HardExampleMiner]
        LowConf[low-confidence samples]
        EdgeCases[edge cases]
        FailurePatterns[failure patterns]
    end

    subgraph Regeneration["Regeneration"]
        RE[RegenerationEngine]
        TargetedData[targeted data regeneration]
    end

    subgraph Flywheel["Evaluation Flywheel"]
        direction LR
        FB[Improved Dataset] --> Training[Training Pipeline]
        Training --> Model
    end

    subgraph Results["Results"]
        EResult[EvaluationResult<br/>overall + per-backend metrics]
        Markdown[Markdown Report]
    end

    Inputs --> Backends
    Backends --> PerBackend
    PerBackend --> Metrics

    Metrics --> EResult
    Metrics --> Analysis
    Metrics --> HardMining
    EResult --> Markdown

    Analysis --> Categories
    Analysis --> Severity
    Analysis --> Examples

    HardMining --> LowConf
    HardMining --> EdgeCases
    HardMining --> FailurePatterns

    Examples --> RE
    FailurePatterns --> RE
    LowConf --> RE
    RE --> TargetedData
    TargetedData --> Flywheel
    Flywheel --> Inputs
```
