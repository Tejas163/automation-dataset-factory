# V15 Knowledge Extraction Pipeline

Six parallel extraction paths process repository content into structured SFT records.

```mermaid
flowchart TD
    subgraph Input["Repository Input"]
        Repo[Repository<br/>files + workflows]
        AllFiles[scan_result.all_files]
        Techs[Technologies dict]
        WfList[Parsed Workflows]
    end

    subgraph Extractors["Extraction Paths (parallel)"]
        direction TB
        API[APIExtractor<br/>HTTP APIs, SDK calls,<br/>cloud service calls]
        Pattern[PatternExtractor<br/>code patterns, idioms,<br/>structure templates]
        Error[ErrorExtractor<br/>error handling,<br/>exception patterns]
        Config[ConfigExtractor<br/>config files, env vars,<br/>parameter schemas]
        Doc[KnowledgeDocExtractor<br/>documentation pairs,<br/>code comments]
        Exmp[ExamplesExtractor<br/>usage examples,<br/>sample code]
    end

    subgraph Support["Supporting Modules"]
        OB[OntologyBuilder<br/>domain concept extraction]
        EL[EntityLinker<br/>cross-reference linking]
        RE[ReasoningEngine<br/>multi-step reasoning]
    end

    subgraph Processing["SFT Record Generation"]
        direction TB
        Gen["SFT record generation<br/>(instruction + output pairs)"]
        Stream["Streaming output<br/>KnowledgeExtractionResult"]
    end

    subgraph Output["Output"]
        KJsonl["knowledge_sft.jsonl"]
    end

    Input --> API
    Input --> Pattern
    Input --> Error
    Input --> Config
    Input --> Doc
    Input --> Exmp

    Support -.-> API
    Support -.-> Pattern
    Support -.-> Error
    Support -.-> Config

    API --> Gen
    Pattern --> Gen
    Error --> Gen
    Config --> Gen
    Doc --> Gen
    Exmp --> Gen

    Gen --> Stream
    Stream --> KJsonl
```
