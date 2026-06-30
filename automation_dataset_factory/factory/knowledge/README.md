# Knowledge

Knowledge extraction engine that analyzes workflow repositories to extract structured domain knowledge. Produces enriched metadata including domain classifications, technology usage patterns, common workflow patterns, and API/documentation references.

## Major Classes

- **KnowledgeExtractionEngine**: Main orchestrator that configures and runs 8 specialized extractors on repository content and collects extracted knowledge
- **KnowledgeGraph**: Graph database of extracted entities and relationships
- **KnowledgeConfig**: Configuration for extractor selection, extraction depth, and output storage
- **Extractor types**: DomainExtractor (domain classification), TechnologyExtractor (tech stack detection), PatternExtractor (common workflow patterns), APIExtractor (API usage), DocumentationExtractor (inline docs), MetadataExtractor (repo metadata), DependencyExtractor (package dependencies), WorkflowTypeExtractor (workflow type classification)

## Extension Points

- New extractor types can be added by implementing the extractor interface and registering in KnowledgeExtractionEngine
- Each extractor can be independently configured or disabled

## Design Notes

- Extractors run in sequence with shared state for cross-referencing
- Domain knowledge is used downstream for curriculum assignment and quality scoring
- Technology usage patterns inform ontology-based planning and template selection
- Output is stored in a searchable KnowledgeGraph compatible with the semantic module
