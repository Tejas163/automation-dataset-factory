# Ontology

Domain ontology loading and management for workflow planning. Provides structured knowledge representation of domain concepts, task types, action types, entity types, and relationships used by the WorkflowPlanner to generate domain-appropriate workflows.

## Major Classes

- **OntologyLoader**: Loads YAML-based ontology files from the ontology directory, validates schema, and provides query methods for domains, tasks, actions, entities, and relationships
- **DomainOntology**: Dataclass representing a domain with its tasks, actions, entities, relationships, and metadata
- **OntologyQuery**: Query builder for finding tasks by domain, actions by task type, and entities by relationship
- **OntologyError**: Exception for ontology loading and validation failures

## Extension Points

- New domains can be added by creating YAML ontology files following the schema
- OntologyQuery can be extended with custom query patterns

## Design Notes

- Ontology data drives the WorkflowPlanner's domain-aware strategy selection
- YAML format enables non-developer contribution of domain knowledge
- Schema validation catches ontology errors at load time rather than at plan time
- Supports cross-domain relationships for multi-domain workflow generation
