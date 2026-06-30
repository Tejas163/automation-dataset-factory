# Parsers

Backend-specific workflow parser framework for converting between IR and technology-specific workflow representations. Provides a registry-based parser system with base abstractions for IR-to-native and native-to-IR translation.

## Major Classes

- **BaseParser**: Abstract base class for all backend parsers — defines parse (native to IR), unparse (IR to native), and validate interfaces
- **ParserRegistry**: Class-level registry mapping backend names to parser implementations with auto-discovery
- **Backend support**: Camunda, CloudSlang, CrewAI, LangGraph, OpenAI Agents, Robocorp, StackStorm, Temporal, UiPath

## Extension Points

- New backend parsers can be added by extending BaseParser and registering with ParserRegistry
- Backend-specific workflow file formats are supported through subclass specialization

## Design Notes

- Parsers are the boundary between IR and technology-specific representations
- ParserRegistry supports auto-discovery of installed parsers
- Each backend implementation lives in its own subdirectory under parsers/backends/
- Validation is delegated to the backend-specific validator in each subdirectory
