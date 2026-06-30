# Parsers / Backends

Backend-specific parser and validator implementations. Each subdirectory contains a parser (backend.py) and validator (validator.py) for a specific RPA or automation technology.

## Supported Backends

- **camunda/**: Camunda BPMN workflow parser and validator
- **cloudslang/**: CloudSlang cloud orchestration parser and validator
- **crewai/**: CrewAI multi-agent workflow parser and validator
- **langgraph/**: LangGraph graph-based agent parser and validator
- **openai_agents/**: OpenAI Agents SDK parser and validator
- **robocorp/**: Robocorp RPA framework parser and validator
- **stackstorm/**: StackStorm event-driven automation parser and validator
- **temporal/**: Temporal workflow engine parser and validator
- **uipath/**: UiPath RPA workflow parser and validator

## Design Notes

- Each backend subdirectory follows the same convention: backend.py (parser) + validator.py
- All parsers extend BaseParser and implement parse (native→IR) and unparse (IR→native)
- All validators extend the validators/base.py validator chain
- Backend-specific validation includes syntax, schema, naming conventions, and best practices
