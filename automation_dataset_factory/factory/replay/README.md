# Replay

Replay engine for replaying and debugging workflow execution traces. Supports step-by-step execution simulation, state tracking, and execution verification for validating generated workflows.

## Major Classes

- **ReplayEngine**: Main class that simulates workflow execution by traversing nodes in topological order and updating a virtual state
- **ReplayConfig**: Configuration for execution mode, state tracking, and breakpoints
- **ReplayResult**: Dataclass holding execution trace, final state, execution path, and any errors encountered
- **ReplayStep**: Dataclass representing a single execution step with node ID, input state, output state, and duration

## Extension Points

- Custom execution handlers for specific node types can be registered in ReplayEngine
- Alternative execution modes (e.g., parallel, async) can be added

## Design Notes

- Execution follows topological order to respect workflow dependencies
- State is a virtual dictionary representing variables and data flow between nodes
- Supports step recording for detailed execution trace and debugging
- Used for workflow validation and execution prediction benchmark generation
