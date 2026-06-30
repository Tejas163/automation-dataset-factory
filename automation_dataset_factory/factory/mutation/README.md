# Mutation

Workflow mutation engine that applies controlled transformations to generate diverse workflow variants. Essential for data augmentation, rejection sampling in DPO datasets, and hard example generation.

## Major Classes

- **MutationEngine**: Main class that configures and applies 10 mutation types to workflows with configurable mutation rate and type selection
- **MutationConfig**: Configuration for mutation_rate (0.0-1.0), enabled types list, and type weights
- **MutationResult**: Dataclass holding mutated workflow, applied mutations list, and change statistics
- **MutationType**: Enum defining 10 mutation operations (ADD_NODE, REMOVE_NODE, REPLACE_NODE, REORDER_NODES, ADD_EDGE, REMOVE_EDGE, REWIRE_EDGE, MODIFY_PROPERTY, SWAP_BACKEND, CHANGE_DIFFICULTY)
- **WorkflowMutator**: Core mutation logic that applies individual mutation operations to workflow IR

## Extension Points

- New mutation types can be added by extending MutationType and implementing the operation in WorkflowMutator
- Custom mutation strategies can be composed by configuring type weights

## Design Notes

- Mutations maintain workflow validity — all modified workflows pass basic structural validation
- Per-type mutation weights enable fine-grained control over mutation distribution
- Each mutation is recorded in MutationResult for reproducibility and transformation tracking
- Can be chained to produce workflows with multiple mutations from different categories
