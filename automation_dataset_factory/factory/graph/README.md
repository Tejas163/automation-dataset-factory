# Graph

Workflow graph builder that constructs directed graph representations from IR model data. Provides graph construction, manipulation, and analysis utilities used by validators, planners, and the visualization module.

## Major Classes

- **GraphBuilder**: Core class that converts a list of IR Node and Edge objects into a NetworkX DiGraph with node/edge attributes and validates graph properties
- **GraphAnalyzer**: Provides graph analysis utilities including cycle detection, connectivity analysis, topological sort, subgraph extraction, and longest path computation

## Extension Points

- Custom graph analysis algorithms can be added to GraphAnalyzer
- GraphBuilder can be extended to support additional IR model versions

## Design Notes

- Uses NetworkX DiGraph as the underlying graph representation
- Node attributes from IR models are preserved as NetworkX node attributes
- Supports cycle detection (validation), connectivity analysis (structure), and topological sorting (execution order)
