# Visualization

Workflow visualization module for rendering workflow graphs as diagrams. Supports multiple output formats for documentation, debugging, and presentation purposes.

## Major Classes

- **WorkflowRenderer**: Main class that converts workflow IR to visual diagram representations
- **MermaidRenderer**: Renders workflows as Mermaid.js flowcharts for Markdown documentation
- **GraphVizRenderer**: Renders workflows as GraphViz DOT format diagrams for high-quality output
- **VisualizationConfig**: Configuration for layout direction, colors, node styling, and output format

## Extension Points

- New rendering backends can be added by extending WorkflowRenderer
- Custom styling and layout algorithms can be implemented via VisualizationConfig

## Design Notes

- MermaidRenderer produces Mermaid flowchart syntax compatible with GitHub Flavored Markdown
- GraphVizRenderer supports all GraphViz layout engines (dot, neato, twopi, circo)
- Node types are color-coded by category (triggers, actions, conditions, etc.) for readability
- Output can be embedded in reports, documentation, or saved as standalone files
