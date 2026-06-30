# Plugins

Backend plugin system for extensible technology-specific code generation and support. Enables the core pipeline to remain backend-agnostic while supporting technology-specific workflow generation, validation, and export.

## Major Classes

- **PluginManager**: Main class for loading, registering, and dispatching to backend plugins with caching and lazy loading
- **BackendPlugin**: Abstract base class defining the plugin interface (name, supported_backends, generate, validate, export)
- **PluginRegistry**: Module-level registry mapping backend names to plugin classes
- **PluginConfig**: Configuration for enabled backends, plugin paths, and plugin options
- **PluginError**: Exception for plugin loading, registration, and execution errors

## Extension Points

- New backends can be added by implementing BackendPlugin and registering via PluginRegistry.register()
- External plugins can be loaded from custom paths via PluginConfig.plugin_paths
- BackendPlugin provides hooks for custom generate, validate, and export logic

## Design Notes

- Plugins are lazy-loaded and cached for performance
- PluginManager queries plugins by capabilities (generate, validate, export) for flexible dispatch
- Each plugin declares its supported backends, enabling multi-backend plugins
- Plugin system mirrors the parsers/backends/ directory structure with additional code generation capability
