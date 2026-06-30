"""Plugin management module for backend plugins.

Provides the abstract base class for backend plugins, a registry for
managing them, and the plugin manager that handles dynamic loading,
code generation, and validation across supported backends.
"""

from .manager import PluginManager, BackendPlugin, PluginRegistry
