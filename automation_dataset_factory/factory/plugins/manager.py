import importlib
import os
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Type
from ..ir.models import Workflow
from ..validators.base import ValidationResult


class BackendPlugin(ABC):
    """Abstract base class for backend plugins that generate and validate workflow code."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the unique name identifier for this backend plugin."""

    @abstractmethod
    def generate(self, workflow: Workflow) -> str:
        """Generates backend-specific code from the given workflow model."""

    @abstractmethod
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against backend-specific rules and constraints."""

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the templates directory, if one exists."""
        return None

    def ontology_path(self) -> Optional[str]:
        """Returns the path to the ontology file, if one exists."""
        return None


@dataclass
class PluginRegistry:
    """Registry that maps backend plugin names to their plugin instances."""

    backends: Dict[str, BackendPlugin] = field(default_factory=dict)

    def register(self, plugin: BackendPlugin):
        """Registers a backend plugin under its name."""

    def get(self, name: str) -> Optional[BackendPlugin]:
        """Retrieves a backend plugin by name, or None if not found."""

    def list(self) -> List[str]:
        """Returns a list of all registered backend plugin names."""

    def unload(self, name: str):
        """Removes a backend plugin from the registry by name."""


class PluginManager:
    """Manages loading, registration, and code generation for backend plugins."""

    def __init__(self):
        """Initializes the PluginManager with an empty PluginRegistry."""

    def load_plugin(self, plugin: BackendPlugin):
        """Registers a single backend plugin instance directly."""

    def load_backend(self, name: str) -> Optional[BackendPlugin]:
        """Dynamically imports and registers a backend plugin by name."""

    def load_all_backends(self):
        """Discovers and loads all available backend plugins from the backends directory."""

    def get_backend(self, name: str) -> Optional[BackendPlugin]:
        """Retrieves a registered backend plugin by name."""

    def list_backends(self) -> List[str]:
        """Returns a list of all registered backend names."""

    def generate(self, backend: str, workflow: Workflow) -> str:
        """Generates backend-specific code for the given workflow."""

    def validate(self, backend: str, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against the given backend's rules."""

    def export_templates(self, backend: str, path: str):
        """Copies a backend's template directory to the specified path."""
