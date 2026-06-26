import importlib
import os
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Type
from ..ir.models import Workflow
from ..validators.base import ValidationResult


class BackendPlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def generate(self, workflow: Workflow) -> str:
        ...

    @abstractmethod
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        ...

    def templates_dir(self) -> Optional[str]:
        return None

    def ontology_path(self) -> Optional[str]:
        return None


@dataclass
class PluginRegistry:
    backends: Dict[str, BackendPlugin] = field(default_factory=dict)

    def register(self, plugin: BackendPlugin):
        self.backends[plugin.name] = plugin

    def get(self, name: str) -> Optional[BackendPlugin]:
        return self.backends.get(name)

    def list(self) -> List[str]:
        return list(self.backends.keys())

    def unload(self, name: str):
        self.backends.pop(name, None)


class PluginManager:
    def __init__(self):
        self.registry = PluginRegistry()

    def load_plugin(self, plugin: BackendPlugin):
        self.registry.register(plugin)

    def load_backend(self, name: str) -> Optional[BackendPlugin]:
        try:
            module = importlib.import_module(f"..plugins.backends.{name}.backend", __package__)
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, type) and issubclass(attr, BackendPlugin) and attr is not BackendPlugin:
                    instance = attr()
                    self.registry.register(instance)
                    return instance
        except (ImportError, AttributeError) as e:
            return None

    def load_all_backends(self):
        backend_dir = os.path.join(os.path.dirname(__file__), "backends")
        if os.path.isdir(backend_dir):
            for name in os.listdir(backend_dir):
                if os.path.isdir(os.path.join(backend_dir, name)) and not name.startswith('__'):
                    self.load_backend(name)

    def get_backend(self, name: str) -> Optional[BackendPlugin]:
        return self.registry.get(name)

    def list_backends(self) -> List[str]:
        return self.registry.list()

    def generate(self, backend: str, workflow: Workflow) -> str:
        plugin = self.registry.get(backend)
        if not plugin:
            raise ValueError(f"Unknown backend: {backend}. Available: {self.list_backends()}")
        return plugin.generate(workflow)

    def validate(self, backend: str, workflow: Workflow) -> List[ValidationResult]:
        plugin = self.registry.get(backend)
        if not plugin:
            raise ValueError(f"Unknown backend: {backend}")
        return plugin.validate(workflow)

    def export_templates(self, backend: str, path: str):
        plugin = self.registry.get(backend)
        if not plugin:
            raise ValueError(f"Unknown backend: {backend}")
        td = plugin.templates_dir()
        if td and os.path.isdir(td):
            import shutil
            shutil.copytree(td, path, dirs_exist_ok=True)
