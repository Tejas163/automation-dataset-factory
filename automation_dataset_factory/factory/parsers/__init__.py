"""Parser registry and technology-specific parsers for automation workflows.

Provides a centralized registry of parsers for various automation technologies
(CI/CD, workflow orchestration, RPA, infrastructure, etc.) and the base
parser class from which all technology parsers derive.
"""

from .base import BaseParser, ParseResult
from .cloudslang import CloudSlangParser
from .github_actions import GitHubActionsParser
from .gitlab_ci import GitLabCIParser
from .azure_devops import AzureDevOpsParser
from .jenkins import JenkinsParser
from .terraform import TerraformParser
from .ansible import AnsibleParser
from .kubernetes import KubernetesParser
from .docker_compose import DockerComposeParser
from .dockerfile import DockerfileParser
from .temporal import TemporalParser
from .langgraph import LangGraphParser
from .crewai import CrewAIParser
from .camunda import CamundaParser
from .airflow import AirflowParser
from .prefect import PrefectParser
from .dagster import DagsterParser
from .uipath import UiPathParser
from .robocorp import RobocorpParser
from .openai_agents import OpenAIAgentsParser
from .stackstorm import StackStormParser


class ParserRegistry:
    """Registry for managing and querying available workflow parsers."""

    _parsers: dict = {}
    _initialized: bool = False

    @classmethod
    def get_all(cls) -> dict:
        """Returns a dictionary of all registered parsers keyed by technology name."""
        cls._ensure_initialized()
        return dict(cls._parsers)

    @classmethod
    def get(cls, technology: str) -> BaseParser:
        """Retrieves a parser for the given technology name."""
        cls._ensure_initialized()
        return cls._parsers.get(technology)

    @classmethod
    def get_parsers_for_file(cls, file_path: str) -> list:
        """Returns a list of parsers that can detect the given file path."""
        cls._ensure_initialized()
        matching = []
        for parser in cls._parsers.values():
            if parser.detect(file_path):
                matching.append(parser)
        return matching

    @classmethod
    def detect_technologies(cls, files: list) -> dict:
        """Detects technologies present in the given list of file paths and returns confidence scores."""
        cls._ensure_initialized()
        if not files:
            return {}
        techs = {}
        for tech, parser in cls._parsers.items():
            count = sum(1 for f in files if parser.detect(f))
            if count > 0:
                techs[tech] = min(1.0, 0.3 + count / max(len(files), 1))
            else:
                for f in files:
                    fname = os.path.basename(f)
                    for pattern in parser.filenames():
                        if fname == pattern or fname.endswith(pattern):
                            techs[tech] = 0.3
                            break
        return techs

    @classmethod
    def _ensure_initialized(cls):
        global os
        if not cls._initialized:
            import os
            parsers = {
                "cloudslang": CloudSlangParser(),
                "github_actions": GitHubActionsParser(),
                "gitlab_ci": GitLabCIParser(),
                "azure_devops": AzureDevOpsParser(),
                "jenkins": JenkinsParser(),
                "terraform": TerraformParser(),
                "ansible": AnsibleParser(),
                "kubernetes": KubernetesParser(),
                "docker_compose": DockerComposeParser(),
                "dockerfile": DockerfileParser(),
                "temporal": TemporalParser(),
                "langgraph": LangGraphParser(),
                "crewai": CrewAIParser(),
                "camunda": CamundaParser(),
                "airflow": AirflowParser(),
                "prefect": PrefectParser(),
                "dagster": DagsterParser(),
                "uipath": UiPathParser(),
                "robocorp": RobocorpParser(),
                "openai_agents": OpenAIAgentsParser(),
                "stackstorm": StackStormParser(),
            }
            cls._parsers = parsers
            cls._initialized = True
