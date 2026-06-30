import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata, Workflow, Node, NodeType, Edge, EdgeType, Parameter
from ..parsers import ParserRegistry
from .reasoning import ReasoningEngine, apply_reasoning_to_record


@dataclass
class ConfigArtifact:
    """Represents a configuration file artifact extracted from a repository.

    Attributes:
        config_type: Type of configuration (e.g. compose, helm, terraform)
        file_path: Relative path of the configuration file
        raw_content: Raw text content of the file
        parsed_structure: Parsed structural metadata of the configuration
        workflow: Optional workflow derived from the configuration
        technology: Technology label for the configuration
        confidence: Confidence score for the configuration detection
    """
    config_type: str = ""
    file_path: str = ""
    raw_content: str = ""
    parsed_structure: Dict[str, Any] = field(default_factory=dict)
    workflow: Optional[Workflow] = None
    technology: str = ""
    confidence: float = 1.0


CONFIG_BACKENDS = {
    "compose": {"extensions": ["compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml"], "name": "Compose"},
    "helm": {"extensions": ["Chart.yaml", "values.yaml", "templates/*.yaml"], "name": "Helm"},
    "kubernetes": {"extensions": ["*.k8s.yaml", "*.kube.yaml", "deployment.yaml", "service.yaml"], "name": "Kubernetes"},
    "github_actions": {"extensions": [".github/workflows/*.yml", ".github/workflows/*.yaml"], "name": "GitHub Actions"},
    "terraform": {"extensions": [".tf", ".tfvars", ".hcl"], "name": "Terraform"},
    "cloudslang": {"extensions": [".sl", ".yaml"], "name": "CloudSlang"},
    "docker": {"extensions": ["Dockerfile", "Dockerfile.*"], "name": "Docker"},
    "jenkins": {"extensions": ["Jenkinsfile", "Jenkinsfile.*"], "name": "Jenkins"},
    "camunda": {"extensions": [".bpmn", ".bpmn20.xml"], "name": "Camunda"},
    "temporal": {"extensions": [".py"], "name": "Temporal"},
    "langgraph": {"extensions": [".py"], "name": "LangGraph"},
    "uipath": {"extensions": [".xaml"], "name": "UiPath"},
    "yaml": {"extensions": [".yaml", ".yml"], "name": "YAML"},
    "json": {"extensions": [".json"], "name": "JSON"},
}


class ConfigExtractor:
    """Extracts configuration artifacts from repository files.

    Detects various configuration formats including Docker Compose, Helm,
    Kubernetes, GitHub Actions, Terraform, CloudSlang, Docker, Jenkins,
    Camunda, Temporal, LangGraph, and UiPath. Generates SFT records for
    description, planning, IR conversion, translation, repair, optimization,
    and security review tasks.
    """

    def __init__(self):
        """Initialize the config extractor with a reasoning engine."""
        self.reasoning = ReasoningEngine()

    def extract_from_repository(self, files: List[str], repo_path: str) -> Iterator[ConfigArtifact]:
        """Extract configuration artifacts from repository files.

        Detects config types by file name patterns and parses their structure.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository

        Yields:
            ConfigArtifact instances for each detected configuration file
        """
        seen: Set[str] = set()

        for fp in files:
            rel = os.path.relpath(fp, repo_path)
            config_type = self._detect_config_type(fp)
            if not config_type:
                continue

            key = f"{config_type}:{rel}"
            if key in seen:
                continue
            seen.add(key)

            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            if len(content) > 50000:
                content = content[:50000]

            structure = self._parse_structure(content, config_type)

            yield ConfigArtifact(
                config_type=config_type,
                file_path=rel,
                raw_content=content,
                parsed_structure=structure,
                technology=config_type,
            )

    def generate_sft_records(self, configs: List[ConfigArtifact], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from configuration artifacts.

        Produces records for config_nl_description, config_to_planning,
        config_to_ir, config_backend_translation, config_repair,
        config_optimization, and config_security_review tasks.

        Args:
            configs: List of configuration artifacts to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each config and task type
        """
        seen_outs: Set[str] = set()
        for config in configs:
            trace = self.reasoning.generate_config_reasoning(config.config_type, config.parsed_structure)

            yield self._make_record(
                task="config_nl_description",
                instruction=f"Describe the following {config.config_type} configuration in natural language.",
                input_text=config.raw_content[:3000],
                output_text=self._build_nl_description(config),
                technology=config.config_type,
                trace=trace,
                seen=seen_outs,
            )

            yield self._make_record(
                task="config_to_planning",
                instruction=f"Convert the following {config.config_type} configuration into a workflow plan.",
                input_text=config.raw_content[:3000],
                output_text=self._build_plan(config),
                technology=config.config_type,
                trace=trace,
                seen=seen_outs,
            )

            yield self._make_record(
                task="config_to_ir",
                instruction=f"Convert the following {config.config_type} configuration into canonical Workflow IR.",
                input_text=config.raw_content[:3000],
                output_text=self._build_ir(config),
                technology=config.config_type,
                trace=trace,
                seen=seen_outs,
            )

            yield self._make_record(
                task="config_backend_translation",
                instruction=f"Translate this {config.config_type} configuration to an equivalent workflow in another backend.",
                input_text=config.raw_content[:3000],
                output_text=self._build_translation(config),
                technology=config.config_type,
                trace=trace,
                seen=seen_outs,
            )

            if config.parsed_structure:
                yield self._make_record(
                    task="config_repair",
                    instruction=f"The following {config.config_type} configuration has issues. Identify and fix them.",
                    input_text=config.raw_content[:3000],
                    output_text=self._build_repair(config),
                    technology=config.config_type,
                    trace=trace,
                    seen=seen_outs,
                )

                yield self._make_record(
                    task="config_optimization",
                    instruction=f"Optimize the following {config.config_type} configuration for performance and reliability.",
                    input_text=config.raw_content[:3000],
                    output_text=self._build_optimization(config),
                    technology=config.config_type,
                    trace=trace,
                    seen=seen_outs,
                )

                yield self._make_record(
                    task="config_security_review",
                    instruction=f"Perform a security review of this {config.config_type} configuration.",
                    input_text=config.raw_content[:3000],
                    output_text=self._build_security_review(config),
                    technology=config.config_type,
                    trace=trace,
                    seen=seen_outs,
                )

    def _make_record(self, task: str, instruction: str, input_text: str, output_text: str, technology: str, trace, seen: Optional[Set[str]] = None) -> Optional[SFTRecord]:
        output_key = output_text[:100]
        if seen is not None:
            if output_key in seen:
                return None
            seen.add(output_key)

        record = SFTRecord(
            id=str(uuid4()),
            task=task,
            difficulty="INTERMEDIATE",
            domain=technology or "general",
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata=SFTMetadata(
                backend=technology or "config",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_config",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "config")

    def _detect_config_type(self, file_path: str) -> Optional[str]:
        name = os.path.basename(file_path)
        norm_path = file_path.replace("\\", "/")
        for ctype, info in CONFIG_BACKENDS.items():
            for ext in info["extensions"]:
                if "*" in ext:
                    pattern = ext.replace("*", "[^/]*").replace("/", "\\/")
                    if re.search(pattern, norm_path):
                        return ctype
                elif ext.startswith("*."):
                    if name.endswith(ext[1:]):
                        return ctype
                elif ext.startswith(".") and ext not in (".yaml", ".yml", ".json"):
                    if name.endswith(ext):
                        return ctype
                elif name == ext:
                    return ctype
        if name.endswith((".yaml", ".yml")):
            return "yaml"
        if name.endswith(".json"):
            return "json"
        return None

    def _parse_structure(self, content: str, config_type: str) -> Dict[str, Any]:
        structure: Dict[str, Any] = {"keys": 0, "lines": len(content.split("\n")), "size": len(content)}
        if config_type in ("yaml", "helm", "compose", "kubernetes", "github_actions", "cloudslang", "camunda"):
            try:
                import yaml
                parsed = yaml.safe_load(content)
                if isinstance(parsed, dict):
                    structure["keys"] = len(parsed)
                    structure["top_keys"] = list(parsed.keys())[:10]
                    structure["has_nested"] = any(isinstance(v, (dict, list)) for v in parsed.values())
            except Exception:
                pass
        elif config_type == "json":
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    structure["keys"] = len(parsed)
                    structure["top_keys"] = list(parsed.keys())[:10]
            except Exception:
                pass
        elif config_type == "docker":
            structure["instructions"] = [l.strip() for l in content.split("\n") if l.strip().upper().startswith(("FROM", "RUN", "CMD", "ENTRYPOINT", "COPY", "ADD", "ENV", "EXPOSE", "VOLUME", "WORKDIR", "USER", "LABEL", "ARG"))]
        elif config_type == "jenkins":
            structure["stages"] = [l.strip() for l in content.split("\n") if "stage(" in l.lower() or "stage '" in l.lower()]
        elif config_type == "terraform":
            structure["resources"] = re.findall(r'resource\s+"(\w+)"\s+"(\w+)"', content)
            structure["providers"] = re.findall(r'provider\s+"(\w+)"', content)
        elif config_type == "temporal" or config_type == "langgraph":
            structure["class_defs"] = re.findall(r'(?:class|def)\s+(\w+)', content)
            structure["decorators"] = re.findall(r'@\w+(?:\.\w+)*', content)
        return structure

    def _build_nl_description(self, config: ConfigArtifact) -> str:
        lines = [f"# {config.config_type.upper()} Configuration Description"]
        lines.append(f"This is a {config.config_type} configuration file: {config.file_path}")
        struct = config.parsed_structure
        lines.append(f"It contains {struct.get('lines', 'N/A')} lines with {struct.get('keys', 'N/A')} top-level keys.")
        if struct.get("top_keys"):
            lines.append(f"Top-level sections: {', '.join(struct['top_keys'][:5])}")
        if struct.get("resources"):
            lines.append(f"Resources defined: {len(struct['resources'])}")
        if struct.get("instructions"):
            lines.append(f"Docker instructions: {', '.join(struct['instructions'][:5])}")
        if struct.get("stages"):
            lines.append(f"Pipeline stages: {', '.join(struct['stages'][:5])}")
        return "\n".join(lines)

    def _build_plan(self, config: ConfigArtifact) -> str:
        lines = ["Workflow Plan based on configuration:"]
        struct = config.parsed_structure
        if struct.get("top_keys"):
            for i, key in enumerate(struct["top_keys"][:8]):
                lines.append(f"  {i+1}. Configure {key}")
        if struct.get("resources"):
            lines.append(f"  {len(struct['top_keys']) + 1}. Apply resource configurations")
            for rtype, rname in struct["resources"][:5]:
                lines.append(f"     - {rtype}: {rname}")
        if struct.get("instructions"):
            for i, inst in enumerate(struct["instructions"][:8]):
                lines.append(f"  {i+1}. {inst}")
        return "\n".join(lines)

    def _build_ir(self, config: ConfigArtifact) -> str:
        lines = ["# Intermediate Representation"]
        lines.append(f"ConfigType: {config.config_type}")
        lines.append(f"Source: {config.file_path}")
        lines.append(f"Nodes: {config.parsed_structure.get('keys', 0)}")
        lines.append(f"Structure: {json.dumps(config.parsed_structure, indent=2, default=str)[:2000]}")
        return "\n".join(lines)

    def _build_translation(self, config: ConfigArtifact) -> str:
        lines = [f"# Translation from {config.config_type}"]
        targets = list(CONFIG_BACKENDS.keys())
        targets.remove(config.config_type)
        target = targets[len(config.file_path) % len(targets)]
        lines.append(f"Target: {target}")
        lines.append("\nThis configuration can be translated to an equivalent")
        lines.append(f"{target} workflow while preserving all behavior.")
        return "\n".join(lines)

    def _build_repair(self, config: ConfigArtifact) -> str:
        issues = []
        if config.config_type == "docker":
            if config.parsed_structure.get("instructions"):
                lines = config.raw_content.split("\n")
                for i, line in enumerate(lines):
                    if line.strip().upper().startswith("FROM") and i > 0:
                        issues.append("FROM should be the first instruction")
                    if "latest" in line.lower():
                        issues.append("Avoid using 'latest' tag - pin specific versions")
        elif config.config_type == "terraform":
            if not config.parsed_structure.get("resources"):
                issues.append("No resources defined in configuration")
        elif config.config_type == "kubernetes":
            if "apiVersion" not in config.raw_content:
                issues.append("Missing apiVersion field")
        result = ["# Configuration Repair"]
        if issues:
            result.append("Issues found:")
            for issue in issues:
                result.append(f"- {issue}")
            result.append("\nFixed version available with corrections applied.")
        else:
            result.append("No issues detected in this configuration.")
        return "\n".join(result)

    def _build_optimization(self, config: ConfigArtifact) -> str:
        lines = [f"# {config.config_type.upper()} Optimization"]
        lines.append("Optimization suggestions:")
        suggestions = {
            "docker": "Use multi-stage builds. Minimize layers. Pin base image versions.",
            "terraform": "Use modules for reuse. Enable state locking. Use remote state.",
            "kubernetes": "Set resource limits. Use liveness probes. Implement HPA.",
            "github_actions": "Cache dependencies. Use matrix builds. Optimize workflow triggers.",
            "jenkins": "Use shared libraries. Parallelize stages. Use pipeline as code.",
            "compose": "Set resource limits. Use health checks. Configure restart policies.",
            "cloudslang": "Use subflows for reuse. Add error handling. Configure timeouts.",
            "temporal": "Set retry policies. Use local activities. Configure timeouts.",
            "camunda": "Use message correlation. Set escalation boundaries. Optimize gateways.",
            "langgraph": "Use checkpointing. Configure persistence. Optimize state management.",
        }
        suggestion = suggestions.get(config.config_type, "Apply standard optimization practices.")
        lines.append(f"- {suggestion}")
        return "\n".join(lines)

    def _build_security_review(self, config: ConfigArtifact) -> str:
        lines = [f"# Security Review: {config.config_type.upper()}"]
        reviews = {
            "docker": "Avoid running as root. Use specific base image versions. Scan for vulnerabilities.",
            "terraform": "Do not hardcode secrets. Use remote state with encryption. Enable audit logging.",
            "kubernetes": "Use RBAC. Set pod security policies. Use network policies. Enable secrets encryption.",
            "github_actions": "Pin action versions. Use OIDC for cloud auth. Do not log secrets.",
            "jenkins": "Use credential bindings. Restrict script security. Audit pipeline executions.",
            "compose": "Do not expose unnecessary ports. Use secrets for sensitive data. Set user namespaces.",
            "cloudslang": "Validate inputs. Use encrypted credentials. Audit execution logs.",
            "temporal": "Use mTLS for communication. Encrypt data at rest. Audit workflow executions.",
        }
        review = reviews.get(config.config_type, "Follow security best practices for this technology.")
        lines.append(f"\n{review}")
        return "\n".join(lines)
