import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata, NodeType
from .entity_linker import EntityLinker
from .reasoning import ReasoningEngine, apply_reasoning_to_record


HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"}

API_PATTERNS = [
    (r"https?://[^\s\"'`<>]+", "url"),
    (r"(?:aws|s3|ec2|lambda|api|rest|graphql|rpc)[.:][a-z0-9]+", "service_call"),
    (r"(?:get|post|put|delete|patch|fetch|request|call|invoke)\s*\([^)]*\)", "http_call"),
    (r"(?:@|\.)(?:get|post|put|delete|patch)\(\s*[\"']/[^\"']*[\"']", "decorator_route"),
    (r"client\.\w+\.\w+\s*\([^)]*\)", "sdk_call"),
    (r"(?:boto3|botocore|google\.cloud|azure\.|kubernetes\.client)\.", "cloud_sdk_call"),
]

SDK_PATTERNS = {
    "boto3": "aws",
    "google.cloud": "gcp",
    "azure.": "azure",
    "kubernetes": "k8s",
    "docker": "docker",
    "github": "github",
    "gitlab": "gitlab",
    "slack_sdk": "slack",
    "pysnow": "servicenow",
    "jira": "jira",
    "datadog": "datadog",
    "pagerduty": "pagerduty",
    "redis": "redis",
    "psycopg2": "postgres",
    "pymongo": "mongodb",
    "sqlalchemy": "database",
}

AUTH_PATTERNS = [
    (r"api[_-]?key", "api_key"),
    (r"token", "token"),
    (r"bearer", "bearer"),
    (r"oauth", "oauth"),
    (r"basic\s*auth", "basic"),
    (r"secret", "secret"),
    (r"credential", "credential"),
    (r"session", "session"),
    (r"jwt", "jwt"),
    (r"certificate", "certificate"),
    (r"authorization", "authorization"),
]

RETRY_PATTERNS = [
    (r"retry", "retry"),
    (r"max_attempts?", "max_attempts"),
    (r"backoff", "backoff"),
    (r"exponential", "exponential_backoff"),
    (r"circuit.breaker", "circuit_breaker"),
    (r"timeout", "timeout"),
    (r"deadline", "deadline"),
]

PAGINATION_PATTERNS = [
    (r"next.?token", "next_token"),
    (r"page.?(?:token|size|number|limit)", "page_param"),
    (r"cursor", "cursor"),
    (r"offset", "offset"),
    (r"limit", "limit"),
    (r"max.?results?", "max_results"),
    (r"marker", "marker"),
]

ERROR_PATTERNS = [
    (r"try\s*:", "try_block"),
    (r"except", "catch_block"),
    (r"(?:raise|throw)\s+\w+", "raise_or_throw"),
    (r"status_code", "http_status_check"),
    (r"error.?code", "error_code_check"),
    (r"error.?message", "error_message_check"),
    (r"validation.?error", "validation_error"),
    (r"not.?found|404", "not_found"),
    (r"unauthorized|401", "unauthorized"),
    (r"forbidden|403", "forbidden"),
    (r"bad.?request|400", "bad_request"),
    (r"rate.?limit|429", "rate_limited"),
    (r"internal.?error|500", "internal_error"),
    (r"service.?unavailable|503", "service_unavailable"),
]


@dataclass
class APIDefinition:
    """Represents a detected API definition extracted from source code.

    Attributes:
        name: Name or identifier of the API
        url: URL endpoint of the API
        method: HTTP method (GET, POST, PUT, DELETE, etc.)
        parameters: Dictionary of parameter names to their metadata
        return_type: Expected return type of the API call
        authentication: List of authentication mechanisms detected
        retry_strategy: Configuration for retry behavior
        pagination: Configuration for pagination behavior
        error_handling: List of error handling mechanisms detected
        sdk: SDK library name if detected
        description: Human-readable description of the API
        source_file: Source file where the API was found
        line_number: Line number in the source file
        example_usage: Example usage code snippet
        request_body_schema: Schema of the request body
        response_schema: Schema of the response
    """
    name: str = ""
    url: str = ""
    method: str = "GET"
    parameters: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    return_type: str = ""
    authentication: List[str] = field(default_factory=list)
    retry_strategy: Dict[str, Any] = field(default_factory=dict)
    pagination: Dict[str, Any] = field(default_factory=dict)
    error_handling: List[str] = field(default_factory=list)
    sdk: str = ""
    description: str = ""
    source_file: str = ""
    line_number: int = 0
    example_usage: str = ""
    request_body_schema: Dict[str, Any] = field(default_factory=dict)
    response_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class APIMethod:
    """Represents a single method detected from an SDK usage.

    Attributes:
        name: Method name (e.g. "client.list_objects")
        signature: Full method call signature
        parameters: List of parameter dictionaries
        return_type: Expected return type
        description: Human-readable description
        exceptions: List of exceptions the method may raise
    """
    name: str
    signature: str
    parameters: List[Dict[str, Any]]
    return_type: str = ""
    description: str = ""
    exceptions: List[str] = field(default_factory=list)


@dataclass
class SDKUsage:
    """Represents usage of a specific SDK detected in source code.

    Attributes:
        sdk_name: Name of the SDK library
        service: Canonical service name
        methods: List of detected API methods
        version: SDK version string
        authentication: Mapping of auth parameter names to auth types
    """
    sdk_name: str
    service: str
    methods: List[APIMethod] = field(default_factory=list)
    version: str = ""
    authentication: Dict[str, str] = field(default_factory=dict)


class APIExtractor:
    """Extracts API definitions, SDK usage, and related metadata from source code.

    Uses regex patterns to discover REST endpoints, SDK calls, decorator routes,
    authentication schemes, retry strategies, pagination, and error handling patterns.
    Generates SFT records for explain, code generation, repair, parameter selection,
    and documentation tasks.
    """

    def __init__(self, max_apis: int = 50):
        """Initialize the API extractor.

        Args:
            max_apis: Maximum number of API definitions to extract
        """
        self.max_apis = max_apis
        self.linker = EntityLinker()
        self.reasoning = ReasoningEngine()

    def extract_from_files(self, files: List[str], repo_path: str) -> Iterator[APIDefinition]:
        """Extract API definitions from a list of source files.

        Scans code files for URL patterns, HTTP calls, SDK calls,
        decorator routes, and cloud SDK calls.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository for relative path resolution

        Yields:
            APIDefinition instances for each detected API
        """
        count = 0
        code_files = [f for f in files if f.endswith((".py", ".js", ".ts", ".java", ".go", ".sh", ".yaml", ".yml", ".json", ".tf", ".hcl"))]
        for fp in code_files[:200]:
            if count >= self.max_apis:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
            except Exception:
                continue

            rel_path = os.path.relpath(fp, repo_path)
            content = "".join(lines)

            for pattern, ptype in API_PATTERNS:
                for match in re.finditer(pattern, content, re.IGNORECASE):
                    if count >= self.max_apis:
                        break
                    api = self._extract_api(match, ptype, content, rel_path)
                    if api:
                        yield api
                        count += 1

    def extract_sdk_usage(self, content: str, file_path: str) -> Iterator[SDKUsage]:
        """Extract SDK usage patterns from file content.

        Detects known SDK libraries and their method invocations,
        including authentication parameters.

        Args:
            content: File content to scan
            file_path: Path of the source file (for reference)

        Yields:
            SDKUsage instances for each detected SDK
        """
        for sdk_name, service in SDK_PATTERNS.items():
            if sdk_name in content:
                usage = SDKUsage(sdk_name=sdk_name, service=service)
                method_pattern = re.compile(rf"{re.escape(sdk_name)}\.(\w+)\.(\w+)\s*\(([^)]*)\)")
                for match in method_pattern.finditer(content):
                    client = match.group(1)
                    method_name = match.group(2)
                    params_str = match.group(3)
                    params = self._parse_params(params_str)
                    api_method = APIMethod(
                        name=f"{client}.{method_name}",
                        signature=match.group(0),
                        parameters=params,
                    )
                    for auth_name, auth_type in AUTH_PATTERNS:
                        if re.search(auth_name, content, re.IGNORECASE):
                            usage.authentication[auth_name] = auth_type
                    usage.methods.append(api_method)
                if usage.methods:
                    yield usage

    def generate_sft_records(self, apis: Iterator[APIDefinition], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from extracted API definitions.

        Produces records for api_explain, api_generate_code, api_repair,
        api_parameter_selection, and api_documentation tasks.

        Args:
            apis: Iterator of API definitions to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each API and task type
        """
        for api in apis:
            trace = self.reasoning.generate_api_call_reasoning(api.name, api.method, api.parameters, api.description)

            yield self._make_record(
                task="api_explain",
                instruction=f"Explain the following API call: {api.method} {api.name}",
                input_text=json.dumps(self._api_to_dict(api), indent=2),
                output_text=self._build_api_explanation(api),
                technology=technology,
                trace=trace,
            )

            yield self._make_record(
                task="api_generate_code",
                instruction=f"Generate code using the following API: {api.method} {api.name}",
                input_text=json.dumps({"api": api.name, "method": api.method, "parameters": api.parameters, "description": api.description}, indent=2),
                output_text=self._build_usage_example(api),
                technology=technology,
                trace=trace,
            )

            if api.error_handling:
                yield self._make_record(
                    task="api_repair",
                    instruction=f"The following API usage has error handling issues. Identify and fix them.",
                    input_text=json.dumps({"api": api.name, "usage": api.example_usage or api.name, "errors": api.error_handling}, indent=2),
                    output_text=self._build_error_fix(api),
                    technology=technology,
                    trace=trace,
                )

            if api.parameters:
                yield self._make_record(
                    task="api_parameter_selection",
                    instruction=f"Given the API {api.name} ({api.method}), select the correct parameters for the described use case.",
                    input_text=json.dumps({"api": api.name, "method": api.method, "parameters": api.parameters, "description": api.description}, indent=2),
                    output_text=self._build_parameter_guide(api),
                    technology=technology,
                    trace=trace,
                )

            yield self._make_record(
                task="api_documentation",
                instruction=f"Generate documentation for the API: {api.method} {api.name}",
                input_text=json.dumps(self._api_to_dict(api), indent=2),
                output_text=self._build_api_documentation(api),
                technology=technology,
                trace=trace,
            )

    def generate_comparison_records(self, apis: List[APIDefinition], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records comparing pairs of APIs.

        Produces api_comparison records for up to 3 pairs of APIs.

        Args:
            apis: List of API definitions to compare
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each API comparison
        """
        if len(apis) < 2:
            return
        for i in range(min(len(apis), 3)):
            for j in range(i + 1, min(len(apis), i + 3)):
                a, b = apis[i], apis[j]
                trace = self.reasoning.generate_api_call_reasoning(f"{a.name}_vs_{b.name}", "COMPARE", {})
                yield self._make_record(
                    task="api_comparison",
                    instruction=f"Compare the following two APIs: {a.name} vs {b.name}",
                    input_text=json.dumps({"api_a": self._api_to_dict(a), "api_b": self._api_to_dict(b)}, indent=2),
                    output_text=self._build_comparison(a, b),
                    technology=technology,
                    trace=trace,
                )

    def _make_record(self, task: str, instruction: str, input_text: str, output_text: str, technology: str, trace) -> SFTRecord:
        record = SFTRecord(
            id=str(uuid4()),
            task=task,
            difficulty="INTERMEDIATE",
            domain=technology or "general",
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata=SFTMetadata(
                backend=technology or "api",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_api",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "api")

    def _extract_api(self, match: re.Match, ptype: str, content: str, rel_path: str) -> Optional[APIDefinition]:
        text = match.group(0)
        api = APIDefinition(source_file=rel_path)
        api.name = text[:80]

        if ptype == "url":
            api.url = text
            api.method = self._guess_method(text)
            return api

        if ptype == "http_call":
            api.method = self._extract_http_method(text)
            api.url = text
            api.parameters = self._extract_call_params(text)
            return api

        if ptype == "sdk_call" or ptype == "cloud_sdk_call":
            for sdk, service in SDK_PATTERNS.items():
                if sdk in text:
                    api.sdk = sdk
                    api.name = service
                    break
            api.parameters = self._extract_call_params(text)
            api.url = text
            return api

        if ptype == "decorator_route":
            url_match = re.search(r"[\"'](/[^\"']*)[\"']", text)
            if url_match:
                api.url = url_match.group(1)
                api.method = text.split(".")[-1].split("(")[0].upper()
                return api

        return None

    def _guess_method(self, url: str) -> str:
        for m in HTTP_METHODS:
            if m.lower() in url.lower():
                return m
        return "GET"

    def _extract_http_method(self, text: str) -> str:
        text_lower = text.lower()
        for m in sorted(HTTP_METHODS, key=len, reverse=True):
            if m.lower() in text_lower.split("(")[0]:
                return m
        return "GET"

    def _extract_call_params(self, text: str) -> Dict[str, Dict[str, Any]]:
        params = {}
        param_match = re.search(r"\(([^)]*)\)", text)
        if param_match:
            parts = [p.strip() for p in param_match.group(1).split(",") if p.strip()]
            for i, part in enumerate(parts):
                if "=" in part:
                    k, v = part.split("=", 1)
                    params[k.strip()] = {"value": v.strip(), "type": "keyword", "required": False}
                else:
                    params[f"param_{i}"] = {"value": part, "type": "positional", "required": True}
        return params

    def _parse_params(self, params_str: str) -> List[Dict[str, Any]]:
        params = []
        for part in params_str.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                params.append({"name": k.strip(), "value": v.strip(), "type": "keyword"})
            else:
                params.append({"name": f"param_{len(params)}", "value": part, "type": "positional"})
        return params

    def _api_to_dict(self, api: APIDefinition) -> Dict[str, Any]:
        return {
            "name": api.name, "url": api.url, "method": api.method,
            "parameters": api.parameters, "authentication": api.authentication,
            "retry": api.retry_strategy, "pagination": api.pagination,
            "error_handling": api.error_handling, "sdk": api.sdk,
            "description": api.description,
        }

    def _build_api_explanation(self, api: APIDefinition) -> str:
        lines = [f"# API: {api.method} {api.name}"]
        lines.append(f"HTTP Method: {api.method}")
        if api.url:
            lines.append(f"Endpoint: {api.url}")
        if api.description:
            lines.append(f"Description: {api.description}")
        if api.parameters:
            lines.append(f"\nParameters ({len(api.parameters)}):")
            for pname, pinfo in api.parameters.items():
                lines.append(f"  - {pname}: {pinfo.get('type', 'unknown')}")
        if api.authentication:
            lines.append(f"\nAuthentication: {', '.join(api.authentication)}")
        if api.retry_strategy:
            lines.append(f"\nRetry: {api.retry_strategy.get('strategy', 'configured')}")
        if api.error_handling:
            lines.append(f"\nError Handling: {', '.join(api.error_handling)}")
        if api.pagination:
            lines.append(f"\nPagination: {api.pagination.get('style', 'configured')}")
        return "\n".join(lines)

    def _build_usage_example(self, api: APIDefinition) -> str:
        lines = [f"# Example: Using {api.method} {api.name}"]
        if api.sdk:
            lines.append(f"import {api.sdk.split('.')[0]}")
            lines.append(f"\nclient = {api.sdk}.client()")
        else:
            lines.append("import requests")
            lines.append(f"\ndef call_api():")
            lines.append(f"    response = requests.{api.method.lower()}(\"{api.url}\")")
            lines.append(f"    if response.status_code == 200:")
            lines.append(f"        return response.json()")
            lines.append(f"    else:")
            lines.append(f"        response.raise_for_status()")
        return "\n".join(lines)

    def _build_error_fix(self, api: APIDefinition) -> str:
        lines = [f"# Fixed Error Handling for {api.name}"]
        lines.append("def call_with_error_handling():")
        lines.append("    try:")
        lines.append(f"        response = api_call()")
        lines.append("        response.raise_for_status()")
        lines.append("        return response.json()")
        lines.append("    except requests.exceptions.Timeout:")
        lines.append("        # Retry with backoff")
        lines.append("        return retry_with_backoff()")
        lines.append("    except requests.exceptions.RequestException as e:")
        lines.append("        # Log and notify")
        lines.append("        logger.error(f'API call failed: {e}')")
        lines.append("        raise")
        return "\n".join(lines)

    def _build_parameter_guide(self, api: APIDefinition) -> str:
        lines = [f"# Parameter Guide: {api.name}"]
        for pname, pinfo in api.parameters.items():
            required = pinfo.get("required", False)
            lines.append(f"- {pname}: {pinfo.get('type', 'any')}" + (" (required)" if required else " (optional)"))
        return "\n".join(lines)

    def _build_api_documentation(self, api: APIDefinition) -> str:
        lines = [f"## {api.method} {api.name}"]
        lines.append(f"\n**Endpoint:** {api.url or 'N/A'}")
        lines.append(f"\n**Description:** {api.description or 'API endpoint for automation'}")
        if api.parameters:
            lines.append(f"\n### Parameters")
            for pname, pinfo in api.parameters.items():
                lines.append(f"- `{pname}` ({pinfo.get('type', 'any')})")
        lines.append(f"\n### Authentication")
        lines.append(f"Requires: {', '.join(api.authentication) if api.authentication else 'Not specified'}")
        lines.append(f"\n### Error Codes")
        lines.append("- 400: Bad Request")
        lines.append("- 401: Unauthorized")
        lines.append("- 403: Forbidden")
        lines.append("- 404: Not Found")
        lines.append("- 429: Rate Limited")
        lines.append("- 500: Internal Server Error")
        return "\n".join(lines)

    def _build_comparison(self, a: APIDefinition, b: APIDefinition) -> str:
        lines = [f"# API Comparison: {a.name} vs {b.name}"]
        lines.append(f"\n## {a.name}")
        lines.append(f"- Method: {a.method}")
        lines.append(f"- SDK: {a.sdk or 'REST'}")
        lines.append(f"- Parameters: {len(a.parameters)}")
        lines.append(f"\n## {b.name}")
        lines.append(f"- Method: {b.method}")
        lines.append(f"- SDK: {b.sdk or 'REST'}")
        lines.append(f"- Parameters: {len(b.parameters)}")
        lines.append(f"\n## Key Differences")
        lines.append(f"- API style: {a.method} vs {b.method}")
        lines.append(f"- SDK support: {'Yes' if a.sdk else 'No'} vs {'Yes' if b.sdk else 'No'}")
        lines.append(f"- Parameter count: {len(a.parameters)} vs {len(b.parameters)}")
        return "\n".join(lines)

    def extract_auth_patterns(self, content: str) -> Iterator[Dict[str, str]]:
        """Extract authentication patterns from file content.

        Args:
            content: File content to scan

        Yields:
            Dictionaries with 'type' and 'pattern' keys for each auth pattern found
        """
        for pattern, auth_type in AUTH_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                yield {"type": auth_type, "pattern": pattern}

    def extract_retry_patterns(self, content: str) -> Iterator[Dict[str, Any]]:
        """Extract retry strategy patterns from file content.

        Args:
            content: File content to scan

        Yields:
            Dictionaries with 'type' and 'pattern' keys for each retry pattern found
        """
        for pattern, retry_type in RETRY_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                yield {"type": retry_type, "pattern": pattern}

    def extract_pagination(self, content: str) -> Iterator[Dict[str, Any]]:
        """Extract pagination patterns from file content.

        Args:
            content: File content to scan

        Yields:
            Dictionaries with 'type' and 'pattern' keys for each pagination pattern found
        """
        for pattern, page_type in PAGINATION_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                yield {"type": page_type, "pattern": pattern}

    def extract_error_handling(self, content: str) -> Iterator[Dict[str, Any]]:
        """Extract error handling patterns from file content.

        Args:
            content: File content to scan

        Yields:
            Dictionaries with 'type' and 'pattern' keys for each error handling pattern found
        """
        for pattern, error_type in ERROR_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                yield {"type": error_type, "pattern": pattern}
