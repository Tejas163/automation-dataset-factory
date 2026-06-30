# Knowledge Extraction

## Overview

The V15 Enterprise Knowledge Extraction system extracts structured knowledge from code repositories and converts it into SFT training records. It provides six extraction types covering APIs, patterns, errors, configurations, documentation, and runnable examples. The extracted knowledge is cross-referenced through entity linking and organized into enterprise ontologies.

## Extraction Types

| Type | Extractor | Source | Records Produced |
|------|-----------|--------|------------------|
| API | APIExtractor | SDK calls, REST calls, client libraries | API usage SFT records |
| Patterns | PatternExtractor | Workflow files, automation scripts | Pattern SFT records |
| Errors | ErrorExtractor | Error handlers, exception blocks, repair logic | Error handling SFT records |
| Configs | ConfigExtractor | YAML, JSON, TOML, INI, env files | Configuration SFT records |
| Documentation | KnowledgeDocExtractor | README, docs, comments, examples | Documentation SFT records |
| Examples | ExamplesExtractor | Runnable tests, scripts, code snippets | Example SFT records |

## Architecture

```
Repository (files, workflows)
    |
    v
KnowledgeExtractionEngine.extract_all()
    |
    +-- APIExtractor
    |       +-- extract_from_files() -> List[APIDefinition]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |       +-- generate_comparison_records() -> Iterator[SFTRecord]
    |
    +-- PatternExtractor
    |       +-- extract_from_workflow() -> List[AutomationPattern]
    |       +-- extract_from_repository() -> List[AutomationPattern]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |       +-- generate_workflow_pattern_records() -> Iterator[SFTRecord]
    |
    +-- ErrorExtractor
    |       +-- extract_from_repository() -> List[ExtractedError]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |
    +-- ConfigExtractor
    |       +-- extract_from_repository() -> List[ConfigArtifact]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |
    +-- KnowledgeDocExtractor
    |       +-- extract_from_repository() -> List[DocSection]
    |       +-- extract_code_comments() -> List[DocSection]
    |       +-- extract_examples_from_docs() -> List[DocSection]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |
    +-- ExamplesExtractor
    |       +-- extract_from_repository() -> List[RunnableExample]
    |       +-- extract_from_docs() -> List[RunnableExample]
    |       +-- generate_sft_records() -> Iterator[SFTRecord]
    |
    +-- OntologyBuilder
    |       +-- build_from_repository() -> EnterpriseOntology
    |
    +-- EntityLinker
    |       +-- link_repository() -> EntityLinkResult
    |
    +-- ReasoningEngine
            +-- generate_reasoning_traces() -> List[ReasoningTrace]
```

### Streaming Output

All extractors generate SFT records as Python iterators, enabling streaming to output files:

```python
engine = KnowledgeExtractionEngine()
for record in engine.extract_all(repo_path, files, technologies, workflows):
    if isinstance(record, KnowledgeExtractionResult):
        print(f"Extraction complete: {record.total_records} records")
    else:
        writer.write(record)
```

## APIExtractor

The `APIExtractor` identifies and extracts API definitions from source code files.

### Detection Patterns

- **SDK usage**: Imports and calls to known SDKs (boto3, google-cloud, azure-mgmt, kubernetes-client).
- **REST API calls**: HTTP requests to API endpoints using requests, httpx, aiohttp.
- **API client initialization**: Client instantiation with configuration.
- **API method calls**: Method invocations on API clients with parameters.
- **Pagination patterns**: Paginated API calls with pagination logic.

### Data Model

```python
@dataclass
class APIDefinition:
    name: str
    endpoint_or_method: str
    parameters: Dict[str, Any]
    return_type: str
    description: str
    source_file: str
    source_line: int
    technology: str
    category: str  # compute, storage, networking, etc.
    authentication: Optional[str]
    pagination: bool
```

### SFT Record Generation

```python
# Example SFT record from API extraction
{
  "id": "uuid",
  "task": "Call AWS EC2 describe_instances API",
  "difficulty": "INTERMEDIATE",
  "domain": "cloud",
  "instruction": "Write code to call the AWS EC2 describe_instances API with proper error handling",
  "input": "Technology: aws\nAPI: ec2.describe_instances\nParameters: Filters=[...]",
  "output": "import boto3\nec2 = boto3.client('ec2')\nresponse = ec2.describe_instances(Filters=[{'Name': 'instance-state-name', 'Values': ['running']}])\nfor reservation in response['Reservations']:\n    for instance in reservation['Instances']:\n        print(instance['InstanceId'])",
  "metadata": {
    "knowledge_type": "api",
    "source": "aws_deploy.py:42",
    "technology": "aws"
  }
}
```

## PatternExtractor

The `PatternExtractor` identifies reusable automation patterns from workflows and repository files.

### Pattern Types

- **Orchestration patterns**: Sequential execution, fan-out/join, pipeline.
- **Error handling patterns**: Retry with backoff, compensation, fallback.
- **Resource management patterns**: Provision-use-cleanup, state machine.
- **Data flow patterns**: Map-reduce, filter-transform-collect, batch processing.
- **Approval patterns**: Single approval, multi-approval, escalation.
- **Schedule patterns**: Cron-triggered, interval-based, event-driven.

### Data Model

```python
@dataclass
class AutomationPattern:
    name: str
    pattern_type: str
    description: str
    nodes: List[Node]
    edges: List[Edge]
    input_params: List[Parameter]
    output_params: List[Parameter]
    preconditions: List[str]
    postconditions: List[str]
    error_handling: List[str]
    source: str
    frequency: int
```

### Pattern Graph

The `PatternGraph` provides inter-pattern relationship analysis:

- **Dependencies**: Which patterns are prerequisites for others.
- **Compositions**: How patterns combine to form larger patterns.
- **Alternatives**: Equivalent patterns using different approaches.
- **Specializations**: More specific implementations of generic patterns.

### SFT Record Generation

```python
{
  "id": "uuid",
  "task": "Implement retry with exponential backoff pattern",
  "difficulty": "ADVANCED",
  "domain": "cloud",
  "instruction": "Implement the retry-with-exponential-backoff pattern for an automation workflow that calls an external API",
  "input": "Pattern: retry_with_backoff\nParameter: max_retries=3, base_delay=1.0, max_delay=60.0",
  "output": "<workflow code with retry logic>",
  "metadata": {
    "knowledge_type": "pattern",
    "pattern_type": "error_handling",
    "frequency": 12
  }
}
```

## ErrorExtractor

The `ErrorExtractor` analyzes error handling patterns, exception management, and repair strategies in automation code.

### Detection Sources

- **Try/catch blocks**: Exception handling structures.
- **Error handlers**: Dedicated error handling functions.
- **Retry logic**: Retry decorators, loops with retry conditions.
- **Compensation handlers**: Rollback and cleanup logic.
- **Error types**: Specific exception types caught and handled.
- **Repair strategies**: Self-healing and auto-remediation patterns.

### Data Model

```python
@dataclass
class ExtractedError:
    exception_type: str
    error_message: str
    handling_strategy: str  # retry, compensate, notify, ignore, fallback
    source_file: str
    source_line: int
    context: str
    recovery_action: str
    is_transient: bool
    severity: str  # critical, high, medium, low
```

### SFT Record Generation

```python
{
  "id": "uuid",
  "task": "Handle AWS throttling exception with retry",
  "difficulty": "ADVANCED",
  "domain": "cloud",
  "instruction": "Write error handling code for an AWS API call that may throw a throttling exception. Implement retry with exponential backoff and jitter.",
  "input": "Error: ThrottlingException\nStrategy: retry_with_exponential_backoff\nMax retries: 5",
  "output": "from botocore.exceptions import ClientError\nimport time\nfor attempt in range(5):\n    try:\n        response = client.describe_instances()\n        break\n    except ClientError as e:\n        if e.response['Error']['Code'] == 'Throttling':\n            wait = min(2 ** attempt + random.random(), 60)\n            time.sleep(wait)\n        else:\n            raise",
  "metadata": {
    "knowledge_type": "error",
    "error_type": "ThrottlingException",
    "strategy": "retry",
    "severity": "medium"
  }
}
```

## ConfigExtractor

The `ConfigExtractor` extracts configuration artifacts and environment settings from repository files.

### Detection Sources

- **Configuration files**: YAML, JSON, TOML, INI, CFG.
- **Environment files**: .env, .env.example.
- **Makefile and build config**: Makefile, CMakeLists.txt.
- **Container config**: Dockerfile, docker-compose.yml.
- **CI/CD config**: GitHub Actions, GitLab CI, Jenkinsfile.
- **Deployment config**: Kubernetes manifests, Terraform files.

### Data Model

```python
@dataclass
class ConfigArtifact:
    config_type: str
    file_path: str
    key_value_pairs: Dict[str, Any]
    nested_structure: Dict[str, Any]
    environment_vars: List[str]
    secrets_refs: List[str]  # references to secrets, not values
    technology: str
    purpose: str
```

### SFT Record Generation

```python
{
  "id": "uuid",
  "task": "Configure CloudSlang deployment YAML",
  "difficulty": "INTERMEDIATE",
  "domain": "devops",
  "instruction": "Create a configuration file for deploying a cloud application",
  "input": "Technology: cloudslang\nConfig type: deployment\nRequired keys: name, version, inputs, workflow",
  "output": "namespace: example.deployment\n\nimports:\n  base: /base/\n\nflow:\n  name: deploy_app\n  inputs:\n    - app_name\n    - environment: dev\n  workflow:\n    - provision_infra:\n        do: infra.provision\n    - deploy_app:\n        do: app.deploy\n    - verify:\n        do: health.check",
  "metadata": {
    "knowledge_type": "config",
    "config_type": "deployment",
    "technology": "cloudslang"
  }
}
```

## KnowledgeDocExtractor

The `KnowledgeDocExtractor` extracts documentation sections, code comments, and examples from repository documentation.

### Detection Sources

- **README files**: README.md, README.rst.
- **Documentation files**: docs/, wiki/ directories.
- **Code comments**: Docstrings, inline comments, block comments.
- **Inline examples**: Code examples in documentation.
- **Tutorial files**: tutorial/, examples/ directories.
- **API docs**: OpenAPI/Swagger specs, API markdown.

### Data Model

```python
@dataclass
class DocSection:
    title: str
    content: str
    section_type: str  # overview, usage, api, tutorial, example
    source_file: str
    source_line: int
    code_blocks: List[str]
    related_topics: List[str]
    technology: str
```

### SFT Record Generation

```python
{
  "id": "uuid",
  "task": "Explain how to create a workflow in CloudSlang",
  "difficulty": "BEGINNER",
  "domain": "cloud",
  "instruction": "Based on the documentation, explain the process of creating a CloudSlang workflow",
  "input": "Technology: cloudslang\nSource: README.md:12-45\nTopic: Creating workflows",
  "output": "To create a CloudSlang workflow: 1) Define a namespace, 2) Add imports for base flows, 3) Define flow inputs, 4) Add workflow steps with do: actions, 5) Define output mappings...",
  "metadata": {
    "knowledge_type": "documentation",
    "section_type": "tutorial",
    "code_blocks": 3
  }
}
```

## ExamplesExtractor

The `ExamplesExtractor` identifies runnable examples and code snippets from repositories.

### Detection Sources

- **Test files**: test_*.py, *_test.py, spec files.
- **Example scripts**: examples/ directory, sample code.
- **Notebooks**: Jupyter notebooks with automation examples.
- **CLI examples**: Command-line usage examples.
- **Integration tests**: End-to-end test scenarios.

### Data Model

```python
@dataclass
class RunnableExample:
    name: str
    description: str
    code: str
    language: str
    input_data: Optional[str]
    expected_output: Optional[str]
    dependencies: List[str]
    source_file: str
    is_runnable: bool
    category: str
```

### SFT Record Generation

```python
{
  "id": "uuid",
  "task": "Run the EC2 instance provisioning example",
  "difficulty": "INTERMEDIATE",
  "domain": "cloud",
  "instruction": "Create an EC2 instance using the example code from the repository",
  "input": "Example: provision_ec2.py\nDependencies: boto3\nPurpose: Launch an EC2 instance in us-east-1",
  "output": "import boto3\nec2 = boto3.resource('ec2', region_name='us-east-1')\ninstance = ec2.create_instances(\n    ImageId='ami-0c55b159cbfafe1f0',\n    InstanceType='t2.micro',\n    MinCount=1,\n    MaxCount=1\n)[0]\ninstance.wait_until_running()\nprint(f'Instance {instance.id} is running')",
  "metadata": {
    "knowledge_type": "example",
    "category": "infrastructure",
    "is_runnable": true
  }
}
```

## OntologyBuilder

The `OntologyBuilder` constructs enterprise ontologies from repository contents. The ontology captures domain-specific actions, entities, and relationships.

### Data Model

```python
@dataclass
class EnterpriseOntology:
    name: str
    version: str
    domains: List[Domain]
    actions: List[Action]
    entities: List[Entity]
    relationships: List[Relationship]
    metadata: Dict[str, Any]

@dataclass
class Action:
    name: str
    domain: str
    description: str
    parameters: List[Parameter]
    outputs: List[str]
    preconditions: List[str]
    postconditions: List[str]
    examples: List[str]

@dataclass
class Entity:
    name: str
    type: str
    domain: str
    properties: Dict[str, str]
    relationships: List[str]
```

### Ontology Export

```bash
adf build-ontology /path/to/repo -o ontology.yaml --format yaml
```

```yaml
name: cloud-automation
version: 1.0.0
domains:
  - compute
  - storage
  - networking
actions:
  - name: create_instance
    domain: compute
    description: Create a cloud compute instance
    parameters:
      - name: instance_type
        type: string
      - name: image_id
        type: string
    outputs:
      - instance_id
```

## EntityLinker

The `EntityLinker` cross-references entities across extraction types, creating a unified knowledge graph.

### Linking Types

- **API-to-Documentation**: Links API definitions to their documentation sections.
- **Pattern-to-Examples**: Links patterns to examples that implement them.
- **Error-to-Recovery**: Links error types to their repair strategies.
- **Config-to-API**: Links configuration keys to the APIs they configure.
- **Entity-to-Pattern**: Links entities to the patterns that use them.

### Result

```python
@dataclass
class EntityLinkResult:
    entities: Dict[str, LinkedEntity]
    links: List[EntityLink]
    clusters: List[EntityCluster]
```

## ReasoningEngine

The `ReasoningEngine` generates reasoning traces for extracted knowledge, enabling chain-of-thought training.

```python
class ReasoningEngine:
    def generate_reasoning_traces(
        self,
        extraction_result: KnowledgeExtractionResult,
        workflows: List[Workflow]
    ) -> List[ReasoningTrace]:
        # Generates step-by-step reasoning for:
        # - Why a specific API is used
        # - How to combine patterns
        # - Error recovery decision process
        # - Configuration parameter selection
```

## CLI Commands Reference

### Extract All Knowledge

```bash
adf extract-knowledge /path/to/repo -o knowledge_sft.jsonl \
  --max-apis 50 --max-errors 100 --max-examples 50
```

### Selective Extraction

```bash
adf extract-api /path/to/repo -o api_sft.jsonl
adf extract-patterns /path/to/repo -o patterns_sft.jsonl
adf extract-errors /path/to/repo -o errors_sft.jsonl
```

### Ontology Building

```bash
adf build-ontology /path/to/repo -o ontology.yaml
```

### Extraction Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--max-apis` | 50 | Maximum API definitions to extract |
| `--max-errors` | 100 | Maximum error records to extract |
| `--max-examples` | 50 | Maximum examples to extract |
| `--no-api` | False | Skip API extraction |
| `--no-patterns` | False | Skip pattern extraction |
| `--no-errors` | False | Skip error extraction |
| `--no-configs` | False | Skip configuration extraction |
| `--no-docs` | False | Skip documentation extraction |
| `--no-examples` | False | Skip example extraction |
