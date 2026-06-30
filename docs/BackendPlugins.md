# Backend Plugins

## Plugin Architecture Overview

Backend plugins convert canonical IR workflow DAGs into platform-specific automation code. They are the primary extension point in the Automation Dataset Factory, enabling support for new automation platforms without modifying the core generation pipeline.

### Design Principles

- **IR-First**: Plugins receive a validated IR Workflow, never raw prompts or templates.
- **Stateless**: Plugins hold no state between generations; all context is in the IR.
- **Streaming-Compatible**: Plugins generate code for one workflow at a time.
- **Validated**: Each plugin provides platform-specific validation rules.
- **Self-Contained**: All plugin code, templates, and configuration reside in a single directory.

### Plugin Lifecycle

```
1. Discovery: PluginManager scans backends/ directory
2. Loading: PluginManager imports and instantiates each plugin
3. Generation: BackendPlugin.generate(workflow) returns platform code
4. Validation: BackendPlugin.validate(workflow) returns validation results
5. Cache: Generated code is cached for reuse
```

## BackendPlugin Abstract Class

All backend plugins extend the `BackendPlugin` abstract base class:

```python
class BackendPlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin identifier (e.g., 'cloudslang', 'uipath')"""
        pass

    @abstractmethod
    def generate(self, workflow: Workflow) -> str:
        """Convert IR Workflow to platform-specific code string"""
        pass

    @abstractmethod
    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Platform-specific validation rules beyond IR validation"""
        pass
```

### ValidationResult

```python
@dataclass
class ValidationResult:
    is_valid: bool
    message: str
    severity: str  # "error", "warning", "info"
    location: Optional[str]  # Which part of the workflow
    rule: str  # Which validation rule was violated
```

## Implementing a New Backend

### Directory Structure

```
automation_dataset_factory/factory/plugins/backends/<name>/
    __init__.py      # Export BackendPlugin class
    backend.py       # Implement BackendPlugin abstract class
    validator.py     # Platform-specific validation
    templates/       # Workflow templates (YAML)
```

### Step 1: Create the Backend Class

```python
# backends/<name>/backend.py
from ....ir.models import Workflow, NodeType, EdgeType
from ..manager import BackendPlugin
from ...validators.base import ValidationResult


class MyBackend(BackendPlugin):
    @property
    def name(self) -> str:
        return "my_backend"

    def generate(self, workflow: Workflow) -> str:
        # Convert IR nodes and edges to platform-specific code
        lines = []
        for node_id in workflow.topological_sort():
            node = workflow.get_node(node_id)
            code = self._convert_node(node)
            lines.append(code)
        return "\n".join(lines)

    def _convert_node(self, node) -> str:
        # Map IR node types to platform primitives
        mapping = {
            NodeType.TASK: self._generate_task,
            NodeType.CONDITION: self._generate_condition,
            NodeType.LOOP: self._generate_loop,
            NodeType.PARALLEL: self._generate_parallel,
            NodeType.HUMAN_APPROVAL: self._generate_approval,
        }
        handler = mapping.get(node.node_type, self._generate_default)
        return handler(node)

    def validate(self, workflow: Workflow) -> list[ValidationResult]:
        results = []
        validator = MyValidator()
        results.extend(validator.validate_schema(workflow))
        results.extend(validator.validate_platform_rules(workflow))
        return results


# Export
__all__ = ["MyBackend"]
```

### Step 2: Create the Validator

```python
# backends/<name>/validator.py
from ....ir.models import Workflow, NodeType
from ...validators.base import ValidationResult


class MyValidator:
    def validate_schema(self, workflow: Workflow) -> list[ValidationResult]:
        results = []
        # Check that all nodes have names
        for node in workflow.nodes.values():
            if not node.name:
                results.append(ValidationResult(
                    is_valid=False,
                    message=f"Node {node.id} has no name",
                    severity="error",
                    location=f"nodes.{node.id}",
                    rule="required_name"
                ))
        return results

    def validate_platform_rules(self, workflow: Workflow) -> list[ValidationResult]:
        results = []
        # Platform-specific rules
        # e.g., my_backend does not support compensation
        for node in workflow.nodes.values():
            if node.compensation:
                results.append(ValidationResult(
                    is_valid=False,
                    message=f"Compensation not supported in node {node.id}",
                    severity="error",
                    location=f"nodes.{node.id}",
                    rule="no_compensation"
                ))
        return results
```

### Step 3: Create Templates

```yaml
# backends/<name>/templates/provision.yaml
name: provision_resource
category: provisioning
description: "Provision a cloud resource"
node_sequence:
  - {name: authenticate, type: API, params: {service: "auth"}}
  - {name: validate_inputs, type: VALIDATE, params: {rules: "required_fields"}}
  - {name: provision, type: TASK, params: {action: "create", resource: "instance"}}
  - {name: verify, type: VALIDATE, params: {check: "status"}}
difficulty: INTERMEDIATE
```

### Step 4: Register

```python
# __init__.py
from .backend import MyBackend

__all__ = ["MyBackend"]
```

The plugin is auto-discovered when the plugin manager scans the backends directory:

```python
from automation_dataset_factory.factory.plugins.manager import PluginManager
pm = PluginManager()
backend = pm.get_backend("my_backend")
code = backend.generate(workflow)
```

## Built-in Backends

### CloudSlang

Generates CloudSlang YAML flow definitions.

- **Directory**: `plugins/backends/cloudslang/`
- **File Extension**: `.sl.yaml`
- **Features**: Full YAML flow generation with namespace, workflow, inputs, outputs, and step definitions.
- **Supports**: All basic node types, conditions, loops, parallel execution, retry, subflows.
- **Templates**: 10+ provisioning and orchestration templates.
- **Validator**: Checks namespace uniqueness, input declarations, step references.

```yaml
namespace: automation.provision

flow:
  name: provision_instance
  inputs:
    - instance_type: t2.micro
    - region: us-east-1
  workflow:
    - authenticate:
        do: auth.login
    - provision:
        do: compute.create_instance
        with:
          instance_type: ${instance_type}
```

### UiPath

Generates UiPath XAML workflow files with accompanying project.json.

- **Directory**: `plugins/backends/uipath/`
- **File Extension**: `.xaml`
- **Features**: XAML activity trees with Sequence, Flowchart, and State Machine containers.
- **Supports**: Activities, conditions, loops (ForEach, While, DoWhile), parallel execution, error handling.
- **Validator**: Checks activity compatibility, variable naming, argument types.

```xml
<Activity mc:Ignorable="sap" ...>
  <Sequence DisplayName="Main Sequence">
    <Assign DisplayName="Initialize">
      <Assign.To>
        <OutArgument String>instanceId</OutArgument>
      </Assign.To>
    </Assign>
  </Sequence>
</Activity>
```

### LangGraph

Generates typed state graphs for LangGraph with checkpointing support.

- **Directory**: `plugins/backends/langgraph/`
- **File Extension**: `.py`
- **Features**: Python code with TypedDict state definitions, StateGraph construction, node and edge definitions.
- **Supports**: State machines, conditional edges, parallel execution, checkpointing, human-in-the-loop.
- **Validator**: Checks type definitions, state schema compatibility, cycle detection.

```python
from typing import TypedDict, List
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    messages: List[str]
    next_step: str

graph = StateGraph(AgentState)
graph.add_node("process", process_function)
graph.add_edge("process", "validate")
```

### Camunda BPMN

Generates BPMN 2.0 XML process definitions.

- **Directory**: `plugins/backends/camunda/`
- **File Extension**: `.bpmn`
- **Features**: BPMN 2.0 XML with start events, tasks, gateways, sequence flows, boundary events.
- **Supports**: User tasks, service tasks, script tasks, exclusive gateways, parallel gateways, event subprocesses, error boundary events, compensation.
- **Validator**: Checks BPMN schema validity, gateway balancing, dead path elimination.

```xml
<bpmn:process id="provisionProcess" name="Provision Process">
  <bpmn:startEvent id="start" />
  <bpmn:serviceTask id="provision" name="Provision Instance" />
  <bpmn:sequenceFlow id="flow1" sourceRef="start" targetRef="provision" />
</bpmn:process>
```

### Temporal

Generates Python workflow definitions for Temporal.

- **Directory**: `plugins/backends/temporal/`
- **File Extension**: `.py`
- **Features**: Python code with @workflow.defn, @activity.defn, workflow logic, signal handling, query handling.
- **Supports**: Workflow definitions, activity definitions, retry policies, timer, child workflows, signal/query handlers, saga patterns.
- **Validator**: Checks workflow/activity decorators, parameter types, retry configuration.

```python
from temporalio import workflow

@workflow.defn
class ProvisionWorkflow:
    @workflow.run
    async def run(self, instance_type: str) -> str:
        result = await workflow.execute_activity(
            provision_instance,
            instance_type,
            start_to_close_timeout=timedelta(minutes=5)
        )
        return result
```

### CrewAI

Generates multi-agent crew definitions for CrewAI.

- **Directory**: `plugins/backends/crewai/`
- **File Extension**: `.py`
- **Features**: Python code with Agent, Task, Crew class instantiations and role-based agent definitions.
- **Supports**: Agent role/goal/backstory definitions, task descriptions with expected output, crew with sequential/hierarchical process, tool assignment.
- **Validator**: Checks agent-role consistency, task-agent assignment, crew process configuration.

```python
from crewai import Agent, Task, Crew

researcher = Agent(
    role="Cloud Infrastructure Researcher",
    goal="Identify optimal cloud configuration",
    backstory="Expert in cloud architecture..."
)

provisioner = Agent(
    role="Infrastructure Provisioner",
    goal="Provision cloud resources",
    backstory="Automation specialist..."
)

task = Task(
    description="Provision EC2 instance in us-east-1",
    expected_output="Instance ID",
    agent=provisioner
)

crew = Crew(
    agents=[researcher, provisioner],
    tasks=[task],
    process="sequential"
)
```

### OpenAI Agents SDK

Generates agent/tool definitions for the OpenAI Agents SDK.

- **Directory**: `plugins/backends/openai_agents/`
- **File Extension**: `.py`
- **Features**: Python code with Agent class instantiations, function tools, handoffs, guardrails.
- **Supports**: Agent definitions with instructions, function tools with docstrings, handoff between agents, input/output guardrails.
- **Validator**: Checks tool function signatures, agent instruction completeness, handoff agent references.

```python
from agents import Agent, function_tool, Runner

@function_tool
def provision_instance(instance_type: str) -> str:
    """Provision a cloud compute instance.

    Args:
        instance_type: The EC2 instance type (e.g., t2.micro)

    Returns:
        The instance ID
    """
    return f"i-{instance_type}"

agent = Agent(
    name="Provisioner",
    instructions="Provision cloud resources based on user requests.",
    tools=[provision_instance]
)
```

## Template Format

Templates define reusable workflow patterns in YAML format:

```yaml
name: template_name                    # Unique template identifier
category: provisioning                 # Functional category
description: "Description"             # Human-readable description
node_sequence:                         # Ordered list of node definitions
  - name: step1                        # Node name
    type: TASK                         # NodeType enum value
    params:                            # Node parameters
      key: "value"
    retry: true                        # Enable retry for this node
    timeout_ms: 30000                  # Optional timeout
  - name: step2
    type: CONDITION
    params:
      expression: "${result == 'ok'}"
difficulty: INTERMEDIATE               # Default difficulty
domains:                               # Applicable domains
  - cloud
  - devops
```

The `TemplateEngine` loads templates, fills parameters, and constructs initial IR workflows:

```python
template = template_engine.get_template("provision_resource")
workflow = template_engine.instantiate(
    template,
    params={"instance_type": "t2.micro", "region": "us-east-1"}
)
```

## Validation Rules Per Backend

Each backend defines validation rules specific to its platform:

| Backend | Validation Rules |
|---------|-----------------|
| CloudSlang | Namespace format, input declarations, step do: references, flow termination, YAML structure |
| UiPath | Activity compatibility, variable naming ($ prefix), argument direction (In/Out/InOut), XAML well-formedness |
| LangGraph | State TypedDict schema, node function signatures, conditional edge predicates, cycle detection |
| Camunda | BPMN 2.0 XML schema, gateway balancing (split/join matching), dead path detection, event handler compatibility |
| Temporal | Decorator presence (@workflow.defn), activity return types, retry policy fields, start_to_close_timeout |
| CrewAI | Agent role/goal/backstory non-empty, task-assignment existence, crew process validity (sequential/hierarchical) |
| OpenAI Agents | Tool function docstrings, guardrail callable types, handoff agent references, instruction completeness |

## Best Practices for Backend Development

### 1. Follow the IR-First Principle

Always convert IR nodes and edges to platform code. Never generate platform code directly from templates or prompts. This ensures all training data has a consistent semantic representation.

### 2. Handle All Node Types

Support as many of the 33 IR node types as possible. For unsupported types, either:
- Decompose the complex node into simpler platform primitives.
- Raise a clear validation error that generation can repair.
- Skip the node and continue with a warning.

### 3. Preserve IR Metadata

Include the workflow ID, node names, and descriptions in generated code as comments or annotations. This enables traceability from output code back to the original IR.

### 4. Implement Comprehensive Validation

Validation should catch:
- **Syntax errors**: Invalid platform code structure.
- **Semantic errors**: Valid syntax but incorrect semantics.
- **Compatibility errors**: Platform-specific constraints violated.
- **Resource errors**: References to undefined resources or variables.

### 5. Test with Real Workflows

Validate your backend against diverse IR workflows covering:
- Simple linear sequences.
- Conditional branching (if/else, switch).
- Loops (for-each, while, until).
- Parallel execution (fan-out, join).
- Error handling (try/catch, retry, compensation).
- Human approval steps.
- Subflows and nested workflows.

### 6. Provide Templates

Include 5-10 workflow templates specific to your platform's typical use cases. Templates guide the planner toward realistic workflow structures.

### 7. Optimize Code Output

Generated code should follow platform best practices:
- Use idiomatic patterns for the target platform.
- Include error handling for production readiness.
- Follow naming conventions.
- Add comments for complex logic.

### 8. Document Limitations

Clearly document which IR features your backend:
- Fully supports.
- Partially supports (with limitations).
- Does not support (will raise validation errors).
