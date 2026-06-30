import os
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import OpenAIAgentsValidator


class OpenAIAgentsBackend(BackendPlugin):
    """Backend plugin for generating OpenAI Agents SDK agent code."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'openai_agents'."""
        return "openai_agents"

    def generate(self, workflow: Workflow) -> str:
        """Generates OpenAI Agents SDK Python code from the given workflow model."""
        name = workflow.metadata.name.replace(" ", "_") or "automation_agent"
        lines = [
            "from agents import Agent, Runner, function_tool, guardrail",
            "from agents.extensions.handoffs import handoff",
            "from typing import Any, Dict, List, Optional",
            "import asyncio",
            "",
        ]
        tool_fns = []
        agent_defs = []
        for i, (nid, node) in enumerate(workflow.nodes.items()):
            nt = node.node_type.name if node.node_type else "TASK"
            fname = f"{node.name.replace(' ', '_')}_{i}"
            desc = node.description or f"Execute {node.name}"
            if nt == "API":
                lines.append(f"@function_tool")
                lines.append(f"async def {fname}(url: str) -> str:")
                lines.append(f'    """Call API at {node.api_url or "endpoint"}"""')
                lines.append(f"    return f'Called {{url}}'")
                lines.append("")
                tool_fns.append(fname)
            elif nt == "DATABASE":
                lines.append(f"@function_tool")
                lines.append(f"async def {fname}(query: str) -> str:")
                lines.append(f'    """Execute query: {node.database_query or "SELECT"}"""')
                lines.append(f"    return f'Executed: {{query}}'")
                lines.append("")
                tool_fns.append(fname)
            elif nt == "SCRIPT":
                lines.append(f"@function_tool")
                lines.append(f"async def {fname}(code: str) -> str:")
                lines.append(f'    """Execute script"""')
                lines.append(f"    return f'Script output'")
                lines.append("")
                tool_fns.append(fname)
        lines.append(f"{name}_agent = Agent(")
        lines.append(f'    name="{name}",')
        lines.append(f'    instructions="Automation agent for: {workflow.metadata.description or name}",')
        if tool_fns:
            lines.append(f"    tools=[{', '.join(tool_fns)}],")
        lines.append(f")")
        lines.append("")
        lines.append(f"async def main():")
        lines.append(f"    result = await Runner.run({name}_agent, '{workflow.metadata.description or 'Execute automation workflow'}')")
        lines.append(f"    print(result.final_output)")
        lines.append("")
        lines.append(f"if __name__ == '__main__':")
        lines.append(f"    asyncio.run(main())")
        return "\n".join(lines)

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against OpenAI Agents-specific rules."""
        return OpenAIAgentsValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the OpenAI Agents templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
