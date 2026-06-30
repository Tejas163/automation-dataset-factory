import os
from typing import Any, Dict, List, Optional
from .....factory.ir.models import Workflow, Node, NodeType, EdgeType
from .....factory.validators.base import ValidationResult
from ...manager import BackendPlugin
from .validator import CrewAIValidator


class CrewAIBackend(BackendPlugin):
    """Backend plugin for generating CrewAI multi-agent orchestration code."""

    @property
    def name(self) -> str:
        """Returns the backend identifier 'crewai'."""
        return "crewai"

    def generate(self, workflow: Workflow) -> str:
        """Generates CrewAI Python code from the given workflow model."""
        name = workflow.metadata.name.replace(" ", "_") or "AutomationCrew"
        lines = [
            "from crewai import Agent, Task, Crew, Process",
            "from crewai_tools import tool",
            "from typing import Any, Dict, List",
            "",
        ]
        agent_names = []
        task_names = []
        for i, (nid, node) in enumerate(workflow.nodes.items()):
            nt = node.node_type.name if node.node_type else "TASK"
            aname = f"agent_{node.name.replace(' ', '_')}"
            tname = f"task_{node.name.replace(' ', '_')}"
            agent_names.append(aname)
            task_names.append(tname)
            role_desc = node.description or f"Execute {node.name}"
            if nt == "API":
                lines.append(f"@tool('{node.name}')")
                lines.append(f"def {node.name.replace(' ', '_')}_tool(url: str) -> str:")
                lines.append(f'    """Call API at {node.api_url or "endpoint"}"""')
                lines.append(f'    return f"API response from {url}"')
                lines.append("")
                lines.append(f"{aname} = Agent(")
                lines.append(f'    role="{node.name} Operator",')
                lines.append(f'    goal="{role_desc}",')
                lines.append(f'    backstory="Expert in {node.name}",')
                lines.append(f'    tools=[{node.name.replace(" ", "_")}_tool],')
                lines.append(f"    verbose=True")
                lines.append(f")")
            elif nt == "DATABASE":
                lines.append(f"{aname} = Agent(")
                lines.append(f'    role="Database Operator",')
                lines.append(f'    goal="Execute {node.database_query or "query"}",')
                lines.append(f'    backstory="Database expert",')
                lines.append(f"    verbose=True")
                lines.append(f")")
            else:
                lines.append(f"{aname} = Agent(")
                lines.append(f'    role="{node.name} Specialist",')
                lines.append(f'    goal="{role_desc}",')
                lines.append(f'    backstory="Automated agent for {node.name}",')
                lines.append(f"    verbose=True")
                lines.append(f")")
            lines.append("")
            lines.append(f"{tname} = Task(")
            lines.append(f'    description="{role_desc}",')
            lines.append(f"    agent={aname},")
            if nt == "API":
                lines.append(f'    expected_output="API call result"')
            else:
                lines.append(f'    expected_output="Execution result"')
            lines.append(f")")
            lines.append("")
        lines.append(f"crew = Crew(")
        lines.append(f"    agents=[{', '.join(agent_names)}],")
        lines.append(f"    tasks=[{', '.join(task_names)}],")
        lines.append(f"    process=Process.sequential,")
        lines.append(f"    verbose=True")
        lines.append(f")")
        lines.append("")
        lines.append("# Execution")
        lines.append(f"result = crew.kickoff()")
        lines.append(f"print(result)")
        return "\n".join(lines)

    def validate(self, workflow: Workflow) -> List[ValidationResult]:
        """Validates the workflow against CrewAI-specific rules and constraints."""
        return CrewAIValidator().validate(workflow)

    def templates_dir(self) -> Optional[str]:
        """Returns the path to the CrewAI templates directory."""
        return os.path.join(os.path.dirname(__file__), "templates")
