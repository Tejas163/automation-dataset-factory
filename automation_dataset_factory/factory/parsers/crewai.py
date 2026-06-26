import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class CrewAIParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py", ".yml", ".yaml"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"crew.py", "agents.yaml", "tasks.yaml", "crew.yaml"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith((".py", ".yml", ".yaml")):
            return False
        basename = os.path.basename(file_path)
        if basename in ("crew.py", "agents.yaml", "tasks.yaml", "crew.yaml"):
            return True
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'from\s+crewai\s+import|Agent\s*\(|Task\s*\(|Crew\s*\(', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        import yaml
        crew_files = [f for f in files if self.detect(f)]
        for fp in crew_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("crewai_multi_agent", backend="crewai",
                                         domain="ai_workflow")
                prev = wf.nodes[wf.start_node_id]

                if fp.endswith((".yml", ".yaml")):
                    data = yaml.safe_load(content)
                    if isinstance(data, dict):
                        agents = data.get("agents", data.get("Agents", data.get("agents", [])))
                        if isinstance(agents, dict):
                            agents_list = []
                            for k, v in agents.items():
                                if isinstance(v, dict):
                                    agents_list.append({"name": k, **v})
                            agents = agents_list
                        if isinstance(agents, list):
                            for agent in agents:
                                agent_name = agent.get("name") or agent.get("role", "agent")
                                agent_node = Node(name=f"agent_{agent_name}", node_type=NodeType.LLM_CALL,
                                                  description=f"AI Agent: {agent_name}")
                                wf.add_node(agent_node)
                                wf.add_edge(Edge(source_id=prev.id, target_id=agent_node.id))
                                prev = agent_node

                        tasks = data.get("tasks", data.get("Tasks", []))
                        if isinstance(tasks, dict):
                            tasks_list = []
                            for k, v in tasks.items():
                                if isinstance(v, dict):
                                    tasks_list.append({"name": k, **v})
                            tasks = tasks_list
                        if isinstance(tasks, list):
                            for task in tasks:
                                task_name = task.get("name") or task.get("description", "task")[:40]
                                task_node = Node(name=f"task_{task_name}", node_type=NodeType.TASK,
                                                 description=f"Task: {task_name}")
                                wf.add_node(task_node)
                                wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                                prev = task_node
                else:
                    agents = re.findall(r'Agent\s*\(\s*role\s*=\s*["\']([^"\']+)', content)
                    for agent_role in agents:
                        agent_node = Node(name=f"agent_{agent_role}", node_type=NodeType.LLM_CALL,
                                          description=f"AI Agent role: {agent_role}")
                        wf.add_node(agent_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=agent_node.id))
                        prev = agent_node

                    tasks = re.findall(r'Task\s*\(\s*description\s*=\s*["\']([^"\']+)["\']', content)
                    for task_desc in tasks:
                        short_desc = task_desc[:60]
                        task_node = Node(name=f"task_{short_desc}", node_type=NodeType.TASK,
                                         description=task_desc)
                        wf.add_node(task_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=task_node.id))
                        prev = task_node

                    crews = re.findall(r'Crew\s*\(\s*agents\s*=\s*\[([^\]]+)\]', content)
                    for crew_str in crews:
                        crew_node = Node(name="crew_execution", node_type=NodeType.PARALLEL,
                                         description="CrewAI crew execution")
                        wf.add_node(crew_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=crew_node.id))
                        prev = crew_node

                    processes = re.findall(r'process\s*=\s*Process\.(\w+)', content)
                    if "hierarchical" in [p.lower() for p in processes]:
                        prev = Node(name="hierarchical_process", node_type=NodeType.SWITCH,
                                    description="Hierarchical agent process")
                        wf.add_node(prev)

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="crewai",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
