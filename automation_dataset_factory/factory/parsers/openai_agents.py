import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class OpenAIAgentsParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"agents.py", "agent.py", "main.py"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith(".py"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'from\s+(openai|agents)\s+import.*Agent|from\s+agents\s+import.*Runner', content) or
                        re.search(r'Runner\.run|Runner\.run_sync|Runner\.run_streamed', content) or
                        re.search(r'function_tool\s*\(|@function_tool', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        oai_files = [f for f in files if self.detect(f)]
        for fp in oai_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                wf = self._make_workflow("openai_agents", backend="openai_agents",
                                         domain="ai_workflow")
                prev = wf.nodes[wf.start_node_id]
                agent_map = {}

                agent_defs = re.findall(r'Agent\s*\(\s*name\s*=\s*["\']([^"\']+)["\']', content)
                simple_agents = re.findall(r'(\w+)\s*=\s*Agent\s*\(', content)

                for agent_name in agent_defs:
                    agent_node = Node(name=f"agent_{agent_name}", node_type=NodeType.LLM_CALL,
                                      description=f"OpenAI Agent: {agent_name}")
                    wf.add_node(agent_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=agent_node.id))
                    agent_map[agent_name] = agent_node
                    prev = agent_node

                for var_name in simple_agents:
                    if var_name not in agent_map and var_name.lower() not in ("agent",):
                        agent_node = Node(name=f"agent_{var_name}", node_type=NodeType.LLM_CALL,
                                          description=f"Agent: {var_name}")
                        wf.add_node(agent_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=agent_node.id))
                        agent_map[var_name] = agent_node
                        prev = agent_node

                tools = re.findall(r'@function_tool\s*\n\s*def\s+(\w+)', content)
                if not tools:
                    tools = re.findall(r'function_tool\s*\(\s*\n\s*def\s+(\w+)', content)
                if not tools:
                    tools = re.findall(r'(\w+)\s*=\s*function_tool\s*\(', content)

                for tool_name in tools:
                    tool_node = Node(name=f"tool_{tool_name}", node_type=NodeType.API,
                                     description=f"Agent tool: {tool_name}")
                    wf.add_node(tool_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=tool_node.id))
                    prev = tool_node

                handoffs = re.findall(r'handoffs\s*=\s*\[([^\]]+)\]', content)
                for handoff_str in handoffs:
                    handoff_names = re.findall(r'["\']?(\w+)["\']?', handoff_str)
                    hf_node = Node(name="handoffs", node_type=NodeType.SWITCH,
                                   description=f"Agent handoffs: {', '.join(handoff_names[:5])}")
                    wf.add_node(hf_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=hf_node.id))
                    prev = hf_node

                guardrails = re.findall(r'InputGuardrail|OutputGuardrail|guardrail', content)
                if guardrails:
                    gr_node = Node(name="guardrails", node_type=NodeType.VALIDATE,
                                   description="Agent input/output guardrails")
                    wf.add_node(gr_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=gr_node.id))
                    prev = gr_node

                run_calls = re.findall(r'Runner\.run\s*\(\s*(\w+)', content)
                for run_agent in run_calls:
                    run_node = Node(name=f"run_{run_agent}", node_type=NodeType.TASK,
                                    description=f"Agent execution: {run_agent}")
                    wf.add_node(run_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=run_node.id))
                    prev = run_node

                trace_configs = re.findall(r'tracing_disabled|TraceProvider|trace\s*\(', content)
                if trace_configs:
                    trace_node = Node(name="tracing_config", node_type=NodeType.TASK,
                                      description="Agent tracing configuration")
                    wf.add_node(trace_node)
                    wf.add_edge(Edge(source_id=prev.id, target_id=trace_node.id))
                    prev = trace_node

                wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                yield ParseResult(workflow=wf, technology="openai_agents",
                                  confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
