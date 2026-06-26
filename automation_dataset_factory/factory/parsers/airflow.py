import os
import re
from typing import Dict, Iterator, List, Set

from ..ir.models import Workflow, Node, NodeType, Edge, EdgeType
from .base import BaseParser, ParseResult


class AirflowParser(BaseParser):
    @staticmethod
    def extensions() -> Set[str]:
        return {".py"}

    @staticmethod
    def filenames() -> Set[str]:
        return {"dag.py", "dags.py"}

    def detect(self, file_path: str) -> bool:
        if not file_path.endswith(".py"):
            return False
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read(4096)
            return bool(re.search(r'from\s+airflow\s+import\s+DAG|from\s+airflow\.models\s+import\s+DAG|DAG\s*\(', content))
        except Exception:
            return False

    def parse(self, repo_path: str, files: List[str]) -> Iterator[ParseResult]:
        dag_files = [f for f in files if self.detect(f)]
        for fp in dag_files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                dag_ids = re.findall(r'DAG\s*\(\s*["\'](\w+)["\']|dag_id\s*=\s*["\'](\w+)["\']', content)
                dag_names = set(d for pair in dag_ids for d in pair if d)
                if not dag_names:
                    dag_names.add(os.path.basename(fp).replace(".py", ""))

                default_args = {}
                args_match = re.search(r'default_args\s*=\s*({[^}]+})', content)
                if args_match:
                    try:
                        default_args = eval(args_match.group(1))
                    except Exception:
                        pass

                for dag_name in dag_names:
                    wf = self._make_workflow(dag_name, backend="airflow", domain="data_pipeline")
                    prev = wf.nodes[wf.start_node_id]
                    schedule = re.search(r'schedule_interval\s*=\s*["\']([^"\']+)["\']', content)
                    if schedule:
                        sched_node = Node(name="schedule_trigger", node_type=NodeType.CRON_TRIGGER,
                                          description=f"Schedule: {schedule.group(1)}")
                        wf.add_node(sched_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=sched_node.id))
                        prev = sched_node

                    operators = re.findall(r'(\w+)\s*=\s*(PythonOperator|BashOperator|DummyOperator|EmailOperator|'
                                           r'HttpOperator|PostgresOperator|S3FileTransformOperator|'
                                           r'SimpleHttpOperator|KubernetesPodOperator|SnowflakeOperator|'
                                           r'BigQueryOperator|DataFlowPythonOperator)\s*\(', content)
                    op_map = {}
                    for var_name, op_type in operators:
                        task_node = Node(name=var_name, node_type=NodeType.TASK,
                                         description=f"Airflow {op_type}: {var_name}")
                        wf.add_node(task_node)

                        retries = default_args.get("retries", 0)
                        if retries > 0:
                            from ..ir.models import RetryConfig
                            task_node.retry = RetryConfig(
                                max_attempts=retries + 1,
                                retryable_errors=default_args.get("retry_delay", 300),
                            )

                        retry_delay = default_args.get("retry_delay", 0)
                        if retry_delay:
                            from ..ir.models import TimeoutConfig
                            task_node.timeout = TimeoutConfig(duration_ms=retry_delay * 1000 if isinstance(retry_delay, (int, float)) else 300000)

                        op_map[var_name] = task_node

                    func_ops = re.findall(r'(\w+)\s*=\s*PythonOperator\(.*?python_callable\s*=\s*(\w+)', content)
                    for var_name, fn_name in func_ops:
                        if var_name in op_map:
                            op_map[var_name].description = f"Python callable: {fn_name}"
                            op_map[var_name].script_content = fn_name

                    bash_ops = re.findall(r'(\w+)\s*=\s*BashOperator\(.*?bash_command\s*=\s*["\']([^"\']+)', content)
                    for var_name, cmd in bash_ops:
                        if var_name in op_map:
                            op_map[var_name].script_content = cmd

                    dep_patterns = re.findall(r'(\w+)\s*(?:>>|<<|\.set_downstream|\.set_upstream)\s*(\w+)', content)
                    for src, tgt in dep_patterns:
                        if src in op_map and tgt in op_map:
                            wf.add_edge(Edge(source_id=op_map[src].id, target_id=op_map[tgt].id))

                    bit_shifts = re.findall(r'(\w+)\s*>>\s*(\w+)', content)
                    for src, tgt in bit_shifts:
                        if src in op_map and tgt in op_map:
                            wf.add_edge(Edge(source_id=op_map[src].id, target_id=op_map[tgt].id))

                    chain_patterns = re.findall(r'(\w+)\s*<<\s*(\w+)', content)
                    for tgt, src in chain_patterns:
                        if src in op_map and tgt in op_map:
                            wf.add_edge(Edge(source_id=op_map[src].id, target_id=op_map[tgt].id))

                    prev = wf.nodes[wf.start_node_id]
                    if op_map:
                        first_op = list(op_map.values())[0]
                        wf.add_edge(Edge(source_id=prev.id, target_id=first_op.id))
                        last_op = list(op_map.values())[-1]
                        prev = last_op

                    if "BranchPythonOperator" in content:
                        branch_node = Node(name="branch_operator", node_type=NodeType.SWITCH,
                                           description="Branching operator detected")
                        wf.add_node(branch_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=branch_node.id))
                        prev = branch_node

                    if "SubDagOperator" in content:
                        subdag_node = Node(name="subdag_operator", node_type=NodeType.SUBFLOW,
                                           description="SubDAG operator detected")
                        wf.add_node(subdag_node)
                        wf.add_edge(Edge(source_id=prev.id, target_id=subdag_node.id))
                        prev = subdag_node

                    wf.add_edge(Edge(source_id=prev.id, target_id=wf.end_node_ids[0]))
                    yield ParseResult(workflow=wf, technology="airflow",
                                      confidence=0.85, raw_content=content, file_path=fp)
            except Exception:
                continue
