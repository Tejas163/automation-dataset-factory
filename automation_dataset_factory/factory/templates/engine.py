import copy
import random
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from ..ir.models import (
    Workflow, Node, Edge, Parameter, NodeType, EdgeType,
    RetryConfig, TimeoutConfig, LoopConfig, CompensationConfig,
    ApprovalConfig, ParallelConfig, Condition, WorkflowMetadata,
    DatasetType, Difficulty, LoopType,
)


class TemplateCategory(Enum):
    PROVISIONING = "provisioning"; DEPROVISIONING = "deprovisioning"; BACKUP = "backup"
    RESTORE = "restore"; DEPLOYMENT = "deployment"; ROLLBACK = "rollback"
    INCIDENT_RESPONSE = "incident_response"; MONITORING = "monitoring"
    COMPLIANCE = "compliance"; REPORTING = "reporting"; NOTIFICATION = "notification"
    APPROVAL = "approval"; MAINTENANCE = "maintenance"; MIGRATION = "migration"
    SCALING = "scaling"; SECURITY = "security"; VALIDATION = "validation"
    CUSTOM = "custom"


@dataclass
class WorkflowTemplate:
    name: str
    category: TemplateCategory
    description: str
    node_sequence: List[Dict[str, Any]]
    edge_rules: List[Dict[str, Any]] = field(default_factory=list)
    parameter_bindings: Dict[str, str] = field(default_factory=dict)
    difficulty: Difficulty = Difficulty.INTERMEDIATE
    domain_tags: List[str] = field(default_factory=list)
    version: str = "1.0.0"

    def instantiate(self, rng: Optional[random.Random] = None) -> Workflow:
        rng = rng or random.Random()
        workflow = Workflow()
        prev_id = None
        for i, spec in enumerate(self.node_sequence):
            nt = NodeType[spec.get("type", "TASK")] if spec.get("type") in NodeType.__members__ else NodeType.TASK
            node = Node(name=spec.get("name", f"step_{i}"), description=spec.get("description", ""), node_type=nt, tags=self.domain_tags[:])
            for pname, ptype in spec.get("params", {}).items():
                node.parameters[pname] = Parameter(name=pname, type=ptype)
            if spec.get("retry"):
                node.retry = RetryConfig(max_attempts=rng.randint(2, 4))
            if spec.get("timeout"):
                node.timeout = TimeoutConfig(duration_ms=rng.choice([10000, 30000, 60000]))
            if spec.get("condition"):
                node.condition = Condition(expression=rng.choice(["{{ result.status }} == 'success'", "{{ result.exit_code }} == 0", "{{ result.valid }} == true"]), type="expression")
            if spec.get("loop"):
                node.loop = LoopConfig(loop_type=rng.choice(list(LoopType)), collection="items", variable="item", max_iterations=rng.randint(10, 100))
                node.node_type = NodeType.LOOP
            if spec.get("approval"):
                node.approval = ApprovalConfig(required_approvers=1, justification_required=True)
                node.node_type = NodeType.HUMAN_APPROVAL
            if spec.get("compensation"):
                node.compensation = CompensationConfig(strategy="ROLLBACK", description=f"Compensate {node.name}")
                node.node_type = NodeType.COMPENSATION
            if spec.get("parallel"):
                node.parallel = ParallelConfig(parallel_type="FAN_OUT_WAIT_ALL", max_concurrency=rng.randint(2, 5))
                node.node_type = NodeType.PARALLEL
            nid = workflow.add_node(node)
            if prev_id:
                etype = EdgeType.CONDITIONAL_TRUE if spec.get("condition") else EdgeType.SEQUENCE
                workflow.add_edge(Edge(source_id=prev_id, target_id=nid, edge_type=etype))
            prev_id = nid
        for rule in self.edge_rules:
            src = list(workflow.nodes.keys())[rule.get("source", 0)] if isinstance(rule.get("source"), int) else rule.get("source")
            tgt = list(workflow.nodes.keys())[rule.get("target", -1)] if isinstance(rule.get("target"), int) else rule.get("target")
            etype = EdgeType[rule.get("type", "SEQUENCE")] if rule.get("type") in EdgeType.__members__ else EdgeType.SEQUENCE
            if src in workflow.nodes and tgt in workflow.nodes:
                workflow.add_edge(Edge(source_id=src, target_id=tgt, edge_type=etype))
        if workflow.nodes:
            nids = list(workflow.nodes.keys())
            workflow.start_node_id = nids[0]
            workflow.end_node_ids = [nids[-1]]
        return workflow


class TemplateEngine:
    def __init__(self):
        self.templates: List[WorkflowTemplate] = []
        self._load_defaults()

    def _load_defaults(self):
        self.templates = [
            WorkflowTemplate(name="sequential_provisioning", category=TemplateCategory.PROVISIONING, description="Sequential provisioning", node_sequence=[
                {"name": "validate_inputs", "type": "TASK", "params": {"resource_type": "string", "region": "string"}, "timeout": True},
                {"name": "provision_resource", "type": "TASK", "params": {"resource_type": "string", "name": "string", "config": "object"}, "retry": True, "timeout": True},
                {"name": "verify_provisioning", "type": "TASK", "params": {"resource_id": "string"}, "retry": True, "timeout": True},
                {"name": "update_inventory", "type": "TASK", "params": {"resource_id": "string", "status": "string"}},
                {"name": "notify_completion", "type": "NOTIFICATION", "params": {"channel": "string", "message": "string"}},
            ], difficulty=Difficulty.BEGINNER),
            WorkflowTemplate(name="conditional_deprovisioning", category=TemplateCategory.DEPROVISIONING, description="Conditional deprovisioning", node_sequence=[
                {"name": "identify_resource", "type": "TASK", "params": {"resource_id": "string"}, "retry": True},
                {"name": "check_dependencies", "type": "TASK", "params": {"resource_id": "string"}, "retry": True},
                {"name": "evaluate_safety", "type": "CONDITION", "condition": True, "params": {"expression": "string"}},
                {"name": "safe_deprovision", "type": "TASK", "params": {"resource_id": "string", "force": "boolean"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "handle_blocked", "type": "TASK", "params": {"resource_id": "string", "reason": "string"}},
                {"name": "notify_outcome", "type": "NOTIFICATION", "params": {"result": "string"}},
            ], difficulty=Difficulty.INTERMEDIATE),
            WorkflowTemplate(name="parallel_backup", category=TemplateCategory.BACKUP, description="Parallel backup with verification", node_sequence=[
                {"name": "prepare_backup", "type": "TASK", "params": {"source": "string", "destination": "string"}, "retry": True},
                {"name": "run_parallel_backup", "type": "PARALLEL", "parallel": True, "params": {"targets": "array"}},
                {"name": "verify_backup_1", "type": "TASK", "params": {"backup_id": "string"}, "retry": True, "timeout": True},
                {"name": "verify_backup_2", "type": "TASK", "params": {"backup_id": "string"}, "retry": True, "timeout": True},
                {"name": "verify_backup_3", "type": "TASK", "params": {"backup_id": "string"}, "retry": True, "timeout": True},
                {"name": "report_status", "type": "NOTIFICATION", "params": {"status": "string"}},
            ], difficulty=Difficulty.ADVANCED),
            WorkflowTemplate(name="incident_response", category=TemplateCategory.INCIDENT_RESPONSE, description="Automated incident response", node_sequence=[
                {"name": "detect_incident", "type": "TASK", "params": {"alert_source": "string", "severity": "string"}},
                {"name": "classify_severity", "type": "CONDITION", "condition": True},
                {"name": "auto_remediate", "type": "TASK", "params": {"playbook": "string", "target": "string"}, "retry": True, "timeout": True},
                {"name": "escalate_human", "type": "HUMAN_APPROVAL", "approval": True, "params": {"incident_id": "string"}},
                {"name": "validate_remediation", "type": "TASK", "params": {"incident_id": "string"}, "retry": True},
                {"name": "notify_team", "type": "NOTIFICATION", "params": {"channel": "string", "message": "string"}},
            ], difficulty=Difficulty.ADVANCED),
            WorkflowTemplate(name="approval_pipeline", category=TemplateCategory.APPROVAL, description="Multi-step approval pipeline", node_sequence=[
                {"name": "submit_request", "type": "TASK", "params": {"request_type": "string", "details": "object"}},
                {"name": "validate_request", "type": "TASK", "params": {"request_id": "string"}, "retry": True},
                {"name": "manager_approval", "type": "HUMAN_APPROVAL", "approval": True},
                {"name": "execute_change", "type": "TASK", "params": {"change_id": "string"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "verify_change", "type": "TASK", "params": {"change_id": "string"}, "retry": True},
                {"name": "notify_completion", "type": "NOTIFICATION", "params": {"result": "string"}},
            ], difficulty=Difficulty.INTERMEDIATE),
            WorkflowTemplate(name="deployment_rollback", category=TemplateCategory.ROLLBACK, description="Deployment with rollback", node_sequence=[
                {"name": "prepare_deployment", "type": "TASK", "params": {"version": "string", "environment": "string"}},
                {"name": "deploy_application", "type": "TASK", "params": {"artifact": "string", "target": "string"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "run_smoke_tests", "type": "TASK", "params": {"endpoint": "string", "test_suite": "string"}, "retry": True, "timeout": True},
                {"name": "check_results", "type": "CONDITION", "condition": True},
                {"name": "rollback_deployment", "type": "TASK", "params": {"deployment_id": "string"}, "retry": True, "timeout": True},
                {"name": "mark_success", "type": "TASK", "params": {"deployment_id": "string", "status": "string"}},
                {"name": "notify_team", "type": "NOTIFICATION", "params": {"result": "string"}},
            ], difficulty=Difficulty.ADVANCED),
            WorkflowTemplate(name="scheduled_maintenance", category=TemplateCategory.MAINTENANCE, description="Scheduled maintenance", node_sequence=[
                {"name": "open_maintenance_window", "type": "TASK", "params": {"service": "string", "start_time": "string", "end_time": "string"}},
                {"name": "drain_traffic", "type": "TASK", "params": {"service": "string"}, "retry": True, "timeout": True},
                {"name": "apply_updates", "type": "TASK", "params": {"update_package": "string", "targets": "array"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "verify_service", "type": "TASK", "params": {"service": "string"}, "retry": True, "timeout": True},
                {"name": "restore_traffic", "type": "TASK", "params": {"service": "string"}, "retry": True},
                {"name": "close_maintenance_window", "type": "TASK", "params": {"service": "string", "outcome": "string"}},
                {"name": "report_completion", "type": "NOTIFICATION", "params": {"summary": "string"}},
            ], difficulty=Difficulty.INTERMEDIATE),
            WorkflowTemplate(name="security_compliance_scan", category=TemplateCategory.COMPLIANCE, description="Security compliance scan", node_sequence=[
                {"name": "define_scan_scope", "type": "TASK", "params": {"targets": "array", "policies": "array"}},
                {"name": "parallel_scanning", "type": "PARALLEL", "parallel": True},
                {"name": "scan_vulnerabilities", "type": "TASK", "params": {"target": "string"}, "retry": True, "timeout": True},
                {"name": "scan_compliance", "type": "TASK", "params": {"target": "string", "standard": "string"}, "retry": True, "timeout": True},
                {"name": "collect_findings", "type": "TASK", "params": {"scan_results": "array"}},
                {"name": "assess_risk", "type": "CONDITION", "condition": True},
                {"name": "remediate_critical", "type": "TASK", "params": {"finding_id": "string"}, "retry": True, "compensation": True},
                {"name": "generate_report", "type": "TASK", "params": {"findings": "array", "format": "string"}},
            ], difficulty=Difficulty.EXPERT),
            WorkflowTemplate(name="database_migration", category=TemplateCategory.MIGRATION, description="Database migration with rollback", node_sequence=[
                {"name": "backup_database", "type": "DATABASE", "params": {"connection": "string", "database": "string"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "validate_backup", "type": "TASK", "params": {"backup_id": "string"}, "retry": True},
                {"name": "run_migration", "type": "DATABASE", "params": {"migration_script": "string", "target_version": "string"}, "retry": True, "timeout": True},
                {"name": "verify_migration", "type": "TASK", "params": {"expected_version": "string"}, "retry": True},
                {"name": "check_data_integrity", "type": "VALIDATE", "params": {"tables": "array"}, "retry": True, "timeout": True},
                {"name": "update_schema_version", "type": "TASK", "params": {"version": "string"}},
            ], difficulty=Difficulty.EXPERT),
            WorkflowTemplate(name="auto_scaling", category=TemplateCategory.SCALING, description="Auto-scaling with health checks", node_sequence=[
                {"name": "monitor_metrics", "type": "TASK", "params": {"metric": "string", "threshold": "float"}},
                {"name": "evaluate_scale_decision", "type": "CONDITION", "condition": True},
                {"name": "scale_up", "type": "TASK", "params": {"service": "string", "desired_count": "integer"}, "retry": True, "timeout": True},
                {"name": "wait_for_steady_state", "type": "TASK", "params": {"service": "string", "healthy_count": "integer"}, "retry": True, "timeout": True},
                {"name": "verify_scaling", "type": "TASK", "params": {"service": "string", "expected_capacity": "integer"}, "retry": True},
                {"name": "notify_scaling_event", "type": "NOTIFICATION", "params": {"action": "string", "details": "string"}},
            ], difficulty=Difficulty.ADVANCED),
            WorkflowTemplate(name="cost_optimization", category=TemplateCategory.CUSTOM, description="Cloud cost optimization", node_sequence=[
                {"name": "analyze_current_spend", "type": "TASK", "params": {"time_period": "string", "granularity": "string"}},
                {"name": "identify_savings", "type": "TASK", "params": {"threshold": "float"}, "retry": True},
                {"name": "generate_recommendations", "type": "TASK", "params": {"resource_ids": "array"}},
                {"name": "approve_changes", "type": "HUMAN_APPROVAL", "approval": True},
                {"name": "apply_optimizations", "type": "TASK", "params": {"actions": "array"}, "retry": True, "timeout": True, "compensation": True},
                {"name": "verify_savings", "type": "TASK", "params": {"expected_savings": "float"}, "retry": True},
            ], difficulty=Difficulty.ADVANCED, domain_tags=["finops", "cost"]),
        ]

    def register_template(self, template: WorkflowTemplate):
        self.templates.append(template)

    def get_template(self, name: str) -> Optional[WorkflowTemplate]:
        for t in self.templates:
            if t.name == name:
                return t
        return None

    def get_templates_by_category(self, category: TemplateCategory) -> List[WorkflowTemplate]:
        return [t for t in self.templates if t.category == category]

    def sample(self, count: int = 1) -> List[WorkflowTemplate]:
        return random.sample(self.templates, min(count, len(self.templates)))

    def generate(self, template_name: Optional[str] = None, category: Optional[TemplateCategory] = None, rng: Optional[random.Random] = None) -> Workflow:
        rng = rng or random.Random()
        if template_name:
            template = self.get_template(template_name)
        elif category:
            templates = self.get_templates_by_category(category)
            template = rng.choice(templates) if templates else rng.choice(self.templates)
        else:
            template = rng.choice(self.templates)
        return template.instantiate(rng)

    def expand_template(self, template: WorkflowTemplate, mutations: int = 2, rng: Optional[random.Random] = None) -> Workflow:
        rng = rng or random.Random()
        wf = template.instantiate(rng)
        from ..mutation.engine import MutationEngine
        engine = MutationEngine(seed=rng.randint(0, 2**31))
        return engine.apply_multiple(wf, mutations)

    def load_from_yaml(self, path: Path) -> WorkflowTemplate:
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return WorkflowTemplate(
            name=data.get('name', path.stem),
            category=TemplateCategory(data.get('category', 'custom')) if data.get('category') in [c.value for c in TemplateCategory] else TemplateCategory.CUSTOM,
            description=data.get('description', ''),
            node_sequence=data.get('node_sequence', []),
            edge_rules=data.get('edge_rules', []),
            parameter_bindings=data.get('parameter_bindings', {}),
            difficulty=Difficulty[data.get('difficulty', 'INTERMEDIATE').upper()] if data.get('difficulty', '').upper() in Difficulty.__members__ else Difficulty.INTERMEDIATE,
            domain_tags=data.get('domain_tags', []),
            version=data.get('version', '1.0.0'),
        )

    def count(self) -> int:
        return len(self.templates)
