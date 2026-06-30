import yaml
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class OntologyEntry:
    """A single action entry in the domain ontology.

    Describes an automation action including its parameters,
    prerequisites, effects, error conditions, and permissions.
    """
    action: str
    domain: str
    category: str
    description: str = ""
    parameters: Dict[str, str] = field(default_factory=dict)
    prerequisites: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    error_conditions: List[str] = field(default_factory=list)
    required_permissions: List[str] = field(default_factory=list)
    estimated_duration_seconds: int = 60
    tags: List[str] = field(default_factory=list)


class DomainOntology:
    """A collection of ontology entries for a specific domain.

    Provides lookup, random sampling, and action listing for a
    single operational domain such as cloud computing or networking.
    """

    def __init__(self, name: str, entries: Dict[str, OntologyEntry]):
        """Initialize the domain ontology.

        Args:
            name: Domain name identifier.
            entries: Mapping of action names to OntologyEntry objects.
        """
        self.name = name
        self.entries = entries

    def get_random_entry(self) -> Optional[OntologyEntry]:
        """Return a random ontology entry from this domain, or None if empty."""
        if not self.entries:
            return None
        return random.choice(list(self.entries.values()))

    def get_entry(self, action: str) -> Optional[OntologyEntry]:
        """Look up an ontology entry by action name. Returns None if not found."""
        return self.entries.get(action)

    def get_actions(self) -> List[str]:
        """Return the list of all action names in this domain."""
        return list(self.entries.keys())

    def sample_entries(self, count: int) -> List[OntologyEntry]:
        """Return a random sample of up to `count` entries from this domain."""
        if count >= len(self.entries):
            return list(self.entries.values())
        return random.sample(list(self.entries.values()), count)


class OntologyLoader:
    """Loads and manages domain ontologies from YAML files and built-in defaults."""
    def __init__(self, ontology_dirs: Optional[List[Path]] = None):
        """Initialize the ontology loader.

        Args:
            ontology_dirs: Optional list of directories to scan for ontology files.
        """
        self.ontology_dirs = ontology_dirs or []
        self.domains: Dict[str, DomainOntology] = {}
        self._action_map: Dict[str, str] = {}

    def load_file(self, path: Path) -> Dict[str, DomainOntology]:
        """Load a single YAML ontology file and return parsed domains.

        Args:
            path: Path to the YAML file.

        Returns:
            Dictionary of domain names to DomainOntology objects.
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return self._parse_ontology(data, path.stem)

    def load_directory(self, directory: Path):
        """Load all YAML ontology files from a directory.

        Merges loaded entries into existing domains.
        """
        for f in sorted(list(directory.glob("*.yaml")) + list(directory.glob("*.yml"))):
            try:
                result = self.load_file(f)
                for domain_name, domain in result.items():
                    if domain_name in self.domains:
                        self.domains[domain_name].entries.update(domain.entries)
                    else:
                        self.domains[domain_name] = domain
                    for action in domain.entries:
                        self._action_map[action] = domain_name
            except Exception as e:
                print(f"Error loading ontology from {f}: {e}")

    def load_defaults(self):
        default_ontology = {
            "cloud_compute": {
                "provision_instance": {"description": "Provision cloud instance", "parameters": {"instance_type": "string", "region": "string"}, "error_conditions": ["InsufficientCapacity", "LimitExceeded"]},
                "deprovision_instance": {"description": "Deprovision instance", "parameters": {"instance_id": "string", "force": "boolean"}, "error_conditions": ["InstanceNotFound"]},
                "start_instance": {"description": "Start instance", "parameters": {"instance_id": "string"}, "error_conditions": ["IncorrectInstanceState"]},
                "stop_instance": {"description": "Stop instance", "parameters": {"instance_id": "string", "hibernate": "boolean"}, "error_conditions": ["IncorrectInstanceState"]},
                "restart_instance": {"description": "Restart instance", "parameters": {"instance_id": "string"}, "error_conditions": ["InstanceNotFound"]},
                "resize_instance": {"description": "Resize instance type", "parameters": {"instance_id": "string", "new_type": "string"}, "error_conditions": ["InsufficientCapacity"]},
                "create_snapshot": {"description": "Create snapshot", "parameters": {"volume_id": "string", "description": "string"}, "error_conditions": ["VolumeNotFound"]},
                "restore_snapshot": {"description": "Restore from snapshot", "parameters": {"snapshot_id": "string", "availability_zone": "string"}, "error_conditions": ["SnapshotNotFound"]},
                "migrate_instance": {"description": "Migrate instance", "parameters": {"instance_id": "string", "destination_host": "string"}, "error_conditions": ["MigrationFailed"]},
                "attach_volume": {"description": "Attach volume to instance", "parameters": {"volume_id": "string", "instance_id": "string", "device": "string"}, "error_conditions": ["VolumeNotFound"]},
                "detach_volume": {"description": "Detach volume from instance", "parameters": {"volume_id": "string", "instance_id": "string", "force": "boolean"}, "error_conditions": ["VolumeNotFound"]},
            },
            "cloud_networking": {
                "create_vpc": {"description": "Create VPC", "parameters": {"cidr": "string", "name": "string"}, "error_conditions": ["VpcLimitExceeded"]},
                "delete_vpc": {"description": "Delete VPC", "parameters": {"vpc_id": "string"}, "error_conditions": ["DependencyViolation"]},
                "create_subnet": {"description": "Create subnet", "parameters": {"vpc_id": "string", "cidr": "string", "availability_zone": "string"}, "error_conditions": ["InvalidSubnet"]},
                "create_security_group": {"description": "Create security group", "parameters": {"group_name": "string", "description": "string", "vpc_id": "string"}, "error_conditions": ["SecurityGroupLimitExceeded"]},
                "update_security_rule": {"description": "Update security rule", "parameters": {"group_id": "string", "rule": "string", "action": "string"}, "error_conditions": ["InvalidPermissionNotFound"]},
                "create_load_balancer": {"description": "Create load balancer", "parameters": {"name": "string", "subnets": "array", "type": "string"}, "error_conditions": ["DuplicateLoadBalancerName"]},
                "update_dns_record": {"description": "Update DNS record", "parameters": {"zone_id": "string", "name": "string", "value": "string", "type": "string"}, "error_conditions": ["InvalidChangeBatch"]},
                "block_ip": {"description": "Block IP address", "parameters": {"ip_address": "string", "reason": "string"}, "error_conditions": ["InvalidIPAddress"]},
            },
            "cloud_storage": {
                "create_bucket": {"description": "Create storage bucket", "parameters": {"bucket_name": "string", "region": "string"}, "error_conditions": ["BucketAlreadyExists"]},
                "upload_object": {"description": "Upload object", "parameters": {"bucket": "string", "key": "string", "source_path": "string"}, "error_conditions": ["NoSuchBucket"]},
                "download_object": {"description": "Download object", "parameters": {"bucket": "string", "key": "string", "destination_path": "string"}, "error_conditions": ["NoSuchKey"]},
                "delete_object": {"description": "Delete object", "parameters": {"bucket": "string", "key": "string"}, "error_conditions": ["NoSuchKey"]},
                "backup_storage": {"description": "Backup storage", "parameters": {"source_bucket": "string", "destination_bucket": "string"}, "error_conditions": ["AccessDenied"]},
                "restore_storage": {"description": "Restore storage", "parameters": {"restore_point": "string", "target_bucket": "string"}, "error_conditions": ["RestoreFailed"]},
            },
            "cloud_governance": {
                "deprovision_idle_resource": {"description": "Deprovision idle resource", "parameters": {"resource_type": "string", "age_hours": "integer", "dry_run": "boolean"}, "error_conditions": ["ResourceNotFound"]},
                "enforce_tagging_policy": {"description": "Enforce tag policy", "parameters": {"resource_type": "string", "required_tags": "array"}, "error_conditions": ["InvalidPolicy"]},
                "generate_cost_report": {"description": "Generate cost report", "parameters": {"time_period": "string", "granularity": "string"}, "error_conditions": ["InvalidParameter"]},
                "schedule_resource_shutdown": {"description": "Schedule shutdown", "parameters": {"resource_ids": "array", "schedule_cron": "string"}, "error_conditions": ["InvalidSchedule"]},
                "identify_idle_resource": {"description": "Identify idle resources", "parameters": {"threshold_hours": "integer", "resource_types": "array"}, "error_conditions": []},
                "notify_resource_owner": {"description": "Notify resource owner", "parameters": {"resource_id": "string", "owner_email": "string", "message": "string"}, "error_conditions": []},
            },
            "devops_pipeline": {
                "trigger_pipeline": {"description": "Trigger pipeline", "parameters": {"pipeline_name": "string", "branch": "string", "variables": "object"}, "error_conditions": ["PipelineNotFound"]},
                "deploy_application": {"description": "Deploy application", "parameters": {"application": "string", "environment": "string", "version": "string"}, "error_conditions": ["DeploymentFailed"]},
                "rollback_deployment": {"description": "Rollback deployment", "parameters": {"deployment_id": "string", "environment": "string"}, "error_conditions": ["RollbackFailed"]},
                "run_unit_tests": {"description": "Run unit tests", "parameters": {"project_path": "string", "test_filter": "string"}, "error_conditions": ["TestFailure"]},
                "run_integration_tests": {"description": "Run integration tests", "parameters": {"project_path": "string", "environment": "string"}, "error_conditions": ["TestFailure"]},
                "run_security_scan": {"description": "Run security scan", "parameters": {"target": "string", "scan_type": "string"}, "error_conditions": ["ScanFailed"]},
                "publish_artifact": {"description": "Publish artifact", "parameters": {"artifact_path": "string", "repository": "string"}, "error_conditions": ["PublishFailed"]},
                "notify_pipeline_status": {"description": "Notify pipeline status", "parameters": {"channel": "string", "status": "string", "details": "string"}, "error_conditions": []},
            },
            "devops_docker": {
                "build_image": {"description": "Build Docker image", "parameters": {"dockerfile_path": "string", "image_name": "string", "tags": "array"}, "error_conditions": ["BuildFailed"]},
                "push_image": {"description": "Push image to registry", "parameters": {"image_name": "string", "registry_url": "string"}, "error_conditions": ["PushFailed"]},
                "pull_image": {"description": "Pull image from registry", "parameters": {"image_name": "string", "tag": "string"}, "error_conditions": ["ImageNotFound"]},
                "run_container": {"description": "Run container", "parameters": {"image": "string", "container_name": "string", "ports": "array"}, "error_conditions": ["PortConflict"]},
                "stop_container": {"description": "Stop container", "parameters": {"container_name": "string", "timeout_seconds": "integer"}, "error_conditions": ["ContainerNotFound"]},
                "scale_container_service": {"description": "Scale container service", "parameters": {"service_name": "string", "desired_count": "integer"}, "error_conditions": ["ServiceNotFound"]},
            },
            "devops_git": {
                "create_branch": {"description": "Create branch", "parameters": {"repository": "string", "branch_name": "string", "source_branch": "string"}, "error_conditions": ["BranchAlreadyExists"]},
                "merge_branch": {"description": "Merge branch", "parameters": {"repository": "string", "source_branch": "string", "target_branch": "string"}, "error_conditions": ["MergeConflict"]},
                "create_pull_request": {"description": "Create PR", "parameters": {"repository": "string", "source_branch": "string", "target_branch": "string", "title": "string"}, "error_conditions": []},
                "approve_pull_request": {"description": "Approve PR", "parameters": {"repository": "string", "pull_request_id": "string"}, "error_conditions": ["PullRequestNotFound"]},
                "tag_release": {"description": "Tag release", "parameters": {"repository": "string", "tag": "string", "commit_sha": "string"}, "error_conditions": ["TagAlreadyExists"]},
            },
            "security_operations": {
                "rotate_secret": {"description": "Rotate secret", "parameters": {"secret_id": "string"}, "error_conditions": ["SecretNotFound"]},
                "revoke_access_key": {"description": "Revoke access key", "parameters": {"key_id": "string", "user_name": "string"}, "error_conditions": ["AccessKeyNotFound"]},
                "run_vulnerability_scan": {"description": "Run vulnerability scan", "parameters": {"target": "string", "scan_profile": "string"}, "error_conditions": ["ScanFailed"]},
                "disable_user": {"description": "Disable user", "parameters": {"user_name": "string"}, "error_conditions": ["UserNotFound"]},
                "quarantine_endpoint": {"description": "Quarantine endpoint", "parameters": {"device_id": "string", "reason": "string"}, "error_conditions": ["EndpointNotFound"]},
                "deploy_certificate": {"description": "Deploy certificate", "parameters": {"certificate_id": "string", "service": "string"}, "error_conditions": ["CertificateNotFound"]},
                "renew_certificate": {"description": "Renew certificate", "parameters": {"certificate_id": "string"}, "error_conditions": ["RenewalFailed"]},
            },
            "monitoring_incident": {
                "create_incident": {"description": "Create incident", "parameters": {"title": "string", "severity": "string", "service": "string"}, "error_conditions": []},
                "escalate_incident": {"description": "Escalate incident", "parameters": {"incident_id": "string", "reason": "string"}, "error_conditions": ["IncidentNotFound"]},
                "execute_remediation": {"description": "Execute remediation", "parameters": {"playbook_id": "string", "incident_id": "string"}, "error_conditions": ["RemediationFailed"]},
                "collect_logs": {"description": "Collect logs", "parameters": {"service": "string", "start_time": "string", "end_time": "string"}, "error_conditions": ["LogSourceUnavailable"]},
                "generate_postmortem": {"description": "Generate postmortem", "parameters": {"incident_id": "string"}, "error_conditions": ["IncidentNotFound"]},
                "acknowledge_alert": {"description": "Acknowledge alert", "parameters": {"alert_id": "string"}, "error_conditions": []},
                "notify_oncall": {"description": "Notify on-call engineer", "parameters": {"incident_id": "string", "severity": "string"}, "error_conditions": []},
            },
            "database": {
                "run_query": {"description": "Run database query", "parameters": {"connection_string": "string", "query": "string", "timeout_seconds": "integer"}, "error_conditions": ["QueryTimeout", "ConnectionFailed"]},
                "create_backup": {"description": "Create database backup", "parameters": {"database_name": "string", "backup_type": "string"}, "error_conditions": ["BackupFailed"]},
                "restore_backup": {"description": "Restore from backup", "parameters": {"database_name": "string", "backup_id": "string"}, "error_conditions": ["RestoreFailed"]},
                "migrate_schema": {"description": "Migrate schema", "parameters": {"migration_path": "string", "direction": "string"}, "error_conditions": ["MigrationFailed"]},
                "validate_data_integrity": {"description": "Validate data integrity", "parameters": {"table": "string", "checksum_algorithm": "string"}, "error_conditions": []},
            },
            "kubernetes": {
                "deploy_pod": {"description": "Deploy Kubernetes pod", "parameters": {"namespace": "string", "pod_spec": "object", "image": "string"}, "error_conditions": ["ImagePullBackOff", "CrashLoopBackOff"]},
                "scale_deployment": {"description": "Scale deployment", "parameters": {"deployment_name": "string", "replicas": "integer", "namespace": "string"}, "error_conditions": ["DeploymentNotFound"]},
                "rollout_restart": {"description": "Rollout restart", "parameters": {"deployment_name": "string", "namespace": "string"}, "error_conditions": ["RolloutFailed"]},
                "create_config_map": {"description": "Create config map", "parameters": {"name": "string", "namespace": "string", "data": "object"}, "error_conditions": ["AlreadyExists"]},
                "create_secret": {"description": "Create Kubernetes secret", "parameters": {"name": "string", "namespace": "string", "string_data": "object"}, "error_conditions": ["AlreadyExists"]},
                "delete_pod": {"description": "Delete pod", "parameters": {"pod_name": "string", "namespace": "string"}, "error_conditions": ["PodNotFound"]},
            },
            "itsm_servicenow": {
                "create_ticket": {"description": "Create ServiceNow ticket", "parameters": {"short_description": "string", "description": "string", "category": "string", "urgency": "string"}, "error_conditions": []},
                "update_ticket": {"description": "Update ServiceNow ticket", "parameters": {"sys_id": "string", "fields": "object"}, "error_conditions": ["TicketNotFound"]},
                "assign_ticket": {"description": "Assign ticket", "parameters": {"sys_id": "string", "assigned_to": "string", "assignment_group": "string"}, "error_conditions": ["InvalidAssignment"]},
                "resolve_ticket": {"description": "Resolve ticket", "parameters": {"sys_id": "string", "resolution_code": "string", "resolution_notes": "string"}, "error_conditions": ["TicketNotFound"]},
                "add_comment": {"description": "Add ticket comment", "parameters": {"sys_id": "string", "comment": "string"}, "error_conditions": []},
            },
            "finops": {
                "analyze_spend": {"description": "Analyze cloud spend", "parameters": {"time_period": "string", "granularity": "string", "group_by": "string"}, "error_conditions": []},
                "apply_budget": {"description": "Apply budget alert", "parameters": {"budget_amount": "number", "currency": "string", "thresholds": "array"}, "error_conditions": ["InvalidBudget"]},
                "tag_resource_for_cost": {"description": "Tag resource for cost tracking", "parameters": {"resource_arn": "string", "cost_center": "string", "project": "string"}, "error_conditions": []},
                "generate_savings_plan": {"description": "Generate savings plan recommendation", "parameters": {"workload_description": "string", "current_spend": "number"}, "error_conditions": []},
            },
        }

        for domain_name, entries in default_ontology.items():
            ontology_entries = {}
            for action, config in entries.items():
                ontology_entries[action] = OntologyEntry(
                    action=action,
                    domain=domain_name,
                    category=domain_name,
                    **config,
                )
            self.domains[domain_name] = DomainOntology(domain_name, ontology_entries)
            for action in ontology_entries:
                self._action_map[action] = domain_name

        return self.domains

    def _parse_ontology(self, data: dict, source_name: str) -> Dict[str, DomainOntology]:
        """Parse raw YAML data into DomainOntology objects.

        Args:
            data: Raw parsed YAML dictionary.
            source_name: Name of the source file (used as fallback domain name).

        Returns:
            Dictionary of domain names to DomainOntology objects.
        """
        domains = {}
        if not data:
            return domains
        for domain_name, entries in data.items():
            dname = domain_name.replace("workflow_ontology", "").strip("_") or source_name
            ontology_entries = {}
            if isinstance(entries, dict):
                for action_key, action_data in entries.items():
                    if isinstance(action_data, dict):
                        entry = OntologyEntry(
                            action=action_key,
                            domain=dname,
                            category=action_data.get("category", dname),
                            description=action_data.get("description", ""),
                            parameters=action_data.get("parameters", {}),
                            prerequisites=action_data.get("prerequisites", []),
                            effects=action_data.get("effects", []),
                            inputs=action_data.get("inputs", []),
                            outputs=action_data.get("outputs", []),
                            error_conditions=action_data.get("error_conditions", []),
                            required_permissions=action_data.get("required_permissions", []),
                            estimated_duration_seconds=action_data.get("estimated_duration_seconds", 60),
                            tags=action_data.get("tags", []),
                        )
                    else:
                        entry = OntologyEntry(action=action_key, domain=dname, category=dname, description=str(action_data))
                    ontology_entries[action_key] = entry
            elif isinstance(entries, list):
                for item in entries:
                    if isinstance(item, str):
                        ontology_entries[item] = OntologyEntry(action=item, domain=dname, category=dname)
                    elif isinstance(item, dict) and 'action' in item:
                        entry = OntologyEntry(
                            action=item['action'],
                            domain=dname,
                            category=item.get('category', dname),
                            description=item.get('description', ""),
                            parameters=item.get('parameters', {}),
                            error_conditions=item.get('error_conditions', []),
                        )
                        ontology_entries[item['action']] = entry
            if ontology_entries:
                domains[dname] = DomainOntology(dname, ontology_entries)
                for action in ontology_entries:
                    self._action_map[action] = dname
        return domains

    def get_domain(self, name: str):
        """Retrieve a DomainOntology by name, or None if not found."""
        return self.domains.get(name)

    def get_domain_for_action(self, action: str) -> Optional[str]:
        """Return the domain name that contains a given action, or None."""
        return self._action_map.get(action)

    def get_all_domains(self) -> List[str]:
        """Return the list of all loaded domain names."""
        return list(self.domains.keys())

    def get_all_actions(self) -> List[str]:
        """Return the list of all action names across all domains."""
        return list(self._action_map.keys())

    def search(self, query: str) -> List[OntologyEntry]:
        """Search for ontology entries matching the query in action name, description, or domain."""
        query = query.lower()
        results = []
        for domain in self.domains.values():
            for entry in domain.entries.values():
                if query in entry.action.lower() or query in entry.description.lower() or query in entry.domain.lower():
                    results.append(entry)
        return results

    def get_actions_by_domain(self, domain: str) -> List[str]:
        """Get all action names for a specific domain."""
        d = self.get_domain(domain)
        return d.get_actions() if d else []

    def random_action(self) -> Optional[OntologyEntry]:
        """Return a random ontology entry from a random domain, or None if empty."""
        if not self.domains:
            return None
        domain = random.choice(list(self.domains.values()))
        return domain.get_random_entry()

    def random_actions(self, count: int) -> List[OntologyEntry]:
        """Return a random sample of actions across all domains."""
        all_actions = self.get_all_actions()
        if not all_actions:
            return []
        count = min(count, len(all_actions))
        selected = random.sample(all_actions, count)
        result = []
        for action in selected:
            domain = self.domains.get(self._action_map.get(action))
            if domain:
                entry = domain.get_entry(action)
                if entry:
                    result.append(entry)
        return result
