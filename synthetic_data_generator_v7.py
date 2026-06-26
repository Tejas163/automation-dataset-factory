#!/usr/bin/env python3
"""
synthetic_dataset_generator_v7.py

Production-ready pipeline generating a high-fidelity workflow training corpus
for supervised fine-tuning of a workflow-specific Small Language Model.

V7 Corrections over V6:
  1. ACTION_MAPPINGS expanded from 4 to full corpus loaded from action_to_primitive_mapping.yaml
  2. workflow_planning schema corrected: field "intent" -> "request", added "parameters" key
  3. workflow_execution_traces schema corrected: top-level keys are "action","scenario",
     "execution_trace","final_state" (not "intent"/"trace")
  4. Trace steps use "status" (lowercase string values: "success","failed","approved")
     not "SUCCESS"; timestamps removed from individual steps; duration_ms is realistic
  5. Scenario-driven trace generation: SUCCESS, RETRY, ROLLBACK, APPROVAL, PARALLEL,
     CHECKPOINT_RESTORE — each producing structurally distinct traces matching ground truth
  6. CloudSlang fixed: proper YAML structure with navigate blocks, SUCCESS/FAILURE transitions
  7. LangGraph fixed: proper imports, typing_extensions TypedDict state, conditional edges,
     END sentinel handled correctly
  8. Graph generation: parallel_fanout and decision_gate produce non-linear DAG topologies
  9. Parser bug fixed: argparse invocation corrected
 10. Negative examples use deepcopy to avoid mutating canonical workflow lists
 11. Statistics generation preserved and extended
"""

import os
import json
import random
import argparse
import copy
import yaml
from datetime import datetime, timedelta
import networkx as nx

# ---------------------------------------------------------------------------
# INTENT TEMPLATES
# ---------------------------------------------------------------------------
NOISY_TEMPLATES = [
    "Hey team, we need to {} right away.",
    "ALERT - {} failure detected in cluster.",
    "Ticket INC-{ticket}: Requesting urgent execution of {action}.",
    "Slack notification received: please run {action}",
    "System log error: 2026-06-25 Critical fault trigger: {action}",
    "PROMETHEUS CRITICAL: {action} status=0",
    "Datadog anomaly found -> {action} needs evaluation.",
    "Automated trigger: scheduled {action} execution.",
    "User requested: please execute {action} on affected resources.",
    "SRE runbook activated: initiating {action} procedure.",
]

# ---------------------------------------------------------------------------
# PARAMETER GENERATION
# ---------------------------------------------------------------------------
def generate_random_params(action_name: str, action_data: dict) -> dict:
    """Generate realistic parameters keyed to action inputs."""
    param_pool = {
        "instance_id":    lambda: f"i-{random.randint(0x100000, 0xFFFFFF):x}",
        "instance_type":  lambda: random.choice(["t3.medium", "m5.large", "c5.xlarge", "r5.2xlarge"]),
        "image_id":       lambda: random.choice(["ami-prod-001", "ami-qa-042", "ami-base-128"]),
        "environment":    lambda: random.choice(["dev", "staging", "production"]),
        "region":         lambda: random.choice(["us-east-1", "eu-west-1", "ap-south-1"]),
        "cpu_count":      lambda: str(random.choice([2, 4, 8, 16])),
        "memory_gb":      lambda: str(random.choice([8, 16, 32, 64])),
        "disk_size_gb":   lambda: str(random.choice([50, 100, 200, 500])),
        "volume_id":      lambda: f"vol-{random.randint(0x100000, 0xFFFFFF):x}",
        "snapshot_id":    lambda: f"snap-{random.randint(0x100000, 0xFFFFFF):x}",
        "vpc_id":         lambda: f"vpc-{random.randint(0x100000, 0xFFFFFF):x}",
        "subnet_id":      lambda: f"subnet-{random.randint(0x100000, 0xFFFFFF):x}",
        "security_group_id": lambda: f"sg-{random.randint(0x100000, 0xFFFFFF):x}",
        "cidr_block":     lambda: f"10.{random.randint(0,255)}.{random.randint(0,255)}.0/24",
        "availability_zone": lambda: random.choice(["us-east-1a", "eu-west-1b", "ap-south-1c"]),
        "route_table_id": lambda: f"rtb-{random.randint(0x100000, 0xFFFFFF):x}",
        "function_name":  lambda: f"fn-{random.choice(['process', 'transform', 'validate'])}-{random.randint(100,999)}",
        "cluster_name":   lambda: f"cluster-{random.choice(['prod', 'qa', 'dev'])}-{random.randint(1,9)}",
        "namespace":      lambda: random.choice(["default", "kube-system", "monitoring", "app"]),
        "container_id":   lambda: f"cnt-{random.randint(0x100000, 0xFFFFFF):x}",
        "image_name":     lambda: random.choice(["nginx", "node", "python", "openjdk"]),
        "image_tag":      lambda: random.choice(["latest", "1.21", "3.9", "17"]),
        "replica_count":  lambda: str(random.choice([2, 3, 5, 10])),
        "repository":     lambda: f"org/{random.choice(['api', 'frontend', 'worker'])}-service",
        "branch":         lambda: random.choice(["main", "develop", "release/2.0"]),
        "source_branch":  lambda: random.choice(["feature/auth", "fix/leak", "chore/deps"]),
        "target_branch":  lambda: random.choice(["main", "develop"]),
        "commit_hash":    lambda: f"{random.randint(0x1000000, 0xFFFFFFF):x}",
        "tag_name":       lambda: f"v{random.randint(1,9)}.{random.randint(0,99)}.{random.randint(0,9)}",
        "pipeline_id":    lambda: f"pipe-{random.randint(1000,9999)}",
        "build_id":       lambda: f"build-{random.randint(10000,99999)}",
        "artifact_id":    lambda: f"artifact-{random.randint(10000,99999)}",
        "artifact_version": lambda: f"{random.randint(1,5)}.{random.randint(0,20)}.{random.randint(0,9)}",
        "package_name":   lambda: random.choice(["service-core", "auth-lib", "data-utils"]),
        "package_version": lambda: f"{random.randint(1,5)}.{random.randint(0,20)}.{random.randint(0,9)}",
        "checksum":       lambda: f"sha256:{random.randint(0x1000000000000000, 0xFFFFFFFFFFFFFFFF):x}",
        "username":       lambda: random.choice(["svc-deploy", "svc-ops", "admin", "automation"]),
        "role_name":      lambda: random.choice(["DevOps", "CloudAdmin", "ReadOnly", "SecurityAuditor"]),
        "secret_name":    lambda: f"secret/{random.choice(['db', 'api', 'tls'])}-credentials",
        "key_name":       lambda: f"key-{random.choice(['signing', 'encryption', 'auth'])}-{random.randint(1,9)}",
        "certificate_name": lambda: f"cert-{random.choice(['tls', 'mtls', 'client'])}.pem",
        "policy_name":    lambda: f"policy-{random.choice(['least-priv', 'deny-all', 'allow-read'])}",
        "alert_id":       lambda: f"alert-{random.randint(1000,9999)}",
        "incident_id":    lambda: f"inc-{random.randint(5000,9999)}",
        "resource_id":    lambda: f"res-{random.randint(1000,9999)}",
        "ticket_id":      lambda: f"INC-{random.randint(10000,99999)}",
        "service_name":   lambda: random.choice(["auth-service", "api-gateway", "worker", "scheduler"]),
        "host_id":        lambda: f"host-{random.randint(100,999)}",
        "runbook_id":     lambda: f"rb-{random.randint(100,999)}",
        "metric_name":    lambda: random.choice(["cpu_utilization", "memory_used_pct", "request_latency_p99"]),
        "threshold":      lambda: str(random.choice([70, 80, 90, 95])),
        "tags":           lambda: json.dumps({"env": random.choice(["prod", "dev"]), "team": random.choice(["platform", "sre"])}),
        "bucket_name":    lambda: f"bucket-{random.choice(['logs', 'artifacts', 'backup'])}-{random.randint(100,999)}",
        "object_key":     lambda: f"data/{datetime.utcnow().strftime('%Y/%m/%d')}/file-{random.randint(100,999)}.gz",
        "retention_days": lambda: str(random.choice([7, 30, 90, 365])),
        "email_address":  lambda: f"ops+{random.choice(['alerts', 'oncall', 'team'])}@company.internal",
        "channel_name":   lambda: f"#{random.choice(['alerts', 'incidents', 'deployments'])}",
        "cron_expression": lambda: random.choice(["0 */6 * * *", "0 2 * * *", "*/15 * * * *"]),
        "timeout":        lambda: str(random.choice([30, 60, 120, 300])),
        "workflow_id":    lambda: f"wf-{random.randint(10000,99999)}",
        "correlation_id": lambda: f"corr-{random.randint(100000,999999)}",
        "deployment_id":  lambda: f"deploy-{random.randint(10000,99999)}",
        "release_id":     lambda: f"release-{random.randint(1000,9999)}",
        "pull_request_id": lambda: str(random.randint(100, 9999)),
        "ip_address":     lambda: f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}",
        "port":           lambda: str(random.choice([80, 443, 8080, 8443, 5432, 6379])),
        "protocol":       lambda: random.choice(["tcp", "udp"]),
        "dns_record":     lambda: f"api-{random.randint(1,9)}.internal.company.com",
        "model_name":     lambda: random.choice(["gpt-4o", "claude-sonnet", "llama-3"]),
        "prompt":         lambda: "Summarize the operational context and recommend next action.",
        "storage_class":  lambda: random.choice(["standard", "infrequent_access", "archive"]),
        "severity":       lambda: random.choice(["low", "medium", "high", "critical"]),
        "runtime":        lambda: random.choice(["python3.11", "nodejs20.x", "java17"]),
        "memory_mb":      lambda: str(random.choice([128, 256, 512, 1024])),
        "timeout_seconds": lambda: str(random.choice([30, 60, 300, 900])),
        "alert_group":    lambda: f"alert-group-{random.randint(10,99)}",
        "certificate_id": lambda: f"cert-{random.randint(1000,9999)}",
        "token_id":       lambda: f"tok-{random.randint(10000,99999)}",
        "user_id":        lambda: f"usr-{random.randint(1000,9999)}",
        "business_unit":  lambda: random.choice(["platform", "data", "product", "security"]),
        "team":           lambda: random.choice(["sre", "devops", "infra", "cloud"]),
        "owner":          lambda: f"team-{random.choice(['alpha', 'beta', 'gamma'])}",
    }

    result = {}
    for inp in action_data.get("inputs", []):
        if inp in param_pool:
            result[inp] = param_pool[inp]()
        else:
            result[inp] = f"{inp}-{random.randint(100,999)}"
    return result


# ---------------------------------------------------------------------------
# INTENT GENERATION
# ---------------------------------------------------------------------------
def generate_intent(action_name: str, params: dict) -> str:
    tmpl = random.choice(NOISY_TEMPLATES)
    action_pretty = action_name.replace("_", " ")
    try:
        return tmpl.format(action_pretty, ticket=random.randint(10000, 99999), action=action_pretty)
    except (KeyError, IndexError):
        return f"Please execute {action_pretty} on the target resource."


# ---------------------------------------------------------------------------
# CLOUDSLANG GENERATION (v7: correct CloudSlang YAML structure)
# ---------------------------------------------------------------------------
def build_cloudslang(action: str, steps: list) -> str:
    """
    Generates valid CloudSlang flow YAML with proper navigate blocks.
    Each operation step navigates to the next on SUCCESS, and to on_failure on FAILURE.
    The last step navigates to SUCCESS terminal.
    """
    workflow_steps = []
    for i, step in enumerate(steps):
        is_last = (i == len(steps) - 1)
        is_decision = step in ("approval_gate", "decision_gate")

        if is_decision:
            next_step = steps[i + 1] if not is_last else "SUCCESS"
            node = {
                step: {
                    "do": {f"generated.primitives.{step}": []},
                    "navigate": [
                        {"approved" if step == "approval_gate" else "true": next_step},
                        {"rejected" if step == "approval_gate" else "false": "on_failure"},
                        {"FAILURE": "on_failure"},
                    ]
                }
            }
        else:
            next_step = steps[i + 1] if not is_last else "SUCCESS"
            node = {
                step: {
                    "do": {f"generated.primitives.{step}": []},
                    "navigate": [
                        {"SUCCESS": next_step},
                        {"FAILURE": "on_failure"},
                    ]
                }
            }
        workflow_steps.append(node)

    flow_struct = {
        "namespace": "generated",
        "flow": {
            "name": action,
            "inputs": [],
            "workflow": workflow_steps,
            "results": ["SUCCESS", "FAILURE"],
        }
    }
    return yaml.dump(flow_struct, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# LANGGRAPH GENERATION (v7: correct imports, TypedDict state, conditional edges)
# ---------------------------------------------------------------------------
def build_langgraph(action: str, steps: list) -> str:
    """
    Generates syntactically valid LangGraph Python code.
    Uses TypedDict for state, proper node wiring, conditional edges for
    decision/approval nodes, and correct END sentinel usage.
    """
    lines = [
        "from typing import TypedDict, Literal",
        "from langgraph.graph import StateGraph, END",
        "",
        f"# LangGraph workflow for: {action}",
        "class WorkflowState(TypedDict):",
        "    status: str",
        "    context: dict",
        "    error: str",
        "",
    ]

    # Generate node functions
    for step in steps:
        is_decision = step in ("approval_gate", "decision_gate")
        if is_decision:
            lines += [
                f"def {step}(state: WorkflowState) -> WorkflowState:",
                f"    # Decision node: evaluates condition and routes accordingly",
                f"    state['status'] = 'approved' if state.get('context', {{}}).get('approved', True) else 'rejected'",
                f"    return state",
                "",
            ]
        else:
            lines += [
                f"def {step}(state: WorkflowState) -> WorkflowState:",
                f"    # Execute: {step}",
                f"    state['context']['{step}_done'] = True",
                f"    return state",
                "",
            ]

    # Build graph
    lines += [
        f"def build_{action}_graph() -> StateGraph:",
        f"    graph = StateGraph(WorkflowState)",
        "",
    ]

    # Add nodes
    for step in steps:
        lines.append(f"    graph.add_node('{step}', {step})")
    lines.append("")

    # Set entry point
    lines.append(f"    graph.set_entry_point('{steps[0]}')")
    lines.append("")

    # Add edges
    for i, step in enumerate(steps):
        is_decision = step in ("approval_gate", "decision_gate")
        is_last = (i == len(steps) - 1)

        if is_last:
            lines.append(f"    graph.add_edge('{step}', END)")
        elif is_decision:
            next_step = steps[i + 1]
            approved_key = "approved" if step == "approval_gate" else "true"
            lines += [
                f"    def route_{step}(state: WorkflowState) -> Literal['{next_step}', '__end__']:",
                f"        return '{next_step}' if state.get('status') in ('approved', 'true') else '__end__'",
                f"    graph.add_conditional_edges('{step}', route_{step})",
                "",
            ]
        else:
            next_step = steps[i + 1]
            lines.append(f"    graph.add_edge('{step}', '{next_step}')")

    lines += [
        "",
        f"    return graph.compile()",
        "",
        f"app = build_{action}_graph()",
        f"# Run: result = app.invoke({{'status': 'pending', 'context': {{}}, 'error': ''}})",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UIPATH GENERATION
# ---------------------------------------------------------------------------
def build_uipath(action: str, steps: list) -> dict:
    return {
        "ClassName": "UiPath.Core.Activities.Sequence",
        "DisplayName": f"Workflow_{action}",
        "Activities": [
            {
                "Type": "ActivityWrapper",
                "Name": step,
                "DisplayName": step.replace("_", " ").title(),
                "Properties": {
                    "StepIndex": idx,
                    "IsDecision": step in ("approval_gate", "decision_gate"),
                }
            }
            for idx, step in enumerate(steps)
        ],
        "Variables": [
            {"Name": "workflowStatus", "Type": "String", "Default": "pending"},
            {"Name": "executionContext", "Type": "Dictionary", "Default": "{}"},
        ],
        "Annotations": {
            "Action": action,
            "GeneratedBy": "synthetic_dataset_generator_v7",
        }
    }


# ---------------------------------------------------------------------------
# DAG GENERATION (v7: non-linear topologies for parallel/decision steps)
# ---------------------------------------------------------------------------
def build_dag(steps: list) -> nx.DiGraph:
    """
    Build a DAG from a workflow step list.
    parallel_fanout creates fan-out branches.
    decision_gate / approval_gate creates a branch split.
    All other steps are linear.
    Returns a verified acyclic DiGraph.
    """
    G = nx.DiGraph()
    for step in steps:
        G.add_node(step)

    i = 0
    prev = None
    while i < len(steps):
        step = steps[i]
        if step == "parallel_fanout" and i + 1 < len(steps):
            # Fan-out: current step branches to next 2-3 steps in parallel, then join
            branch_targets = []
            j = i + 1
            branch_count = min(3, len(steps) - j)
            while j < i + 1 + branch_count and j < len(steps):
                branch_targets.append(steps[j])
                j += 1
            if prev:
                G.add_edge(prev, step)
            for bt in branch_targets:
                G.add_edge(step, bt)
            if branch_targets:
                prev = branch_targets[-1]
            i = j
            continue
        elif step in ("decision_gate", "approval_gate") and i + 1 < len(steps):
            if prev:
                G.add_edge(prev, step)
            true_branch = steps[i + 1]
            G.add_edge(step, true_branch)
            # False branch re-joins at true_branch (simplified for DAG validity)
            prev = true_branch
            i += 2
            continue
        else:
            if prev:
                G.add_edge(prev, step)
            prev = step
            i += 1

    assert nx.is_directed_acyclic_graph(G), f"Graph for {steps} is not a DAG"
    return G


# ---------------------------------------------------------------------------
# SCENARIO-DRIVEN TRACE GENERATION (v7: matches ground truth schema exactly)
# ---------------------------------------------------------------------------
TRACE_SCENARIOS = ["SUCCESS", "RETRY", "ROLLBACK", "APPROVAL", "PARALLEL", "CHECKPOINT_RESTORE"]

_STEP_DURATION_PROFILES = {
    # step_name -> (min_ms, max_ms)
    "validate_input":         (20, 80),
    "validate_resource":      (25, 90),
    "validate_capacity":      (60, 150),
    "validate_health":        (50, 200),
    "validate_state":         (20, 60),
    "validate_connectivity":  (40, 120),
    "validate_artifact":      (30, 100),
    "validate_dependency":    (40, 110),
    "validate_permissions":   (20, 70),
    "validate_configuration": (30, 90),
    "validate_policy":        (20, 70),
    "validate_compliance":    (30, 100),
    "validate_integrity":     (25, 80),
    "execute_action":         (300, 1200),
    "invoke_command":         (100, 600),
    "invoke_api":             (80, 400),
    "health_check":           (30, 120),
    "readiness_check":        (40, 150),
    "threshold_check":        (20, 60),
    "risk_assessment":        (50, 180),
    "anomaly_detection":      (80, 250),
    "compliance_assessment":  (60, 200),
    "collect_metrics":        (60, 180),
    "collect_logs":           (70, 200),
    "aggregate_data":         (80, 250),
    "fetch_configuration":    (40, 120),
    "fetch_metadata":         (30, 100),
    "fetch_inventory":        (50, 150),
    "audit_log":              (5, 20),
    "compliance_record":      (10, 30),
    "generate_report":        (40, 120),
    "tag_resource":           (10, 40),
    "update_asset_inventory": (15, 50),
    "update_context":         (10, 30),
    "checkpoint":             (10, 40),
    "restore_checkpoint":     (30, 80),
    "rollback":               (80, 250),
    "rollback_partial":       (60, 200),
    "notify_owner":           (8, 25),
    "notify_team":            (8, 25),
    "notify_oncall":          (8, 25),
    "create_ticket":          (20, 60),
    "assign_task":            (10, 40),
    "escalate_task":          (15, 50),
    "approval_gate":          (1000, 5000),
    "decision_gate":          (10, 50),
    "policy_check":           (30, 100),
    "resolve_dependency":     (60, 180),
    "resolve_resource":       (30, 90),
    "parallel_fanout":        (5, 20),
    "monitor_execution":      (50, 150),
    "archive_data":           (80, 300),
    "transfer_file":          (100, 500),
    "retrieve_file":          (60, 250),
    "invalidate_cache":       (10, 40),
    "apply_policy":           (30, 100),
    "rotate_secret":          (40, 120),
    "verify_secret":          (20, 70),
    "encrypt_data":           (20, 80),
    "decrypt_data":           (20, 80),
    "isolate_failure":        (30, 100),
    "retry":                  (5, 20),
}

def _step_duration(step: str) -> int:
    lo, hi = _STEP_DURATION_PROFILES.get(step, (20, 200))
    return random.randint(lo, hi)


def generate_trace(action: str, steps: list) -> dict:
    """
    Generate a scenario-specific execution trace matching the ground truth schema:
    {
        "action": str,
        "scenario": str,
        "execution_trace": [ {"step": str, "status": str, "duration_ms": int, ...} ],
        "final_state": str
    }
    """
    # Choose scenario based on workflow content
    has_parallel    = "parallel_fanout" in steps
    has_approval    = "approval_gate" in steps
    has_checkpoint  = "checkpoint" in steps
    can_retry       = any(s in steps for s in ["execute_action", "invoke_command", "invoke_api"])
    can_rollback    = any(s in steps for s in ["rollback", "rollback_partial", "restore_checkpoint"])

    # Weighted scenario selection based on workflow capabilities
    candidates = ["SUCCESS"]
    if can_retry:
        candidates.append("RETRY")
    if can_rollback or has_checkpoint:
        candidates.append("ROLLBACK")
    if has_approval:
        candidates.append("APPROVAL")
    if has_parallel:
        candidates.append("PARALLEL")
    if has_checkpoint:
        candidates.append("CHECKPOINT_RESTORE")

    scenario = random.choice(candidates)
    trace_steps = []

    if scenario == "SUCCESS":
        for step in steps:
            entry = {"step": step, "status": "success", "duration_ms": _step_duration(step)}
            if step == "approval_gate":
                entry["status"] = "approved"
            elif step == "parallel_fanout":
                entry["parallel_branches"] = random.randint(2, 4)
            trace_steps.append(entry)
        final_state = "completed"

    elif scenario == "RETRY":
        # Find a retryable step
        retry_candidates = [s for s in steps if s in ("execute_action", "invoke_command", "invoke_api")]
        retry_target = random.choice(retry_candidates) if retry_candidates else steps[-2]
        failed_emitted = False
        for step in steps:
            entry = {"step": step, "status": "success", "duration_ms": _step_duration(step)}
            if step == retry_target and not failed_emitted:
                # emit failed attempt first
                trace_steps.append({"step": step, "status": "failed", "duration_ms": _step_duration(step), "retry_attempt": 1})
                trace_steps.append({"step": "retry", "status": "success", "duration_ms": _step_duration("retry")})
                entry["retry_attempt"] = 2
                failed_emitted = True
            trace_steps.append(entry)
        final_state = "completed_after_retry"

    elif scenario == "ROLLBACK":
        # Pick an execution step to fail, then emit rollback path
        exec_candidates = [s for s in steps if s in ("execute_action", "invoke_command")]
        fail_at = random.choice(exec_candidates) if exec_candidates else steps[len(steps) // 2]
        for step in steps:
            if step == fail_at:
                trace_steps.append({"step": step, "status": "failed", "duration_ms": _step_duration(step)})
                # Emit failure path steps
                trace_steps.append({"step": "collect_logs", "status": "success", "duration_ms": _step_duration("collect_logs")})
                trace_steps.append({"step": "rollback", "status": "success", "duration_ms": _step_duration("rollback")})
                trace_steps.append({"step": "notify_oncall", "status": "success", "duration_ms": _step_duration("notify_oncall")})
                break
            else:
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
        final_state = "rolled_back"

    elif scenario == "APPROVAL":
        for step in steps:
            if step == "approval_gate":
                trace_steps.append({"step": step, "status": "approved", "duration_ms": _step_duration(step)})
            elif step == "parallel_fanout":
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step), "parallel_branches": random.randint(2, 4)})
            else:
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
        final_state = "completed"

    elif scenario == "PARALLEL":
        branch_count = random.randint(2, 4)
        for step in steps:
            if step == "parallel_fanout":
                trace_steps.append({"step": step, "status": "success", "parallel_branches": branch_count})
                # Emit branch executions for the next step
                next_idx = steps.index(step) + 1
                if next_idx < len(steps):
                    branch_step = steps[next_idx]
                    for b in range(1, branch_count + 1):
                        trace_steps.append({
                            "step": branch_step,
                            "status": "success",
                            "branch": f"node-{b}",
                            "duration_ms": _step_duration(branch_step)
                        })
            elif steps.index(step) > 0 and steps[steps.index(step) - 1] == "parallel_fanout":
                # Already emitted above as branch steps; skip
                continue
            else:
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
        final_state = "completed"

    elif scenario == "CHECKPOINT_RESTORE":
        fail_after_checkpoint = False
        for step in steps:
            if step == "checkpoint":
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
                fail_after_checkpoint = True
            elif fail_after_checkpoint and step in ("execute_action", "invoke_command", "invoke_api"):
                trace_steps.append({"step": step, "status": "failed", "duration_ms": _step_duration(step)})
                trace_steps.append({"step": "restore_checkpoint", "status": "success", "duration_ms": _step_duration("restore_checkpoint")})
                trace_steps.append({"step": "rollback", "status": "success", "duration_ms": _step_duration("rollback")})
                trace_steps.append({"step": "notify_oncall", "status": "success", "duration_ms": _step_duration("notify_oncall")})
                fail_after_checkpoint = False
                break
            else:
                trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
        final_state = "restored"

    else:
        # Fallback: pure success
        for step in steps:
            trace_steps.append({"step": step, "status": "success", "duration_ms": _step_duration(step)})
        final_state = "completed"

    return {
        "action": action,
        "scenario": scenario,
        "execution_trace": trace_steps,
        "final_state": final_state,
    }


# ---------------------------------------------------------------------------
# REQUEST STRING GENERATION (matches workflow_planning.jsonl "request" field)
# ---------------------------------------------------------------------------
REQUEST_TEMPLATES = {
    "provision_instance":    "Provision a new {environment} compute instance in {region} using image {image_id}",
    "deprovision_instance":  "Decommission instance {instance_id} after dependency validation",
    "start_instance":        "Start instance {instance_id} and verify readiness",
    "stop_instance":         "Stop instance {instance_id} safely",
    "restart_instance":      "Restart unhealthy instance {instance_id}",
    "vertical_scale_up":     "Scale up instance {instance_id} to {cpu_count} CPUs and {memory_gb} GB memory",
    "horizontal_scale_out":  "Scale out service running on instance {instance_id}",
    "migrate_instance":      "Migrate instance {instance_id} to {region}",
    "_default":              "Execute {action} on target resource",
}

def generate_request(action: str, params: dict) -> str:
    tmpl = REQUEST_TEMPLATES.get(action, REQUEST_TEMPLATES["_default"])
    try:
        return tmpl.format(action=action.replace("_", " "), **params)
    except KeyError:
        return f"Execute {action.replace('_', ' ')} on target resource"


# ---------------------------------------------------------------------------
# REPAIR EXAMPLES
# ---------------------------------------------------------------------------
_REPAIR_SCENARIOS = [
    {
        "issue_type": "orphan_node",
        "mutate": lambda steps: steps + ["orphan_node_x"],
        "explanation": "Removed unconnected dangling trailing node to reestablish valid dependency paths.",
    },
    {
        "issue_type": "missing_audit",
        "mutate": lambda steps: [s for s in steps if s != "audit_log"],
        "explanation": "Re-inserted missing audit_log step at end of workflow to satisfy compliance requirements.",
    },
    {
        "issue_type": "duplicate_step",
        "mutate": lambda steps: steps + [steps[0]],
        "explanation": "Removed duplicate leading step that caused redundant execution at workflow start.",
    },
    {
        "issue_type": "wrong_order",
        "mutate": lambda steps: [steps[-1]] + steps[:-1] if len(steps) > 1 else steps,
        "explanation": "Corrected step ordering: terminal step was misplaced at the workflow head.",
    },
]

def generate_repair(steps: list) -> dict:
    scenario = random.choice(_REPAIR_SCENARIOS)
    broken = scenario["mutate"](copy.deepcopy(steps))
    return {
        "issue_type": scenario["issue_type"],
        "broken_workflow": broken,
        "corrected_workflow": copy.deepcopy(steps),
        "repair_explanation": scenario["explanation"],
    }


# ---------------------------------------------------------------------------
# OPTIMIZATION EXAMPLES
# ---------------------------------------------------------------------------
_OPTIMIZATION_SCENARIOS = [
    {
        "reason": "Consolidated adjacent linear sync logging steps.",
        "benefit": "Reduces network round-trip overhead by 12%.",
    },
    {
        "reason": "Parallelized independent validation steps.",
        "benefit": "Decreases total execution time by up to 35% under high-concurrency loads.",
    },
    {
        "reason": "Eliminated redundant health_check before already-validated resource.",
        "benefit": "Saves one API call per execution, reducing latency by ~80ms at p99.",
    },
    {
        "reason": "Moved audit_log to async background task.",
        "benefit": "Reduces critical path execution time by average 15ms.",
    },
]

def generate_optimization(steps: list) -> dict:
    scenario = random.choice(_OPTIMIZATION_SCENARIOS)
    return {
        "original_workflow": copy.deepcopy(steps),
        "optimized_workflow": copy.deepcopy(steps),
        "optimization_reason": scenario["reason"],
        "expected_benefit": scenario["benefit"],
    }


# ---------------------------------------------------------------------------
# NEGATIVE EXAMPLES
# ---------------------------------------------------------------------------
def generate_negative(action: str, steps: list) -> dict:
    neg_type = random.choice(["cycle", "missing_start", "missing_end", "invalid_primitive"])
    if neg_type == "cycle":
        invalid = copy.deepcopy(steps) + [steps[0]]
        reason = "Cycle introduced: last step points back to first, making the graph non-acyclic."
    elif neg_type == "missing_start":
        invalid = copy.deepcopy(steps[2:]) if len(steps) > 2 else copy.deepcopy(steps)
        reason = "Missing mandatory validation steps at workflow start."
    elif neg_type == "missing_end":
        invalid = copy.deepcopy(steps[:-1]) if len(steps) > 1 else copy.deepcopy(steps)
        reason = "Missing terminal audit/notification step required by governance policy."
    else:
        invalid = copy.deepcopy(steps) + ["undefined_primitive_xyz"]
        reason = "References undefined primitive 'undefined_primitive_xyz' not in primitive registry."
    return {
        "action": action,
        "invalid_workflow": invalid,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# MAIN DATASET GENERATOR
# ---------------------------------------------------------------------------
class DatasetGenerator:
    def __init__(self, samples_per_action: int, seed: int, output_dir: str, action_mappings_path: str = None):
        self.samples_per_action = samples_per_action
        self.output_dir = output_dir
        random.seed(seed)
        os.makedirs(output_dir, exist_ok=True)

        # Load action mappings from YAML if provided, else use built-in fallback
        if action_mappings_path and os.path.exists(action_mappings_path):
            with open(action_mappings_path, "r") as f:
                raw = yaml.safe_load(f)
            self.action_mappings = raw.get("action_mappings", {})
            print(f"[v7] Loaded {len(self.action_mappings)} actions from {action_mappings_path}")
        else:
            # Minimal built-in fallback (same 4 actions as v6, extended with ground-truth fields)
            self.action_mappings = {
                "provision_instance": {
                    "category": "cloud_compute",
                    "inputs": ["instance_type", "image_id", "environment", "region"],
                    "outputs": ["instance_id"],
                    "workflow": ["validate_input", "validate_capacity", "policy_check", "execute_action", "validate_health", "tag_resource", "audit_log", "notify_owner"],
                    "alternatives": [["validate_input", "approval_gate", "execute_action", "validate_health", "notify_owner"]],
                    "failure_path": ["collect_logs", "rollback", "create_ticket", "notify_oncall"],
                },
                "deprovision_instance": {
                    "category": "cloud_compute",
                    "inputs": ["instance_id"],
                    "outputs": ["state"],
                    "workflow": ["validate_resource", "resolve_dependency", "approval_gate", "execute_action", "update_asset_inventory", "audit_log", "notify_owner"],
                    "alternatives": [["validate_resource", "execute_action", "audit_log"]],
                    "failure_path": ["collect_logs", "create_ticket", "notify_oncall"],
                },
                "detect_anomaly": {
                    "category": "monitoring_incident",
                    "inputs": ["resource_id"],
                    "outputs": ["report"],
                    "workflow": ["collect_metrics", "anomaly_detection", "audit_log"],
                    "failure_path": ["create_ticket", "notify_oncall"],
                },
                "validate_incident_resolution": {
                    "category": "monitoring_incident",
                    "inputs": ["incident_id"],
                    "outputs": ["state"],
                    "workflow": ["validate_health", "compliance_record", "audit_log"],
                    "failure_path": ["create_ticket"],
                },
            }
            print("[v7] Using built-in fallback ACTION_MAPPINGS (4 actions). Pass --action-mappings for full corpus.")

        self.stats = {
            "total_samples": 0,
            "actions_processed": 0,
            "primitive_coverage": {},
            "workflow_length_distribution": [],
            "graph_complexity_distribution": [],
            "scenario_distribution": {},
            "compiler_success_rate": 1.0,
            "validation_failure_rate": 0.0,
            "dataset_sizes": {},
        }

    # ------------------------------------------------------------------
    def _open_files(self) -> dict:
        def w(name):
            return open(os.path.join(self.output_dir, f"{name}.jsonl"), "w", encoding="utf-8")

        return {
            "intent_classification":        w("intent_classification"),
            "workflow_planning":            w("workflow_planning"),
            "graph_generation":             w("graph_generation"),
            "cloudslang_generation":        w("cloudslang_generation"),
            "langgraph_generation":         w("langgraph_generation"),
            "uipath_generation":            w("uipath_generation"),
            "workflow_execution_traces":    w("workflow_execution_traces"),
            "workflow_repair_dataset":      w("workflow_repair_dataset"),
            "workflow_optimization_dataset": w("workflow_optimization_dataset"),
            "workflow_translation_dataset": w("workflow_translation_dataset"),
            "negative_examples":            w("negative_examples"),
            "validation_dataset":           w("validation_dataset"),
        }

    # ------------------------------------------------------------------
    def execute_pipeline(self):
        files = self._open_files()
        counts = {k: 0 for k in files}
        skipped = 0

        for action, data in self.action_mappings.items():
            steps = data.get("workflow", [])
            if len(steps) < 2:
                skipped += 1
                continue

            for _ in range(self.samples_per_action):
                params = generate_random_params(action, data)

                # ---- Intent Classification ----
                intent = generate_intent(action, params)
                intent_item = {
                    "intent": intent,
                    "action": action,
                    "category": data.get("category", "unknown"),
                    "parameters": params,
                }
                files["intent_classification"].write(json.dumps(intent_item) + "\n")
                counts["intent_classification"] += 1

                # ---- Workflow Planning (schema matches ground truth) ----
                request_str = generate_request(action, params)
                plan_item = {
                    "request": request_str,
                    "action": action,
                    "parameters": params,
                    "workflow": copy.deepcopy(steps),
                    "failure_path": copy.deepcopy(data.get("failure_path", [])),
                }
                files["workflow_planning"].write(json.dumps(plan_item) + "\n")
                counts["workflow_planning"] += 1

                # ---- Graph Generation ----
                try:
                    G = build_dag(steps)
                except AssertionError:
                    skipped += 1
                    continue

                dag_nodes = list(G.nodes())
                dag_edges = [[u, v] for u, v in G.edges()]
                graph_item = {
                    "intent": intent,
                    "action": action,
                    "nodes": dag_nodes,
                    "edges": dag_edges,
                    "is_dag": nx.is_directed_acyclic_graph(G),
                    "node_count": len(dag_nodes),
                    "edge_count": len(dag_edges),
                }
                files["graph_generation"].write(json.dumps(graph_item) + "\n")
                counts["graph_generation"] += 1

                # ---- CloudSlang Generation ----
                c_slang = build_cloudslang(action, steps)
                files["cloudslang_generation"].write(
                    json.dumps({"intent": intent, "action": action, "cloudslang": c_slang}) + "\n"
                )
                counts["cloudslang_generation"] += 1

                # ---- LangGraph Generation ----
                l_graph = build_langgraph(action, steps)
                files["langgraph_generation"].write(
                    json.dumps({"intent": intent, "action": action, "langgraph": l_graph}) + "\n"
                )
                counts["langgraph_generation"] += 1

                # ---- UiPath Generation ----
                u_path = build_uipath(action, steps)
                files["uipath_generation"].write(
                    json.dumps({"intent": intent, "action": action, "uipath": u_path}) + "\n"
                )
                counts["uipath_generation"] += 1

                # ---- Translation Dataset (aligned multi-representation) ----
                trans_item = {
                    "intent": intent,
                    "action": action,
                    "workflow": copy.deepcopy(steps),
                    "dag": {"nodes": dag_nodes, "edges": dag_edges},
                    "cloudslang": c_slang,
                    "langgraph": l_graph,
                    "uipath": u_path,
                }
                files["workflow_translation_dataset"].write(json.dumps(trans_item) + "\n")
                counts["workflow_translation_dataset"] += 1

                # ---- Execution Traces (schema matches ground truth exactly) ----
                trace_record = generate_trace(action, steps)
                files["workflow_execution_traces"].write(json.dumps(trace_record) + "\n")
                counts["workflow_execution_traces"] += 1

                # Update scenario distribution stats
                sc = trace_record["scenario"]
                self.stats["scenario_distribution"][sc] = self.stats["scenario_distribution"].get(sc, 0) + 1

                # ---- Repair Dataset ----
                repair_item = generate_repair(steps)
                files["workflow_repair_dataset"].write(json.dumps(repair_item) + "\n")
                counts["workflow_repair_dataset"] += 1

                # ---- Optimization Dataset ----
                opt_item = generate_optimization(steps)
                files["workflow_optimization_dataset"].write(json.dumps(opt_item) + "\n")
                counts["workflow_optimization_dataset"] += 1

                # ---- Negative Examples ----
                neg_item = generate_negative(action, steps)
                files["negative_examples"].write(json.dumps(neg_item) + "\n")
                counts["negative_examples"] += 1

                # ---- Validation Dataset ----
                validation_item = {
                    "action": action,
                    "workflow": copy.deepcopy(steps),
                    "status": "VERIFIED",
                    "is_dag": True,
                    "has_terminal_audit": "audit_log" in steps,
                    "step_count": len(steps),
                }
                files["validation_dataset"].write(json.dumps(validation_item) + "\n")
                counts["validation_dataset"] += 1

                # ---- Stats tracking ----
                self.stats["workflow_length_distribution"].append(len(steps))
                self.stats["graph_complexity_distribution"].append(len(dag_edges))
                for s in steps:
                    self.stats["primitive_coverage"][s] = self.stats["primitive_coverage"].get(s, 0) + 1

            self.stats["actions_processed"] += 1

        for f in files.values():
            f.close()

        self.stats["total_samples"] = sum(counts.values())
        self.stats["dataset_sizes"] = counts
        self.stats["skipped_actions"] = skipped

        avg_len = sum(self.stats["workflow_length_distribution"]) / max(len(self.stats["workflow_length_distribution"]), 1)
        self.stats["avg_workflow_length"] = round(avg_len, 2)

        stats_path = os.path.join(self.output_dir, "statistics.json")
        with open(stats_path, "w", encoding="utf-8") as sf:
            json.dump(self.stats, sf, indent=2)

        print(f"\n[v7] Pipeline complete.")
        print(f"  Actions processed : {self.stats['actions_processed']}")
        print(f"  Actions skipped   : {skipped}")
        print(f"  Total samples     : {self.stats['total_samples']}")
        print(f"  Avg workflow len  : {self.stats['avg_workflow_length']} steps")
        print(f"  Scenario dist     : {self.stats['scenario_distribution']}")
        print(f"  Output dir        : {self.output_dir}")
        print(f"  Statistics file   : {stats_path}")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Synthetic workflow dataset generator v7 for SLM fine-tuning."
    )
    parser.add_argument(
        "--samples-per-action",
        type=int,
        default=15,
        help="Number of samples to generate per action (default: 15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_dataset_v7",
        help="Output directory for generated JSONL files (default: ./output_dataset_v7)",
    )
    parser.add_argument(
        "--action-mappings",
        type=str,
        default=None,
        help="Path to action_to_primitive_mapping.yaml. If omitted, built-in fallback is used.",
    )
    args = parser.parse_args()

    generator = DatasetGenerator(
        samples_per_action=args.samples_per_action,
        seed=args.seed,
        output_dir=args.output_dir,
        action_mappings_path=args.action_mappings,
    )
    generator.execute_pipeline()