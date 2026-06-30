import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Generator, List, Optional, Tuple


class FailureCategory(str, Enum):
    MISSING_NODE = "missing_node"
    WRONG_DEPENDENCY = "wrong_dependency"
    WRONG_RETRY = "wrong_retry"
    INCORRECT_LOOP = "incorrect_loop"
    APPROVAL_ERROR = "approval_error"
    INVALID_YAML = "invalid_yaml"
    INVALID_BPMN = "invalid_bpmn"
    WRONG_TERRAFORM_RESOURCE = "wrong_terraform_resource"
    MISSING_KUBERNETES_FIELD = "missing_kubernetes_field"
    BROKEN_LANGGRAPH_EDGE = "broken_langgraph_edge"
    INCORRECT_UIPATH_ACTIVITY = "incorrect_uipath_activity"
    PLANNING_HALLUCINATION = "planning_hallucination"
    EXECUTION_MISMATCH = "execution_mismatch"
    UNKNOWN = "unknown"


FAILURE_CATEGORIES: List[FailureCategory] = [
    FailureCategory.MISSING_NODE,
    FailureCategory.WRONG_DEPENDENCY,
    FailureCategory.WRONG_RETRY,
    FailureCategory.INCORRECT_LOOP,
    FailureCategory.APPROVAL_ERROR,
    FailureCategory.INVALID_YAML,
    FailureCategory.INVALID_BPMN,
    FailureCategory.WRONG_TERRAFORM_RESOURCE,
    FailureCategory.MISSING_KUBERNETES_FIELD,
    FailureCategory.BROKEN_LANGGRAPH_EDGE,
    FailureCategory.INCORRECT_UIPATH_ACTIVITY,
    FailureCategory.PLANNING_HALLUCINATION,
    FailureCategory.EXECUTION_MISMATCH,
    FailureCategory.UNKNOWN,
]


@dataclass
class FailureReport:
    category: FailureCategory
    count: int = 0
    percentage: float = 0.0
    examples: List[Dict[str, Any]] = field(default_factory=list)
    severity: str = "medium"
    description: str = ""
    suggestion: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value,
            "count": self.count,
            "percentage": round(self.percentage, 4),
            "severity": self.severity,
            "description": self.description,
            "suggestion": self.suggestion,
            "examples": self.examples[:5],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


@dataclass
class AnalysisConfig:
    max_examples_per_category: int = 10
    severity_threshold: float = 0.05
    include_examples: bool = True
    streaming: bool = True
    resume_path: Optional[str] = None


@dataclass
class AnalysisResult:
    reports: List[FailureReport] = field(default_factory=list)
    total_samples: int = 0
    total_failures: int = 0
    failure_rate: float = 0.0
    top_categories: List[FailureCategory] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "total_failures": self.total_failures,
            "failure_rate": round(self.failure_rate, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "top_categories": [c.value for c in self.top_categories],
            "reports": [r.to_dict() for r in self.reports],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        lines = ["# Error Analysis Report\n"]
        lines.append(f"- **Total Samples:** {self.total_samples}")
        lines.append(f"- **Total Failures:** {self.total_failures}")
        lines.append(f"- **Failure Rate:** {self.failure_rate:.2%}")
        lines.append(f"- **Elapsed:** {self.elapsed_seconds:.2f}s")
        lines.append("")
        lines.append("## Top Failure Categories\n")
        if self.top_categories:
            lines.append("| Category | Count | Percentage | Severity |")
            lines.append("|----------|-------|------------|----------|")
            for cat in self.top_categories:
                report = next((r for r in self.reports if r.category == cat), None)
                if report:
                    lines.append(
                        f"| {report.category.value} | {report.count} | "
                        f"{report.percentage:.2%} | {report.severity} |"
                    )
        lines.append("")
        lines.append("## Detailed Reports\n")
        for report in self.reports:
            if report.count == 0:
                continue
            lines.append(f"### {report.category.value}")
            lines.append(f"- **Count:** {report.count}")
            lines.append(f"- **Percentage:** {report.percentage:.2%}")
            lines.append(f"- **Severity:** {report.severity}")
            lines.append(f"- **Description:** {report.description}")
            lines.append(f"- **Suggestion:** {report.suggestion}")
            if report.examples:
                lines.append("")
                lines.append("#### Examples")
                for j, ex in enumerate(report.examples[:3]):
                    pred_snippet = ex.get("prediction", "")[:200]
                    ref_snippet = ex.get("reference", "")[:200]
                    lines.append(f"**Example {j + 1}:**")
                    lines.append(f"- Prediction: `{pred_snippet}`")
                    lines.append(f"- Reference: `{ref_snippet}`")
            lines.append("")
        return "\n".join(lines)

    def summary(self) -> str:
        top = self.top_categories[:3]
        parts = [
            f"Samples={self.total_samples}",
            f"Failures={self.total_failures}",
            f"Rate={self.failure_rate:.2%}",
            f"Top={[c.value for c in top]}",
        ]
        return " | ".join(parts)


class ErrorAnalyzer:
    def __init__(self, config: Optional[AnalysisConfig] = None):
        self.config = config or AnalysisConfig()
        self.last_result: Optional[AnalysisResult] = None

    def analyze(
        self,
        predictions: List[Dict],
        references: List[Dict],
        backends: Optional[List[str]] = None,
    ) -> Generator[Tuple[float, str], None, AnalysisResult]:
        start = time.time()
        total = max(len(predictions), len(references))
        total = min(total, len(predictions), len(references))
        if total == 0:
            result = AnalysisResult(
                total_samples=0,
                total_failures=0,
                failure_rate=0.0,
                top_categories=[],
                reports=[],
                elapsed_seconds=0.0,
            )
            self.last_result = result
            yield (1.0, "DONE")
            return result

        category_counts: Dict[FailureCategory, int] = {c: 0 for c in FAILURE_CATEGORIES}
        category_examples: Dict[FailureCategory, List[Dict[str, Any]]] = {c: [] for c in FAILURE_CATEGORIES}

        for i in range(total):
            pred_item = predictions[i] if i < len(predictions) else {}
            ref_item = references[i] if i < len(references) else {}
            p_text = pred_item.get("prediction", "") if isinstance(pred_item, dict) else str(pred_item)
            r_text = ref_item.get("reference", "") if isinstance(ref_item, dict) else str(ref_item)
            backend = backends[i] if backends and i < len(backends) else None

            category = self.classify_failure(p_text, r_text, backend)
            category_counts[category] += 1
            if len(category_examples[category]) < self.config.max_examples_per_category:
                category_examples[category].append({
                    "prediction": p_text,
                    "reference": r_text,
                    "backend": backend,
                })

            progress = min((i + 1) / total, 1.0)
            yield (progress, category.value)

        total_failures = sum(category_counts[c] for c in FAILURE_CATEGORIES if c != FailureCategory.UNKNOWN)
        failure_rate = total_failures / total if total > 0 else 0.0

        reports = []
        for cat in FAILURE_CATEGORIES:
            count = category_counts[cat]
            if count == 0 and cat != FailureCategory.UNKNOWN:
                continue
            percentage = count / total if total > 0 else 0.0
            if percentage < self.config.severity_threshold and cat != FailureCategory.UNKNOWN:
                continue
            examples = category_examples[cat] if self.config.include_examples else []
            severity = self._detect_severity(count, total)
            description = self._generate_description(cat)
            suggestion = self._generate_suggestion(cat)
            reports.append(FailureReport(
                category=cat,
                count=count,
                percentage=percentage,
                examples=examples,
                severity=severity,
                description=description,
                suggestion=suggestion,
            ))

        sorted_reports = sorted(reports, key=lambda r: r.count, reverse=True)
        top_categories = [r.category for r in sorted_reports[:5] if r.count > 0]

        elapsed = time.time() - start
        result = AnalysisResult(
            reports=sorted_reports,
            total_samples=total,
            total_failures=total_failures,
            failure_rate=failure_rate,
            top_categories=top_categories,
            elapsed_seconds=elapsed,
        )
        self.last_result = result
        yield (1.0, "DONE")
        return result

    def classify_failure(
        self,
        prediction: str,
        reference: str,
        backend: Optional[str] = None,
    ) -> FailureCategory:
        pred = prediction or ""
        ref = reference or ""
        pred_lines = set(pred.splitlines())
        ref_lines = set(ref.splitlines())

        if backend:
            backend_result = self._classify_backend_error(pred, ref, backend)
            if backend_result is not None:
                return backend_result

        missing_lines = ref_lines - pred_lines
        extra_lines = pred_lines - ref_lines

        if missing_lines:
            dep_keywords = {"depends_on", "dependencies", "dependency", "edge", "from", "->"}
            retry_keywords = {"retry", "retries", "retry_count", "max_retries", "backoff"}
            loop_keywords = {"for", "while", "loop", "foreach", "iterate", "each"}
            approval_keywords = {"approval", "approve", "approver", "human_in_the_loop", "approval_required"}
            terraform_keywords = {"terraform", "resource", "aws_", "google_", "azurerm_", "provider"}
            kubernetes_keywords = {"kubernetes", "apiVersion", "kind", "metadata", "spec", "k8s"}
            langgraph_keywords = {"langgraph", "state_graph", "node", "edge", "conditional_edge"}
            uipath_keywords = {"uipath", "activity", "sequence", "workflow", "invoke", "assign"}

            ref_text_lower = ref.lower()
            pred_text_lower = pred.lower()

            if any(kw in ref_text_lower for kw in retry_keywords) and not any(kw in pred_text_lower for kw in retry_keywords):
                return FailureCategory.WRONG_RETRY

            if any(kw in ref_text_lower for kw in loop_keywords) and not any(kw in pred_text_lower for kw in loop_keywords):
                return FailureCategory.INCORRECT_LOOP

            if any(kw in ref_text_lower for kw in approval_keywords) and not any(kw in pred_text_lower for kw in approval_keywords):
                return FailureCategory.APPROVAL_ERROR

            if any(kw in ref_text_lower for kw in dep_keywords) and not any(kw in pred_text_lower for kw in dep_keywords):
                return FailureCategory.WRONG_DEPENDENCY

            if any(kw in ref_text_lower for kw in terraform_keywords) and any(kw in ref_text_lower for kw in terraform_keywords):
                return FailureCategory.WRONG_TERRAFORM_RESOURCE

            if any(kw in ref_text_lower for kw in kubernetes_keywords) and any(kw in ref_text_lower for kw in kubernetes_keywords):
                return FailureCategory.MISSING_KUBERNETES_FIELD

            if any(kw in ref_text_lower for kw in langgraph_keywords) and any(kw in ref_text_lower for kw in langgraph_keywords):
                return FailureCategory.BROKEN_LANGGRAPH_EDGE

            if any(kw in ref_text_lower for kw in uipath_keywords) and any(kw in ref_text_lower for kw in uipath_keywords):
                return FailureCategory.INCORRECT_UIPATH_ACTIVITY

        try:
            import yaml
            for line in pred.splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and ("{" in stripped or ":" in stripped):
                    try:
                        yaml.safe_load(stripped)
                    except yaml.YAMLError:
                        return FailureCategory.INVALID_YAML
                    except Exception:
                        pass
        except ImportError:
            pass

        bpmn_patterns = {"bpmn", "process", "sequenceflow", "exclusivegateway", "parallelgateway", "startevent", "endevent"}
        ref_bpmn = any(kw in ref.lower() for kw in bpmn_patterns)
        pred_bpmn = any(kw in pred.lower() for kw in bpmn_patterns)
        if ref_bpmn and not pred_bpmn:
            return FailureCategory.INVALID_BPMN

        if ref_lines and extra_lines:
            return FailureCategory.PLANNING_HALLUCINATION

        if pred.replace(" ", "") != ref.replace(" ", "") and len(pred) > 0 and len(ref) > 0:
            return FailureCategory.EXECUTION_MISMATCH

        if ref_lines and missing_lines:
            return FailureCategory.MISSING_NODE

        return FailureCategory.UNKNOWN

    def _classify_backend_error(
        self,
        pred: str,
        ref: str,
        backend: str,
    ) -> Optional[FailureCategory]:
        backend_lower = backend.lower().replace("_", "").replace("-", "")
        pred_lower = pred.lower()
        ref_lower = ref.lower()

        if "terraform" in backend_lower or "cloudslang" in backend_lower:
            tf_refs = {"resource", "provider", "variable", "output", "data"}
            if any(kw in ref_lower for kw in tf_refs) and not all(kw in pred_lower for kw in tf_refs):
                return FailureCategory.WRONG_TERRAFORM_RESOURCE

        if "kubernetes" in backend_lower or "k8s" in backend_lower:
            k8s_refs = {"apiversion", "kind", "metadata", "spec", "deployment", "service", "configmap"}
            if any(kw in ref_lower for kw in k8s_refs) and not all(kw in pred_lower for kw in k8s_refs):
                return FailureCategory.MISSING_KUBERNETES_FIELD

        if "langgraph" in backend_lower:
            lg_refs = {"state", "node", "edge", "graph"}
            if any(kw in ref_lower for kw in lg_refs) and not all(kw in pred_lower for kw in lg_refs):
                return FailureCategory.BROKEN_LANGGRAPH_EDGE

        if "uipath" in backend_lower:
            ui_refs = {"activity", "sequence", "workflow", "invoke", "assign"}
            if any(kw in ref_lower for kw in ui_refs) and not all(kw in pred_lower for kw in ui_refs):
                return FailureCategory.INCORRECT_UIPATH_ACTIVITY

        if "bpmn" in backend_lower or "camunda" in backend_lower:
            bpmn_refs = {"bpmn", "process", "sequenceflow", "exclusivegateway", "startevent"}
            if any(kw in ref_lower for kw in bpmn_refs) and not all(kw in pred_lower for kw in bpmn_refs):
                return FailureCategory.INVALID_BPMN

        if "temporal" in backend_lower:
            temp_refs = {"activity", "workflow", "task", "queue"}
            if any(kw in ref_lower for kw in temp_refs) and not all(kw in pred_lower for kw in temp_refs):
                return FailureCategory.EXECUTION_MISMATCH

        if "planning" in backend_lower or "reasoning" in backend_lower:
            extra_pred_lines = set(pred.splitlines()) - set(ref.splitlines())
            if extra_pred_lines:
                return FailureCategory.PLANNING_HALLUCINATION

        return None

    def _compute_failure_rate(
        self,
        predictions: List[Dict],
        references: List[Dict],
    ) -> float:
        total = min(len(predictions), len(references))
        if total == 0:
            return 0.0
        failures = 0
        for i in range(total):
            p_text = predictions[i].get("prediction", "") if isinstance(predictions[i], dict) else str(predictions[i])
            r_text = references[i].get("reference", "") if isinstance(references[i], dict) else str(references[i])
            cat = self.classify_failure(p_text, r_text)
            if cat != FailureCategory.UNKNOWN:
                failures += 1
        return failures / total

    def _find_examples(
        self,
        predictions: List[Dict],
        references: List[Dict],
        category: FailureCategory,
    ) -> List[Dict]:
        examples = []
        for i in range(min(len(predictions), len(references))):
            if len(examples) >= self.config.max_examples_per_category:
                break
            p_text = predictions[i].get("prediction", "") if isinstance(predictions[i], dict) else str(predictions[i])
            r_text = references[i].get("reference", "") if isinstance(references[i], dict) else str(references[i])
            if self.classify_failure(p_text, r_text) == category:
                examples.append({
                    "prediction": p_text,
                    "reference": r_text,
                    "index": i,
                })
        return examples

    def _generate_description(self, category: FailureCategory) -> str:
        descriptions = {
            FailureCategory.MISSING_NODE: "The prediction is missing one or more nodes that exist in the reference.",
            FailureCategory.WRONG_DEPENDENCY: "Dependency relationships between nodes are incorrect or missing.",
            FailureCategory.WRONG_RETRY: "Retry logic configuration does not match the expected specification.",
            FailureCategory.INCORRECT_LOOP: "Loop constructs are missing, misplaced, or incorrectly parameterized.",
            FailureCategory.APPROVAL_ERROR: "Human approval or review steps are missing from the workflow.",
            FailureCategory.INVALID_YAML: "Generated YAML content fails to parse or is structurally invalid.",
            FailureCategory.INVALID_BPMN: "BPMN process definitions are malformed or missing required elements.",
            FailureCategory.WRONG_TERRAFORM_RESOURCE: "Terraform resources or providers are incorrect or missing.",
            FailureCategory.MISSING_KUBERNETES_FIELD: "Required Kubernetes manifest fields are absent or incorrect.",
            FailureCategory.BROKEN_LANGGRAPH_EDGE: "LangGraph edges or conditional edges are misconfigured.",
            FailureCategory.INCORRECT_UIPATH_ACTIVITY: "UiPath activities are missing, misplaced, or misconfigured.",
            FailureCategory.PLANNING_HALLUCINATION: "The plan includes steps or tasks that do not exist in the reference.",
            FailureCategory.EXECUTION_MISMATCH: "Overall structure or output differs significantly from the reference.",
            FailureCategory.UNKNOWN: "Failure could not be classified into a known category.",
        }
        return descriptions.get(category, "Unknown failure type.")

    def _generate_suggestion(self, category: FailureCategory) -> str:
        suggestions = {
            FailureCategory.MISSING_NODE: "Verify all nodes from the reference are present in the prediction and check for omissions.",
            FailureCategory.WRONG_DEPENDENCY: "Review dependency declarations and ensure edges match the reference exactly.",
            FailureCategory.WRONG_RETRY: "Align retry policy parameters including count, backoff, and timeout values.",
            FailureCategory.INCORRECT_LOOP: "Ensure loop bounds, iterators, and body placement match the expected pattern.",
            FailureCategory.APPROVAL_ERROR: "Add approval activities at the correct position in the workflow sequence.",
            FailureCategory.INVALID_YAML: "Use a YAML linter to identify structural issues and correct indentation.",
            FailureCategory.INVALID_BPMN: "Validate BPMN diagrams against the standard schema and check element placement.",
            FailureCategory.WRONG_TERRAFORM_RESOURCE: "Cross-check resource types, names, and provider configurations against the reference.",
            FailureCategory.MISSING_KUBERNETES_FIELD: "Verify apiVersion, kind, metadata, and spec fields are all present and correct.",
            FailureCategory.BROKEN_LANGGRAPH_EDGE: "Inspect edge definitions, condition mappings, and state transitions.",
            FailureCategory.INCORRECT_UIPATH_ACTIVITY: "Review activity sequence, argument bindings, and activity type selections.",
            FailureCategory.PLANNING_HALLUCINATION: "Constrain the planning scope and ground steps strictly to the reference specification.",
            FailureCategory.EXECUTION_MISMATCH: "Compare the full output against the reference line by line to identify structural drift.",
            FailureCategory.UNKNOWN: "Review the sample manually and consider adding a new failure category if the pattern repeats.",
        }
        return suggestions.get(category, "Review the sample for unexpected patterns.")

    def _detect_severity(self, count: int, total: int) -> str:
        if total == 0:
            return "low"
        ratio = count / total
        if ratio >= 0.25:
            return "critical"
        if ratio >= 0.15:
            return "high"
        if ratio >= 0.08:
            return "medium"
        return "low"

    def save_report(self, result: AnalysisResult, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        content = result.to_markdown()
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def save_report_json(self, result: AnalysisResult, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(result.to_json())
