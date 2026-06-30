import json
import os
import re
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata, Workflow, NodeType
from .reasoning import ReasoningEngine, apply_reasoning_to_record


@dataclass
class ExtractedError:
    """Represents an error or exception extracted from source code or workflow.

    Attributes:
        error_type: Classification of the error (e.g. raise, catch, validation)
        error_message: The error message text
        source_file: Source file where the error was found
        line_number: Line number in the source file
        context: Surrounding code context
        stack_trace: Associated stack trace text
        exception_class: Name of the exception class
        fix_suggestion: Auto-generated fix suggestion
        severity: Severity level (critical, high, medium, low)
        category: Category of the error (exception, stack_trace, validation)
    """
    error_type: str = ""
    error_message: str = ""
    source_file: str = ""
    line_number: int = 0
    context: str = ""
    stack_trace: str = ""
    exception_class: str = ""
    fix_suggestion: str = ""
    severity: str = "medium"
    category: str = ""

    @property
    def signature(self) -> str:
        """Return a unique signature for this error based on type and message."""
        return f"{self.error_type}:{self.error_message[:100]}"


EXCEPTION_PATTERNS = [
    (r"(?:raise|throw)\s+(?:\w+\s*=\s*)?(\w+(?:Error|Exception|Fault|Failure))\s*\(([^)]*)\)", "raise"),
    (r"(?:except|catch)\s+(\w+(?:Error|Exception|Fault|Failure))(?:\s+as\s+\w+)?\s*:", "catch"),
    (r"(?:ValueError|TypeError|KeyError|IndexError|AttributeError|ImportError|RuntimeError|IOError|OSError|FileNotFoundError|PermissionError|TimeoutError|ConnectionError|HTTPError|AuthenticationError|ValidationError|NotFoundError|ConfigError|SyntaxError|NameError|ZeroDivisionError|StopIteration|AssertionError)", "standard_exception"),
]

STACK_TRACE_PATTERNS = [
    (r"Traceback\s*\(most\s*recent\s*call\s*last\)", "python_trace"),
    (r"at\s+[\w.]+\([\w.\s<>/]+\)", "java_trace"),
    (r"\s+at\s+[\w.]+\.[\w<>]+\([\w./]+:\d+\)", "java_stack_frame"),
    (r"Error:\s+.+", "error_line"),
    (r"FAILED|FAILURE|ERROR|CRITICAL|FATAL", "error_keyword"),
]

LOGGING_PATTERNS = [
    (r"logger\.(?:error|exception|warning|critical|fatal)\s*\([^)]*\)", "logging_call"),
    (r"print\s*\([^)]*error[^)]*\)", "print_error"),
    (r"logging\.(?:error|exception|warning|critical|fatal)\s*\([^)]*\)", "logging_module"),
    (r"console\.(?:error|warn|log)\s*\([^)]*\)", "console_error"),
]

VALIDATION_PATTERNS = [
    (r"(?:validate|check|assert|verify|ensure|require|must\s+be|should\s+be|expected)\s*\(", "validation_call"),
    (r"(?:not\s+None|is\s+None|is\s+not|!=|==)\s*(?:None|null|undefined)", "null_check"),
    (r"(?:len|length|size|count|\.empty|\.exists|\.is_file|\.is_dir|\.exists\s*\()|\.is_valid\s*\(", "state_check"),
    (r"(?:schema|pattern|format|regex|matches|startswith|endswith|contains|in\s+\[)", "format_validation"),
    (r"(?:raise|throw)\s+\w*(?:Validation|Invalid|Bad|Malformed|Illegal)", "validation_raise"),
]


@dataclass
class ExtractedLog:
    """Represents a log statement extracted from source code.

    Attributes:
        level: Log level (e.g. error, warning, critical)
        message: The log message content
        source_file: Source file where the log was found
        line_number: Line number in the source file
    """
    level: str = ""
    message: str = ""
    source_file: str = ""
    line_number: int = 0


@dataclass
class RepairAction:
    """Represents a suggested repair action for a detected error.

    Attributes:
        error_type: Type of error being repaired
        detection_method: How the error was detected
        fix_description: Description of the fix
        code_before: Code snippet before the fix
        code_after: Code snippet after the fix
        confidence: Confidence score for the repair suggestion
    """
    error_type: str = ""
    detection_method: str = ""
    fix_description: str = ""
    code_before: str = ""
    code_after: str = ""
    confidence: float = 0.7


class ErrorExtractor:
    """Extracts error patterns, exception handling, logging, and validation from source code.

    Uses regex patterns to detect exceptions, stack traces, logging calls,
    and validation logic. Generates SFT records for root cause analysis,
    bug fix, repair, failure prediction, and next-best-action tasks.
    """

    def __init__(self, max_errors: int = 100):
        """Initialize the error extractor.

        Args:
            max_errors: Maximum number of errors to extract
        """
        self.max_errors = max_errors
        self.reasoning = ReasoningEngine()

    def extract_from_file(self, file_path: str, content: str) -> Iterator[ExtractedError]:
        """Extract errors and stack traces from a single file's content.

        Args:
            file_path: Path to the source file (for reference)
            content: File content to scan

        Yields:
            ExtractedError instances for each error pattern found
        """
        lines = content.split("\n")
        for i, line in enumerate(lines):
            for pattern, etype in EXCEPTION_PATTERNS:
                match = re.search(pattern, line)
                if match:
                    error = ExtractedError(
                        error_type=etype,
                        error_message=match.group(0)[:200],
                        source_file=file_path,
                        line_number=i + 1,
                        context="\n".join(lines[max(0, i - 2):i + 3]),
                        exception_class=match.group(1) if match.lastindex and match.lastindex >= 1 else "",
                        category="exception",
                        severity=self._classify_severity(match.group(0)),
                    )
                    error.fix_suggestion = self._generate_fix(error)
                    yield error

        for i, line in enumerate(lines):
            for pattern, etype in STACK_TRACE_PATTERNS:
                if re.search(pattern, line):
                    yield ExtractedError(
                        error_type="stack_trace",
                        error_message=line.strip()[:200],
                        source_file=file_path,
                        line_number=i + 1,
                        context="\n".join(lines[max(0, i - 2):i + 3]),
                        category="stack_trace",
                        severity="medium",
                    )
                    break

    def extract_logging(self, content: str, file_path: str) -> Iterator[ExtractedLog]:
        """Extract logging statements from file content.

        Args:
            content: File content to scan
            file_path: Path to the source file

        Yields:
            ExtractedLog instances for each logging call found
        """
        for i, line in enumerate(content.split("\n")):
            for pattern, ltype in LOGGING_PATTERNS:
                if re.search(pattern, line):
                    yield ExtractedLog(
                        level=ltype,
                        message=line.strip()[:200],
                        source_file=file_path,
                        line_number=i + 1,
                    )
                    break

    def extract_validation(self, file_path: str, content: str) -> Iterator[ExtractedError]:
        """Extract validation patterns from file content.

        Args:
            file_path: Path to the source file
            content: File content to scan

        Yields:
            ExtractedError instances for each validation pattern found
        """
        for i, line in enumerate(content.split("\n")):
            for pattern, vtype in VALIDATION_PATTERNS:
                if re.search(pattern, line):
                    yield ExtractedError(
                        error_type="validation",
                        error_message=line.strip()[:200],
                        source_file=file_path,
                        line_number=i + 1,
                        context="\n".join(content.split("\n")[max(0, i - 2):i + 3]),
                        category="validation",
                        severity="medium",
                        fix_suggestion=self._generate_validation_fix(vtype),
                    )
                    break

    def extract_from_workflow(self, workflow: Workflow) -> Iterator[ExtractedError]:
        """Extract error handling patterns from a workflow definition.

        Inspects nodes for catch_errors configurations.

        Args:
            workflow: The workflow to analyze

        Yields:
            ExtractedError instances for each error handling pattern found
        """
        for nid, node in workflow.nodes.items():
            if node.node_type in (NodeType.API, NodeType.TASK, NodeType.SCRIPT):
                if node.catch_errors:
                    yield ExtractedError(
                        error_type="caught_exception",
                        error_message=f"Handling: {', '.join(node.catch_errors)}",
                        context=f"Node: {node.name} ({nid})",
                        category="workflow_error_handling",
                        severity="low",
                        fix_suggestion=f"Review error handlers for {node.name}",
                    )

    def extract_from_repository(self, files: List[str], repo_path: str, workflow: Optional[Workflow] = None) -> Iterator[ExtractedError]:
        """Extract errors from repository files and an optional workflow.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository
            workflow: Optional workflow to extract errors from

        Yields:
            ExtractedError instances from all sources
        """
        count = 0
        code_files = [f for f in files if f.endswith((".py", ".js", ".ts", ".go", ".java", ".sh", ".yaml", ".yml"))]
        for fp in code_files[:100]:
            if count >= self.max_errors:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            rel_path = os.path.relpath(fp, repo_path)
            for error in self.extract_from_file(rel_path, content):
                if count >= self.max_errors:
                    break
                yield error
                count += 1

        if workflow:
            for error in self.extract_from_workflow(workflow):
                if count >= self.max_errors:
                    break
                yield error
                count += 1

    def generate_sft_records(self, errors: List[ExtractedError], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from extracted errors.

        Produces records for error_root_cause_analysis, error_bug_fix,
        error_repair, error_failure_prediction, and error_next_best_action tasks.

        Args:
            errors: List of extracted errors to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each error and task type
        """
        seen: Set[str] = set()
        for error in errors:
            trace = self.reasoning.generate_error_reasoning(error.error_type, error.error_message, {"category": error.category})

            yield self._make_record(
                task="error_root_cause_analysis",
                instruction=f"Perform root cause analysis for the following error: {error.error_type}",
                input_text=json.dumps({"error_type": error.error_type, "error_message": error.error_message[:500], "context": error.context[:1000], "category": error.category}, indent=2),
                output_text=self._build_root_cause(error),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="error_bug_fix",
                instruction=f"Fix the following error/bug in the code.",
                input_text=json.dumps({"error": error.error_message[:500], "context": error.context[:1000]}, indent=2),
                output_text=self._build_fix(error),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="error_repair",
                instruction=f"Repair the code that produces this error: {error.error_type}",
                input_text=json.dumps({"error_type": error.error_type, "error_message": error.error_message[:500], "line": error.line_number, "context": error.context[:1000]}, indent=2),
                output_text=self._build_repair(error),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="error_failure_prediction",
                instruction=f"Predict potential failures that could occur from this error pattern.",
                input_text=json.dumps({"error_type": error.error_type, "context": error.context[:500]}, indent=2),
                output_text=self._build_failure_prediction(error),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            if error.fix_suggestion:
                yield self._make_record(
                    task="error_next_best_action",
                    instruction=f"Given this error, what is the next best action to take?",
                    input_text=json.dumps({"error": error.error_message[:300], "severity": error.severity}, indent=2),
                    output_text=self._build_next_action(error),
                    technology=technology,
                    trace=trace,
                    seen=seen,
                )

    def _make_record(self, task: str, instruction: str, input_text: str, output_text: str, technology: str, trace, seen: Optional[Set[str]] = None) -> Optional[SFTRecord]:
        output_key = output_text[:100]
        if seen is not None:
            if output_key in seen:
                return None
            seen.add(output_key)

        record = SFTRecord(
            id=str(uuid4()),
            task=task,
            difficulty="ADVANCED",
            domain=technology or "general",
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata=SFTMetadata(
                backend=technology or "error",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_error",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "error")

    def _classify_severity(self, text: str) -> str:
        critical = ["FATAL", "CRITICAL", "SHUTDOWN", "DATA_LOSS", "SECURITY"]
        high = ["ERROR", "FAILURE", "TIMEOUT", "OUT_OF_MEMORY"]
        for c in critical:
            if c.lower() in text.lower():
                return "critical"
        for h in high:
            if h.lower() in text.lower():
                return "high"
        return "medium"

    def _generate_fix(self, error: ExtractedError) -> str:
        class_lower = (error.exception_class or error.error_message).lower()
        fixes = {
            "valueerror": "Validate input before use. Add type checking.",
            "typeerror": "Check variable types. Ensure operations match operand types.",
            "keyerror": "Use .get() with default. Check key existence before access.",
            "indexerror": "Check list bounds. Use safe indexing with guards.",
            "attributeerror": "Verify object has the attribute. Check for None before access.",
            "importerror": "Install required package. Check import path and dependencies.",
            "filenotfound": "Verify file path. Check permissions. Create directory if needed.",
            "timeout": "Increase timeout value. Check network connectivity. Implement retry.",
            "connectionerror": "Check network. Verify service is running. Implement retry.",
            "authentication": "Verify credentials. Refresh tokens. Check permissions.",
            "validation": "Fix input format. Check required fields. Validate data types.",
        }
        for key, fix in fixes.items():
            if key in class_lower:
                return fix
        return "Review error context and implement appropriate error handling."

    def _generate_validation_fix(self, validation_type: str) -> str:
        fixes = {
            "validation_call": "Add proper validation logic with clear error messages",
            "null_check": "Handle null/None values with appropriate defaults or error handling",
            "state_check": "Add proper state validation before proceeding",
            "format_validation": "Use appropriate validation libraries and schemas",
            "validation_raise": "Ensure validation exceptions provide actionable information",
        }
        return fixes.get(validation_type, "Add or improve validation logic")

    def _build_root_cause(self, error: ExtractedError) -> str:
        lines = [f"# Root Cause Analysis"]
        lines.append(f"Error Type: {error.error_type}")
        lines.append(f"Category: {error.category}")
        lines.append(f"Severity: {error.severity}")
        lines.append(f"Message: {error.error_message[:200]}")
        lines.append(f"\n## Root Cause")
        lines.append(self._generate_fix(error))
        lines.append(f"\n## Impact")
        lines.append(f"- Source: {error.source_file}:{error.line_number}" if error.line_number else "")
        lines.append(f"- May affect related operations")
        lines.append(f"\n## Recommended Actions")
        lines.append("1. Implement proper error handling")
        lines.append("2. Add monitoring and alerting")
        lines.append("3. Consider retry logic for transient failures")
        return "\n".join(lines)

    def _build_fix(self, error: ExtractedError) -> str:
        lines = [f"# Bug Fix"]
        lines.append(f"Issue: {error.error_message[:200]}")
        lines.append(f"\n## Fix")
        lines.append(self._generate_fix(error))
        lines.append(f"\n## Code")
        lines.append("def fixed_function():")
        lines.append("    try:")
        lines.append("        # Original logic with fixes")
        lines.append("        result = perform_operation()")
        lines.append("        return result")
        lines.append("    except Exception as e:")
        lines.append(f"        logger.error(f'Operation failed: {{e}}')")
        lines.append("        raise")
        return "\n".join(lines)

    def _build_repair(self, error: ExtractedError) -> str:
        lines = [f"# Repair Instructions"]
        lines.append(f"Error: {error.error_type}")
        lines.append(f"Location: {error.source_file}:{error.line_number}")
        lines.append(f"\n## Steps")
        lines.append(f"1. {self._generate_fix(error)}")
        lines.append("2. Add error logging")
        lines.append("3. Implement retry if transient")
        lines.append("4. Add monitoring")
        lines.append(f"\n## Expected Outcome")
        lines.append("Error is properly handled without system impact")
        return "\n".join(lines)

    def _build_failure_prediction(self, error: ExtractedError) -> str:
        lines = [f"# Failure Prediction"]
        lines.append(f"Based on: {error.error_type}")
        lines.append(f"\n## Predicted Failures")
        lines.append("1. Cascading failures to dependent systems")
        lines.append("2. Data inconsistency if no rollback")
        lines.append("3. SLA violations if response time exceeds limits")
        lines.append("4. Resource exhaustion if leaks are not handled")
        lines.append(f"\n## Prevention")
        lines.append("1. Add circuit breakers")
        lines.append("2. Implement graceful degradation")
        lines.append("3. Set up monitoring alerts")
        return "\n".join(lines)

    def _build_next_action(self, error: ExtractedError) -> str:
        actions = {
            "critical": "Immediate incident response. Escalate to on-call engineer. Mitigate impact.",
            "high": "Create priority bug. Assign to team. Implement fix within SLA.",
            "medium": "Add to backlog. Fix in next sprint. Monitor frequency.",
            "low": "Log for future reference. Fix when in area.",
        }
        action = actions.get(error.severity, "Review and address based on priority.")
        lines = [f"# Next Best Action"]
        lines.append(f"Severity: {error.severity}")
        lines.append(f"Action: {action}")
        return "\n".join(lines)

    def generate_repair_records(self, errors: List[ExtractedError], technology: str = "") -> Iterator[SFTRecord]:
        """Generate repair-focused SFT records from extracted errors.

        Delegates to generate_sft_records.

        Args:
            errors: List of extracted errors to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each error repair task
        """
        yield from self.generate_sft_records(errors, technology)
