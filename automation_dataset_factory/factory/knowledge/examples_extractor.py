import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata
from .reasoning import ReasoningEngine, apply_reasoning_to_record


@dataclass
class RunnableExample:
    """Represents a runnable code example extracted from a repository.

    Attributes:
        title: Title of the example
        code: Source code content
        language: Programming language of the example
        description: Human-readable description
        source_file: Source file path
        inputs: Expected input parameters
        outputs: Expected output values
        dependencies: List of library/package dependencies
        setup_steps: Steps required to set up the example
        expected_result: Description of the expected result
    """
    title: str = ""
    code: str = ""
    language: str = ""
    description: str = ""
    source_file: str = ""
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    setup_steps: List[str] = field(default_factory=list)
    expected_result: str = ""


EXAMPLE_PATTERNS = [
    (r"```(\w*)\n(.*?)```", "markdown_code_block"),
    (r'"""\s*Example:?\s*\n(.*?)"""', "python_docstring_example"),
    (r"# Example:?\s*\n(.*?)(?:\n\S|$)", "comment_example"),
    (r"@example\b", "docstring_tag"),
    (r"def\s+test_\w+.*?\n(.*?)(?=\n\s*def|\n\s*class|\Z)", "test_function"),
    (r"(?:example|sample|demo|tutorial)_\w+\.\w+", "example_file"),
    (r"if\s+__name__\s*==\s*['\"]__main__['\"]\s*:\n(.*?)(?=\n\S|\Z)", "main_block"),
]


class ExamplesExtractor:
    """Extracts runnable code examples from repository files and documentation.

    Scans example directories, test files, and embedded code blocks in docs.
    Generates SFT records for explanation, modification, code completion,
    backend translation, optimization, and security review tasks.
    """

    def __init__(self, max_examples: int = 50):
        """Initialize the examples extractor.

        Args:
            max_examples: Maximum number of examples to extract
        """
        self.max_examples = max_examples
        self.reasoning = ReasoningEngine()

    def extract_from_repository(self, files: List[str], repo_path: str) -> Iterator[RunnableExample]:
        """Extract runnable examples from repository files.

        Looks in standard example directories and standalone code files.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository

        Yields:
            RunnableExample instances for each code file found
        """
        count = 0
        examples_dirs = ["examples", "example", "samples", "sample", "demo", "tutorial", "tests"]
        example_files = []

        for fp in files:
            rel = os.path.relpath(fp, repo_path)
            parts = rel.replace("\\", "/").split("/")
            if any(d in parts for d in examples_dirs):
                example_files.append(fp)
            elif fp.endswith((".py", ".js", ".ts", ".go", ".sh", ".yaml", ".yml", ".json")):
                example_files.append(fp)

        example_files = example_files[:self.max_examples * 2]

        for fp in example_files:
            if count >= self.max_examples:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            rel = os.path.relpath(fp, repo_path)
            ext = os.path.splitext(fp)[1]
            lang_map = {".py": "python", ".js": "javascript", ".ts": "typescript", ".go": "go", ".sh": "bash", ".yaml": "yaml", ".yml": "yaml", ".json": "json"}
            lang = lang_map.get(ext, "")

            if len(content) < 2000 and len(content) > 30:
                yield RunnableExample(
                    title=f"Example from {os.path.basename(fp)}",
                    code=content[:5000],
                    language=lang,
                    source_file=rel,
                )
                count += 1

    def extract_from_docs(self, files: List[str], repo_path: str) -> Iterator[RunnableExample]:
        count = 0
        doc_files = [f for f in files if f.endswith((".md", ".rst", ".txt"))]
        for fp in doc_files:
            if count >= self.max_examples:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            for pattern, etype in EXAMPLE_PATTERNS:
                if count >= self.max_examples:
                    break
                for match in re.finditer(pattern, content, re.DOTALL):
                    if count >= self.max_examples:
                        break
                    code = match.group(1).strip() if match.lastindex else match.group(0).strip()
                    if len(code) > 50:
                        rel = os.path.relpath(fp, repo_path)
                        yield RunnableExample(
                            title=f"Example from {os.path.basename(fp)} ({etype})",
                            code=code[:5000],
                            language=self._guess_language(code, etype),
                            source_file=rel,
                            description=f"Extracted via {etype}",
                        )
                        count += 1

    def generate_sft_records(self, examples: List[RunnableExample], technology: str = "") -> Iterator[SFTRecord]:
        seen: Set[str] = set()

        for example in examples:
            trace = self.reasoning.generate_example_reasoning(example.language, example.code)

            yield self._make_record(
                task="example_explain",
                instruction=f"Explain what the following {example.language} code example does.",
                input_text=example.code[:3000],
                output_text=self._build_explanation(example),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="example_modify",
                instruction=f"Modify the following {example.language} example to handle errors properly.",
                input_text=example.code[:3000],
                output_text=self._build_modification(example),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="example_code_completion",
                instruction=f"Complete the missing parts in the following {example.language} code.",
                input_text=self._build_incomplete(example.code),
                output_text=example.code[:2000],
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="example_backend_translate",
                instruction=f"Translate the following {example.language} example to a workflow automation format.",
                input_text=example.code[:3000],
                output_text=self._build_translation(example),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="example_optimization",
                instruction=f"Optimize the following {example.language} code example for better performance.",
                input_text=example.code[:3000],
                output_text=self._build_optimization(example),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="example_security_review",
                instruction=f"Review the following code example for security issues.",
                input_text=example.code[:3000],
                output_text=self._build_security_review(example),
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
            difficulty="INTERMEDIATE",
            domain=technology or "general",
            instruction=instruction,
            input=input_text,
            output=output_text,
            metadata=SFTMetadata(
                backend=technology or "example",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_examples",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "example")

    def _guess_language(self, code: str, etype: str) -> str:
        if etype == "test_function":
            return "python"
        if etype == "main_block":
            return "python"
        if code.strip().startswith("import") or code.strip().startswith("from"):
            return "python"
        if code.strip().startswith("def ") or code.strip().startswith("class "):
            return "python"
        if code.strip().startswith("//") or code.strip().startswith("const ") or code.strip().startswith("function "):
            return "javascript"
        if code.strip().startswith("package ") or code.strip().startswith("func "):
            return "go"
        if code.strip().startswith("#!/"):
            return "bash"
        if code.strip().startswith("{") or code.strip().startswith("{"):
            return "json"
        return "text"

    def _build_explanation(self, example: RunnableExample) -> str:
        lines = [f"# Code Example Explanation"]
        lines.append(f"Language: {example.language}")
        lines.append(f"Source: {example.source_file}")
        lines.append(f"\n## Overview")
        lines.append(f"This {example.language} code example from {os.path.basename(example.source_file)} demonstrates automation functionality.")
        code_lines = example.code.split("\n")
        lines.append(f"It contains {len(code_lines)} lines of code.")
        lines.append(f"\n## Key Elements")
        for i, line in enumerate(code_lines[:10]):
            stripped = line.strip()
            if stripped and not stripped.startswith(("#", "//", "/*", "*", "*/", "--")):
                lines.append(f"- Line {i+1}: {stripped[:80]}")
        return "\n".join(lines)

    def _build_modification(self, example: RunnableExample) -> str:
        lines = ["# Modified with Error Handling"]
        lines.append(example.code)
        lines.append("\n# --- Error handling additions ---")
        lines.append("try:")
        for line in example.code.split("\n"):
            lines.append(f"    {line}")
        lines.append("except Exception as e:")
        lines.append("    logger.error(f'Example failed: {e}')")
        lines.append("    raise")
        return "\n".join(lines)

    def _build_incomplete(self, code: str) -> str:
        lines = code.split("\n")
        if len(lines) > 3:
            mid = len(lines) // 2
            lines.insert(mid, "# TODO: complete this section")
            lines.insert(mid + 1, "# <missing implementation>")
        return "\n".join(lines)

    def _build_translation(self, example: RunnableExample) -> str:
        lines = [f"# Workflow Translation of {example.language} Example"]
        lines.append(f"Source: {example.source_file}")
        lines.append(f"\nThe following workflow definition replicates the logic of the original example:")
        lines.append("workflow:")
        lines.append("  name: translated_example")
        lines.append("  steps:")
        for i, line in enumerate(example.code.split("\n")[:8]):
            if line.strip():
                lines.append(f"    - step_{i+1}: {line.strip()[:60]}")
        return "\n".join(lines)

    def _build_optimization(self, example: RunnableExample) -> str:
        lines = [f"# Optimization of {example.language} Example"]
        lines.append("Optimization recommendations:")
        suggestions = []
        code = example.code
        if "for " in code and "range" in code:
            suggestions.append("Use list comprehension instead of loops")
        if "try:" in code:
            suggestions.append("Narrow exception scope - catch specific exceptions")
        if "open(" in code:
            suggestions.append("Use context managers (with statement)")
        if "sleep(" in code:
            suggestions.append("Replace sleep with async or callback patterns")
        if "print(" in code:
            suggestions.append("Replace print with proper logging")
        if "requests." in code:
            suggestions.append("Use session objects for connection reuse")
        if "except:" in code:
            suggestions.append("Avoid bare except - catch specific exceptions")
        if len(code.split("\n")) > 50:
            suggestions.append("Break long function into smaller units")
        if not suggestions:
            suggestions.append("Code appears well-optimized")
        for s in suggestions:
            lines.append(f"- {s}")
        return "\n".join(lines)

    def _build_security_review(self, example: RunnableExample) -> str:
        lines = [f"# Security Review of {example.language} Example"]
        issues = []
        code = example.code.lower()
        if "password" in code or "secret" in code or "token" in code or "api_key" in code:
            issues.append("CRITICAL: Hardcoded secrets detected. Use environment variables or secrets manager.")
        if "eval(" in code or "exec(" in code:
            issues.append("CRITICAL: Dynamic code execution detected. Avoid eval/exec with untrusted input.")
        if "subprocess" in code or "os.system" in code or "shell=True" in code:
            issues.append("HIGH: Shell command execution. Validate all inputs and avoid shell=True.")
        if "pickle.load" in code or "yaml.load" in code:
            issues.append("HIGH: Unsafe deserialization. Use safe_load instead.")
        if "input(" in code:
            issues.append("MEDIUM: User input without validation. Sanitize all inputs.")
        if "sql" in code and "execute" in code:
            issues.append("MEDIUM: Potential SQL injection. Use parameterized queries.")
        if "open(" in code and "r" in code:
            issues.append("LOW: File operations. Validate file paths to prevent path traversal.")
        if not issues:
            issues.append("No significant security issues detected.")
        for issue in issues:
            lines.append(f"- {issue}")
        return "\n".join(lines)
