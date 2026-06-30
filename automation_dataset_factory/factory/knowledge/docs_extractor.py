import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata
from .reasoning import ReasoningEngine, apply_reasoning_to_record


@dataclass
class DocSection:
    """Represents a section of documentation extracted from a file.

    Attributes:
        title: Title or heading of the section
        content: Text content of the section
        source_file: Source file path
        section_type: Type of section (e.g. text, code_example, python_comment)
        language: Programming language if the section contains code
        code_blocks: List of code block strings found in the section
        headers: List of markdown headers found in the section
        links: List of markdown link references
    """
    title: str = ""
    content: str = ""
    source_file: str = ""
    section_type: str = "text"
    language: str = ""
    code_blocks: List[str] = field(default_factory=list)
    headers: List[str] = field(default_factory=list)
    links: List[str] = field(default_factory=list)


DOC_TASK_TEMPLATES = {
    "qa": {
        "instruction": "Answer the following question based on the provided documentation.",
        "task": "doc_question_answering",
    },
    "summarization": {
        "instruction": "Summarize the following documentation section.",
        "task": "doc_summarization",
    },
    "how_to": {
        "instruction": "Generate step-by-step instructions based on the following documentation.",
        "task": "doc_how_to",
    },
    "planning": {
        "instruction": "Create a workflow plan from the following documentation.",
        "task": "doc_planning",
    },
    "knowledge_completion": {
        "instruction": "Complete the missing knowledge in the following documentation.",
        "task": "doc_knowledge_completion",
    },
}


class KnowledgeDocExtractor:
    """Extracts documentation sections, code comments, and examples from repository files.

    Processes markdown, reStructuredText, and plain text documentation files
    as well as code comments from multiple languages. Generates SFT records
    for QA, summarization, how-to, planning, and knowledge completion tasks.
    """

    def __init__(self, max_sections: int = 100):
        """Initialize the documentation extractor.

        Args:
            max_sections: Maximum number of documentation sections to extract
        """
        self.max_sections = max_sections
        self.reasoning = ReasoningEngine()

    def extract_from_repository(self, files: List[str], repo_path: str) -> Iterator[DocSection]:
        """Extract documentation sections from documentation files.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository

        Yields:
            DocSection instances for each documentation section found
        """
        count = 0
        doc_files = [f for f in files if self._is_doc_file(f)]

        for fp in doc_files:
            if count >= self.max_sections:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            rel = os.path.relpath(fp, repo_path)
            sections = self._split_into_sections(content, rel)
            for section in sections:
                if count >= self.max_sections:
                    break
                yield section
                count += 1

    def extract_code_comments(self, files: List[str], repo_path: str) -> Iterator[DocSection]:
        """Extract code comments from source files as documentation sections.

        Handles Python, C-style, SQL, and HTML comment formats.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository

        Yields:
            DocSection instances for each substantive comment found
        """
        count = 0
        code_patterns = [
            (r'#\s*(.*?)$', "python_comment"),
            (r'//\s*(.*?)$', "c_comment"),
            (r'/\*{1,2}\s*([\s\S]*?)\*/', "multiline_comment"),
            (r'"""\s*([\s\S]*?)"""', "python_docstring"),
            (r"'''\s*([\s\S]*?)'''", "python_docstring_single"),
            (r'--\s*(.*?)$', "sql_comment"),
            (r'<!--\s*([\s\S]*?)-->', "html_comment"),
        ]

        code_files = [f for f in files if f.endswith((".py", ".js", ".ts", ".go", ".java", ".sh", ".rb", ".rs", ".c", ".cpp", ".h", ".hpp", ".sql"))]
        for fp in code_files[:50]:
            if count >= self.max_sections:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            rel = os.path.relpath(fp, repo_path)
            for pattern, ctype in code_patterns:
                for match in re.finditer(pattern, content, re.MULTILINE):
                    if count >= self.max_sections:
                        break
                    text = match.group(1).strip() if match.lastindex else match.group(0).strip()
                    if len(text) > 20:
                        yield DocSection(
                            title=f"Comment in {os.path.basename(fp)}",
                            content=text,
                            source_file=rel,
                            section_type=ctype,
                        )
                        count += 1

    def extract_examples_from_docs(self, files: List[str], repo_path: str) -> Iterator[DocSection]:
        """Extract code examples embedded within documentation files.

        Identifies fenced code blocks in markdown, RST, and text files.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository

        Yields:
            DocSection instances for each code example found
        """
        count = 0
        doc_files = [f for f in files if self._is_doc_file(f)]
        for fp in doc_files:
            if count >= self.max_sections // 2:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            code_blocks = re.findall(r"```(\w*)\n(.*?)```", content, re.DOTALL)
            for lang, code in code_blocks:
                if count >= self.max_sections // 2:
                    break
                code = code.strip()
                if len(code) > 30:
                    rel = os.path.relpath(fp, repo_path)
                    yield DocSection(
                        title=f"Example in {os.path.basename(fp)}",
                        content=code[:3000],
                        source_file=rel,
                        section_type="code_example",
                        language=lang,
                        code_blocks=[code],
                    )
                    count += 1

    def generate_sft_records(self, sections: List[DocSection], technology: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from documentation sections.

        Produces records for doc_question_answering, doc_summarization,
        doc_how_to, doc_knowledge_completion, and doc_planning tasks.

        Args:
            sections: List of documentation sections to process
            technology: Technology label for the generated records

        Yields:
            SFTRecord instances for each section and task type
        """
        seen: Set[str] = set()
        for section in sections:
            trace = self.reasoning.generate_doc_reasoning(section.section_type, section.content)

            yield self._make_record(
                task="doc_question_answering",
                instruction=f"{DOC_TASK_TEMPLATES['qa']['instruction']} Based on: {section.title}",
                input_text=section.content[:3000],
                output_text=self._build_qa(section),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="doc_summarization",
                instruction=f"{DOC_TASK_TEMPLATES['summarization']['instruction']} Title: {section.title}",
                input_text=section.content[:3000],
                output_text=self._build_summary(section),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            yield self._make_record(
                task="doc_how_to",
                instruction=f"Generate step-by-step how-to instructions from: {section.title}",
                input_text=section.content[:3000],
                output_text=self._build_how_to(section),
                technology=technology,
                trace=trace,
                seen=seen,
            )

            if len(section.content) > 500:
                yield self._make_record(
                    task="doc_knowledge_completion",
                    instruction=f"Given the following documentation, fill in the missing details.",
                    input_text=section.content[:2000],
                    output_text=self._build_knowledge_completion(section),
                    technology=technology,
                    trace=trace,
                    seen=seen,
                )

            if section.code_blocks:
                yield self._make_record(
                    task="doc_planning",
                    instruction=f"Create a workflow plan based on the examples in: {section.title}",
                    input_text=section.content[:3000],
                    output_text=self._build_plan_from_examples(section),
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
                backend=technology or "documentation",
                task_family=task,
                domains=[technology] if technology else [],
                strategy="knowledge_docs",
            ),
        )
        return apply_reasoning_to_record(record, self.reasoning, trace, "docs")

    def _is_doc_file(self, file_path: str) -> bool:
        name = os.path.basename(file_path).lower()
        if name in ("readme.md", "readme.rst", "readme.txt", "readme", "index.md", "index.rst", "contributing.md", "changelog.md"):
            return True
        ext = os.path.splitext(name)[1]
        if ext in (".md", ".rst", ".txt"):
            path_lower = file_path.lower()
            if any(kw in path_lower for kw in ["doc", "guide", "tutorial", "manual", "help", "wiki", "example", "sample", "howto", "faq"]):
                return True
        return False

    def _split_into_sections(self, content: str, source_file: str) -> List[DocSection]:
        sections = []
        parts = re.split(r'^(#{1,6}\s+.*)$', content, flags=re.MULTILINE)

        current_header = "Introduction"
        current_content = []

        for part in parts:
            part = part.strip()
            if not part:
                continue
            if re.match(r'^#{1,6}\s+', part):
                if current_content:
                    content_text = "\n".join(current_content)
                    sections.append(self._make_section(current_header, content_text, source_file))
                current_header = re.sub(r'^#+\s+', '', part)
                current_content = []
            else:
                current_content.append(part)

        if current_content:
            content_text = "\n".join(current_content)
            sections.append(self._make_section(current_header, content_text, source_file))

        if not sections:
            sections.append(self._make_section("Document", content[:5000], source_file))

        return sections

    def _make_section(self, title: str, content: str, source_file: str) -> DocSection:
        code_blocks = re.findall(r"```(\w*)\n(.*?)```", content, re.DOTALL)
        codes = [c.strip() for _, c in code_blocks if c.strip()]
        headers = re.findall(r"^#{1,6}\s+(.+)$", content, re.MULTILINE)
        links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", content)

        return DocSection(
            title=title,
            content=content[:5000],
            source_file=source_file,
            code_blocks=codes,
            headers=headers,
            links=[f"[{t}]({u})" for t, u in links],
        )

    def _build_qa(self, section: DocSection) -> str:
        lines = [f"Q: What is described in the '{section.title}' section?"]
        lines.append(f"A: This section covers {section.title.lower()} with {len(section.content)} characters.")
        content_preview = section.content[:200].replace("\n", " ")
        if content_preview:
            lines.append(f"Key points: {content_preview}")
        return "\n".join(lines[:5])

    def _build_summary(self, section: DocSection) -> str:
        lines = [f"# Summary: {section.title}"]
        content = section.content[:500].replace("\n", " ")
        lines.append(content[:300])
        if section.code_blocks:
            lines.append(f"\nContains {len(section.code_blocks)} code examples")
        if section.links:
            lines.append(f"References: {len(section.links)} links")
        return "\n".join(lines)

    def _build_how_to(self, section: DocSection) -> str:
        lines = [f"# How to: {section.title}"]
        content = section.content
        steps = re.split(r'\n\s*(?:\d+\.|[-*])\s+', content)
        steps = [s.strip() for s in steps if s.strip() and len(s) > 20]
        if not steps:
            sentences = re.split(r'[.!?]\s+', content)
            steps = [s.strip() for s in sentences if s.strip() and len(s) > 30]
        for i, step in enumerate(steps[:8]):
            lines.append(f"  {i+1}. {step[:150]}")
        if len(steps) > 8:
            lines.append(f"  ... and {len(steps) - 8} more steps")
        return "\n".join(lines)

    def _build_knowledge_completion(self, section: DocSection) -> str:
        lines = [f"# Knowledge Completion: {section.title}"]
        sentences = [s.strip() for s in re.split(r'[.!?\n]', section.content) if s.strip() and len(s) > 40]
        for s in sentences[:5]:
            words = s.split()
            if len(words) > 5:
                missing_idx = len(words) // 2
                words[missing_idx] = "______"
                lines.append(" ".join(words))
        return "\n".join(lines)

    def _build_plan_from_examples(self, section: DocSection) -> str:
        lines = ["Workflow Plan:"]
        for i, code in enumerate(section.code_blocks[:5]):
            lines.append(f"  {i+1}. Execute example using {section.language or 'default'} language")
            lines.append(f"     Code: {code[:100]}...")
        return "\n".join(lines)
