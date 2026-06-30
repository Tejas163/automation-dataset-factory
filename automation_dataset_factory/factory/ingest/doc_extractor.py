import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional
from uuid import uuid4

from ..ir.models import SFTRecord, SFTMetadata


@dataclass
class DocPair:
    """A pair of instruction and output text extracted from documentation.

    Attributes:
        instruction: The instruction text for the SFT record.
        input_text: The input/context text.
        output_text: The expected output text.
        task: The task family identifier.
        domain: The domain of the documentation.
        source_file: Path to the source documentation file.
    """
    instruction: str
    input_text: str
    output_text: str
    task: str
    domain: str
    source_file: str = ""


class DocExtractor:
    def __init__(self, max_doc_pairs: int = 50):
        """Initialize the documentation extractor.

        Args:
            max_doc_pairs: Maximum number of doc pairs to extract per repo.
        """
        self.max_doc_pairs = max_doc_pairs

    def extract(self, repo_path: str, files: List[str]) -> Iterator[DocPair]:
        """Extract documentation pairs from repository files.

        Identifies documentation files and processes README and other doc
        files to produce instruction-output pairs.

        Args:
            repo_path: Path to the repository.
            files: List of file paths to analyze.

        Yields:
            DocPair instances extracted from documentation.
        """
        doc_files = [f for f in files if self._is_doc_file(f)]
        count = 0

        for fp in doc_files:
            if count >= self.max_doc_pairs:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue

            rel = os.path.relpath(fp, repo_path)
            basename = os.path.basename(fp).lower()

            if basename in ("readme.md", "readme.rst", "readme.txt"):
                pairs = self._process_readme(content, rel)
            else:
                pairs = self._process_doc_file(content, rel)

            for pair in pairs:
                if count >= self.max_doc_pairs:
                    break
                yield pair
                count += 1

    def extract_readme(self, repo_path: str) -> Optional[str]:
        """Extract the contents of a README file from the repository.

        Searches the repository tree for common README filenames.

        Args:
            repo_path: Path to the repository.

        Returns:
            The README file contents as a string, or None if not found.
        """
        for root, _, files in os.walk(repo_path):
            for fn in files:
                if fn.lower() in ("readme.md", "readme.rst", "readme.txt", "readme"):
                    try:
                        with open(os.path.join(root, fn), "r", encoding="utf-8", errors="ignore") as f:
                            return f.read()
                    except Exception:
                        pass
        return None

    def extract_comments_from_files(self, files: List[str]) -> List[str]:
        """Extract inline comments from source code files.

        Parses comments from Python, JavaScript, TypeScript, shell, YAML,
        Go, and Java files using regex patterns.

        Args:
            files: List of file paths to extract comments from.

        Returns:
            List of comment text strings (max 100).
        """
        comments = []
        for fp in files[:50]:
            if not fp.endswith((".py", ".js", ".ts", ".sh", ".yaml", ".yml", ".go", ".java")):
                continue
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                file_comments = re.findall(r'#\s*(.*?)$|//\s*(.*?)$|"""\s*(.*?)"""',
                                           content, re.MULTILINE | re.DOTALL)
                for cm in file_comments:
                    text = next((c.strip() for c in cm if c and len(c.strip()) > 10), "")
                    if text:
                        comments.append(text)
            except Exception:
                continue
        return comments[:100]

    def generate_sft_records(self, doc_pairs: Iterator[DocPair],
                              workflow_id: str = "", backend: str = "") -> Iterator[SFTRecord]:
        """Generate SFT records from documentation pairs.

        Converts DocPair instances into proper SFTRecord objects with
        metadata for downstream use.

        Args:
            doc_pairs: Iterator of DocPair instances.
            workflow_id: Optional workflow ID to attach to records.
            backend: Backend technology name for metadata.

        Yields:
            SFTRecord instances created from each DocPair.
        """
        for pair in doc_pairs:
            record = SFTRecord(
                id=str(uuid4()),
                task=pair.task,
                difficulty="INTERMEDIATE",
                domain=pair.domain or "general",
                instruction=pair.instruction,
                input=pair.input_text,
                output=pair.output_text,
                metadata=SFTMetadata(
                    backend=backend or "documentation",
                    workflow_id=workflow_id,
                    task_family=pair.task,
                    domains=[pair.domain] if pair.domain else [],
                ),
            )
            yield record

    def _is_doc_file(self, file_path: str) -> bool:
        basename = os.path.basename(file_path).lower()
        if basename in ("readme.md", "readme.rst", "readme.txt", "readme"):
            return True
        ext = os.path.splitext(basename)[1]
        if ext in (".md", ".rst", ".txt"):
            if "doc" in file_path.lower() or "guide" in file_path.lower():
                return True
        return False

    def _process_readme(self, content: str, rel_path: str) -> List[DocPair]:
        pairs = []
        lines = content.split("\n")
        sections = re.split(r'^##\s+', content, flags=re.MULTILINE)

        for section in sections[:5]:
            section = section.strip()
            if not section:
                continue
            header = section.split("\n")[0].strip()
            body = "\n".join(section.split("\n")[1:]).strip()
            if not body:
                continue

            pairs.append(DocPair(
                instruction=f"Summarize this documentation section: {header}",
                input_text=body[:2000],
                output_text=f"This document covers {header} with {len(body)} characters of content.",
                task="documentation_summarization",
                domain="general",
                source_file=rel_path,
            ))

            if len(body) > 200:
                pairs.append(DocPair(
                    instruction="Generate a question-answer pair from this documentation section.",
                    input_text=f"Section: {header}\n\n{body[:1500]}",
                    output_text=f"Q: What does the '{header}' section describe?\n"
                                f"A: {body[:300]}",
                    task="documentation_qa",
                    domain="general",
                    source_file=rel_path,
                ))

        return pairs

    def _process_doc_file(self, content: str, rel_path: str) -> List[DocPair]:
        pairs = []
        lines = content.split("\n")
        paragraphs = [l.strip() for l in lines if l.strip() and not l.startswith("#")]

        for para in paragraphs[:3]:
            if len(para) > 50:
                pairs.append(DocPair(
                    instruction="Extract technical information from this documentation.",
                    input_text=para[:2000],
                    output_text=f"Technical documentation excerpt: {para[:200]}...",
                    task="documentation_extraction",
                    domain="general",
                    source_file=rel_path,
                ))
        return pairs
