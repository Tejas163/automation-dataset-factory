import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class FileCategory(Enum):
    """Categorizes files found during repository scanning.

    Attributes:
        WORKFLOW: Automation workflow files.
        CONFIG: Configuration files.
        DOCUMENTATION: Documentation files.
        TEMPLATE: Template files.
        LIBRARY: Library or dependency files.
        TEST: Test files.
        CI_PIPELINE: CI/CD pipeline definitions.
        INFRASTRUCTURE: Infrastructure definition files.
        EXAMPLE: Example files.
        SCRIPT: Script files.
        DATA: Data files.
        OTHER: Uncategorized files.
    """
    WORKFLOW = "workflow"
    CONFIG = "config"
    DOCUMENTATION = "documentation"
    TEMPLATE = "template"
    LIBRARY = "library"
    TEST = "test"
    CI_PIPELINE = "ci_pipeline"
    INFRASTRUCTURE = "infrastructure"
    EXAMPLE = "example"
    SCRIPT = "script"
    DATA = "data"
    OTHER = "other"


@dataclass
class ScanResult:
    """Result of a repository scan operation.

    Attributes:
        files: Dictionary mapping file categories to lists of file paths.
        all_files: Flat list of all discovered file paths.
        repo_path: Absolute path to the scanned repository.
        total_files: Total count of files found.
        total_size_bytes: Total size of all files in bytes.
        languages: Mapping of file extensions to file counts.
        has_readme: Whether a README file was found.
        has_license: Whether a license file was found.
        has_docs: Whether documentation files were found.
        has_examples: Whether example files were found.
        has_tests: Whether test files were found.
        is_toy: Whether the repository is too small to be useful.
    """
    files: Dict[str, List[str]] = field(default_factory=dict)
    all_files: List[str] = field(default_factory=list)
    repo_path: str = ""
    total_files: int = 0
    total_size_bytes: int = 0
    languages: Dict[str, int] = field(default_factory=dict)
    has_readme: bool = False
    has_license: bool = False
    has_docs: bool = False
    has_examples: bool = False
    has_tests: bool = False
    is_toy: bool = False


class RepositoryScanner:
    def __init__(self, exclude_patterns: Optional[List[str]] = None,
                 max_file_size_mb: int = 10):
        """Initialize the repository scanner.

        Args:
            exclude_patterns: Glob patterns for files/directories to exclude.
            max_file_size_mb: Maximum file size in MB to include.
        """
        self.exclude_patterns = exclude_patterns or [
            ".git/", "__pycache__/", "node_modules/", ".venv/", "venv/",
            ".tox/", ".eggs/", "*.pyc", "*.pyo", "*.so", "*.dll", "*.dylib",
            "*.png", "*.jpg", "*.jpeg", "*.gif", "*.svg", "*.ico",
            "*.woff", "*.woff2", "*.ttf", "*.eot",
            "*.zip", "*.tar.gz", "*.tgz", "*.tar",
            "*.mp4", "*.avi", "*.mov",
        ]
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

    def scan(self, repo_path: str) -> ScanResult:
        """Scan a repository directory and categorize its files.

        Walks the repository tree, excluding filtered files, and classifies
        each file into a FileCategory. Computes aggregate statistics about
        the repository contents.

        Args:
            repo_path: Absolute path to the repository to scan.

        Returns:
            ScanResult with categorized files and repository statistics.
        """
        result = ScanResult(repo_path=repo_path)
        result.files = {cat.value: [] for cat in FileCategory}

        for dirpath, dirnames, filenames in os.walk(repo_path):
            dirnames[:] = [d for d in dirnames if not self._is_excluded(os.path.join(dirpath, d))]

            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                if self._is_excluded(fp):
                    continue

                try:
                    size = os.path.getsize(fp)
                except OSError:
                    continue

                if size > self.max_file_size_bytes:
                    continue

                rel_path = os.path.relpath(fp, repo_path)
                result.all_files.append(fp)
                result.total_files += 1
                result.total_size_bytes += size

                ext = os.path.splitext(fn)[1].lower()
                if ext:
                    result.languages[ext] = result.languages.get(ext, 0) + 1

                category = self._classify(fp, rel_path)
                result.files[category.value].append(fp)

        result.has_readme = len(result.files["documentation"]) > 0
        result.has_license = any("license" in f.lower() for f in result.all_files)
        result.has_docs = len(result.files["documentation"]) > 0
        result.has_examples = len(result.files["example"]) > 0
        result.has_tests = len(result.files["test"]) > 0
        result.is_toy = result.total_files < 3 and (
            not result.files["workflow"] and not result.files["ci_pipeline"]
        )

        return result

    def _classify(self, file_path: str, rel_path: str) -> FileCategory:
        basename = os.path.basename(file_path).lower()
        ext = os.path.splitext(basename)[1].lower()
        parts = rel_path.lower().replace("\\", "/").split("/")

        if any(f in parts for f in (".github/workflows", ".gitlab-ci", "azure-pipelines",
                                     "jenkinsfile", "workflows", "jobs")):
            if ext in (".yml", ".yaml", ".sl", ".bpmn", ".xaml", ".robot", ".tf"):
                return FileCategory.WORKFLOW

        if basename in ("readme.md", "readme.rst", "readme.txt", "readme"):
            return FileCategory.DOCUMENTATION
        if basename in ("contributing.md", "architecture.md", "design.md", "docs.md"):
            return FileCategory.DOCUMENTATION
        if ext in (".md", ".rst", ".txt") and "doc" in parts:
            return FileCategory.DOCUMENTATION

        if "example" in parts or "sample" in parts:
            return FileCategory.EXAMPLE

        if "test" in parts or "spec" in parts or "tests" in parts:
            if ext in (".py", ".js", ".ts", ".robot", ".yml", ".yaml"):
                return FileCategory.TEST

        if basename in (".gitignore", ".dockerignore", ".editorconfig", ".env",
                         ".python-version", ".nvmrc", ".node-version"):
            return FileCategory.CONFIG
        if ext in (".cfg", ".conf", ".ini", ".toml", ".json"):
            return FileCategory.CONFIG
        if basename in ("pyproject.toml", "setup.py", "setup.cfg", "package.json",
                         "requirements.txt", "requirements-dev.txt", "Makefile",
                         "docker-compose.yml", "docker-compose.yaml"):
            return FileCategory.CONFIG

        if basename in ("dockerfile",):
            return FileCategory.WORKFLOW
        if ext in (".sl", ".sl.yaml", ".xaml", ".bpmn", ".robot", ".tf"):
            return FileCategory.WORKFLOW
        if ext in (".yml", ".yaml"):
            if any(f"'{f}'" in rel_path for f in ["action", "playbook", "task"]) or \
               "workflow" in parts:
                return FileCategory.WORKFLOW
            return FileCategory.CONFIG

        if ext in (".py", ".js", ".ts", ".sh", ".bat", ".ps1", ".go", ".java", ".rb"):
            return FileCategory.SCRIPT

        return FileCategory.OTHER

    def _is_excluded(self, path: str) -> bool:
        norm = path.replace("\\", "/")
        for pattern in self.exclude_patterns:
            if pattern.startswith("*."):
                if norm.endswith(pattern[1:]):
                    return True
            elif pattern in norm:
                return True
        return False
