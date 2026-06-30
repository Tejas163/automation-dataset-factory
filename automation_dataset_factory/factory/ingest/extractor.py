from typing import Dict, Iterator, List, Optional, Set
from ..ir.models import Workflow
from ..parsers import ParserRegistry, BaseParser, ParseResult


class WorkflowExtractor:
    def __init__(self, max_workflows_per_repo: int = 500):
        """Initialize the workflow extractor.

        Args:
            max_workflows_per_repo: Maximum number of workflows to extract per repo.
        """
        self.max_workflows_per_repo = max_workflows_per_repo

    def extract(self, repo_path: str, files: List[str],
                technologies: Dict[str, float]) -> Iterator[ParseResult]:
        """Extract workflows from repository files using detected technologies.

        Iterates over detected technologies in confidence order and uses
        the corresponding parser to yield workflow parse results.

        Args:
            repo_path: Path to the repository.
            files: List of file paths to parse.
            technologies: Dictionary mapping technology names to confidence scores.

        Yields:
            ParseResult instances for each extracted workflow.
        """
        count = 0
        for tech, confidence in sorted(technologies.items(), key=lambda x: -x[1]):
            if count >= self.max_workflows_per_repo:
                break
            parser = ParserRegistry.get(tech)
            if not parser:
                continue
            try:
                for result in parser.parse(repo_path, files):
                    if result and result.workflow:
                        result.confidence = min(result.confidence, confidence)
                        yield result
                        count += 1
                        if count >= self.max_workflows_per_repo:
                            return
            except Exception:
                continue

    def extract_single(self, repo_path: str, files: List[str],
                       technology: str) -> Iterator[ParseResult]:
        """Extract workflows for a single specified technology.

        Args:
            repo_path: Path to the repository.
            files: List of file paths to parse.
            technology: Name of the technology to use for parsing.

        Yields:
            ParseResult instances from the specified technology parser.
        """
        parser = ParserRegistry.get(technology)
        if parser:
            yield from parser.parse(repo_path, files)
