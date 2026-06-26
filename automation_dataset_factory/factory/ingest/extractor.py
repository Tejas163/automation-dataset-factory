from typing import Dict, Iterator, List, Optional, Set
from ..ir.models import Workflow
from ..parsers import ParserRegistry, BaseParser, ParseResult


class WorkflowExtractor:
    def __init__(self, max_workflows_per_repo: int = 500):
        self.max_workflows_per_repo = max_workflows_per_repo

    def extract(self, repo_path: str, files: List[str],
                technologies: Dict[str, float]) -> Iterator[ParseResult]:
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
        parser = ParserRegistry.get(technology)
        if parser:
            yield from parser.parse(repo_path, files)
