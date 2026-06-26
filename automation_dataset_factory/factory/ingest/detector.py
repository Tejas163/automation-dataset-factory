from typing import Dict, List, Optional, Set
from ..parsers import ParserRegistry, BaseParser


class TechnologyDetector:
    def __init__(self, min_confidence: float = 0.3,
                 enabled_technologies: Optional[List[str]] = None):
        self.min_confidence = min_confidence
        self.enabled_technologies = enabled_technologies or list(ParserRegistry.get_all().keys())

    def detect(self, repo_path: str, files: List[str]) -> Dict[str, float]:
        raw_techs = ParserRegistry.detect_technologies(files)

        filtered = {}
        for tech, confidence in raw_techs.items():
            if tech in self.enabled_technologies and confidence >= self.min_confidence:
                filtered[tech] = confidence

        for tech in self.enabled_technologies:
            if tech not in filtered:
                parser = ParserRegistry.get(tech)
                if parser:
                    file_count = sum(1 for f in files if parser.detect(f))
                    if file_count > 0:
                        confidence = min(1.0, file_count / 10.0 + 0.3)
                        if confidence >= self.min_confidence:
                            filtered[tech] = confidence

        return filtered

    def primary_technology(self, repo_path: str, files: List[str]) -> Optional[str]:
        techs = self.detect(repo_path, files)
        if not techs:
            return None
        return max(techs, key=techs.get)
