from typing import Dict, List, Optional, Set
from ..parsers import ParserRegistry, BaseParser


class TechnologyDetector:
    def __init__(self, min_confidence: float = 0.3,
                 enabled_technologies: Optional[List[str]] = None):
        """Initialize the technology detector.

        Args:
            min_confidence: Minimum confidence score for detection.
            enabled_technologies: List of technology names to detect.
        """
        self.min_confidence = min_confidence
        self.enabled_technologies = enabled_technologies or list(ParserRegistry.get_all().keys())

    def detect(self, repo_path: str, files: List[str]) -> Dict[str, float]:
        """Detect automation technologies present in the repository.

        Uses the parser registry to identify technologies, then filters
        and re-scores results based on enabled technologies and confidence
        thresholds.

        Args:
            repo_path: Path to the repository.
            files: List of file paths to analyze.

        Returns:
            Dictionary mapping technology names to confidence scores.
        """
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
        """Detect and return the primary technology with highest confidence.

        Args:
            repo_path: Path to the repository.
            files: List of file paths to analyze.

        Returns:
            The name of the technology with the highest confidence score,
            or None if no technologies are detected.
        """
        techs = self.detect(repo_path, files)
        if not techs:
            return None
        return max(techs, key=techs.get)
