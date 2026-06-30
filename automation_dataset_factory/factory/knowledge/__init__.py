import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from ..ir.models import SFTRecord, SFTMetadata, Workflow
from .api_extractor import APIExtractor, APIDefinition
from .pattern_extractor import PatternExtractor, AutomationPattern, PatternGraph
from .error_extractor import ErrorExtractor, ExtractedError
from .config_extractor import ConfigExtractor, ConfigArtifact
from .docs_extractor import KnowledgeDocExtractor, DocSection
from .examples_extractor import ExamplesExtractor, RunnableExample
from .ontology_builder import OntologyBuilder, EnterpriseOntology
from .entity_linker import EntityLinker, EntityLinkResult
from .reasoning import ReasoningEngine


@dataclass
class KnowledgeExtractionResult:
    """Result summary from a full knowledge extraction pipeline run.

    Tracks counts of extracted artifacts across all knowledge sources
    (APIs, patterns, errors, configs, docs, examples) and ontology status.

    Attributes:
        api_records: Number of API-related SFT records generated
        pattern_records: Number of pattern-related SFT records generated
        error_records: Number of error-related SFT records generated
        config_records: Number of config-related SFT records generated
        doc_records: Number of doc-related SFT records generated
        example_records: Number of example-related SFT records generated
        total_records: Total SFT records generated across all sources
        apis_found: Number of API definitions extracted
        patterns_found: Number of automation patterns detected
        errors_found: Number of errors extracted
        configs_found: Number of configuration artifacts found
        docs_found: Number of documentation sections extracted
        examples_found: Number of runnable examples extracted
        ontology_built: Whether the enterprise ontology was built
        entity_links: Number of entity links established
    """
    api_records: int = 0
    pattern_records: int = 0
    error_records: int = 0
    config_records: int = 0
    doc_records: int = 0
    example_records: int = 0
    total_records: int = 0
    apis_found: int = 0
    patterns_found: int = 0
    errors_found: int = 0
    configs_found: int = 0
    docs_found: int = 0
    examples_found: int = 0
    ontology_built: bool = False
    entity_links: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert the extraction result to a dictionary excluding private fields.
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class KnowledgeExtractionEngine:
    """Orchestrates extraction of knowledge artifacts from a repository.

    Coordinates all sub-extractors (API, pattern, error, config, docs, examples),
    ontology builder, entity linker, and reasoning engine to produce SFT records
    from source code and workflows.
    """

    def __init__(self, max_apis: int = 50, max_errors: int = 100, max_sections: int = 100, max_examples: int = 50):
        """Initialize the extraction engine with sub-extractors.

        Args:
            max_apis: Maximum number of API definitions to extract
            max_errors: Maximum number of errors to extract
            max_sections: Maximum number of documentation sections to extract
            max_examples: Maximum number of runnable examples to extract
        """
        self.api_extractor = APIExtractor(max_apis=max_apis)
        self.pattern_extractor = PatternExtractor()
        self.error_extractor = ErrorExtractor(max_errors=max_errors)
        self.config_extractor = ConfigExtractor()
        self.doc_extractor = KnowledgeDocExtractor(max_sections=max_sections)
        self.examples_extractor = ExamplesExtractor(max_examples=max_examples)
        self.ontology_builder = OntologyBuilder()
        self.entity_linker = EntityLinker()
        self.reasoning = ReasoningEngine()

    def extract_all(self, repo_path: str, files: List[str], technologies: Dict[str, float], workflows: List[Workflow]) -> KnowledgeExtractionResult:
        """Run the full extraction pipeline across all knowledge sources.

        Iterates through APIs, patterns, errors, configs, docs, and examples,
        yielding SFT records for each and a final KnowledgeExtractionResult.

        Args:
            repo_path: Root path of the repository
            files: List of file paths to scan
            technologies: Mapping of technology names to confidence scores
            workflows: List of workflow definitions to analyze

        Yields:
            SFT records from each extractor, followed by a final
            KnowledgeExtractionResult summary
        """
        result = KnowledgeExtractionResult()
        tech = next(iter(technologies.keys())) if technologies else ""

        apis = list(self.api_extractor.extract_from_files(files, repo_path))
        result.apis_found = len(apis)
        for record in self.api_extractor.generate_sft_records(iter(apis), tech):
            result.api_records += 1
            result.total_records += 1
            yield record

        if len(apis) >= 2:
            for record in self.api_extractor.generate_comparison_records(apis[:6], tech):
                result.api_records += 1
                result.total_records += 1
                yield record

        patterns: List[AutomationPattern] = []
        for wf in workflows:
            patterns.extend(self.pattern_extractor.extract_from_workflow(wf))
        for pattern in self.pattern_extractor.extract_from_repository(files, repo_path, workflows[0] if workflows else None):
            if pattern not in patterns:
                patterns.append(pattern)
        result.patterns_found = len(patterns)
        for record in self.pattern_extractor.generate_sft_records(patterns, tech):
            if record:
                result.pattern_records += 1
                result.total_records += 1
                yield record

        for wf in workflows:
            for record in self.pattern_extractor.generate_workflow_pattern_records(wf, tech):
                if record:
                    result.pattern_records += 1
                    result.total_records += 1
                    yield record

        errors = list(self.error_extractor.extract_from_repository(files, repo_path, workflows[0] if workflows else None))
        result.errors_found = len(errors)
        for record in self.error_extractor.generate_sft_records(errors, tech):
            if record:
                result.error_records += 1
                result.total_records += 1
                yield record

        configs = list(self.config_extractor.extract_from_repository(files, repo_path))
        result.configs_found = len(configs)
        for record in self.config_extractor.generate_sft_records(configs, tech):
            if record:
                result.config_records += 1
                result.total_records += 1
                yield record

        doc_sections = list(self.doc_extractor.extract_from_repository(files, repo_path))
        doc_sections.extend(self.doc_extractor.extract_code_comments(files, repo_path))
        doc_sections.extend(self.doc_extractor.extract_examples_from_docs(files, repo_path))
        result.docs_found = len(doc_sections)
        for record in self.doc_extractor.generate_sft_records(doc_sections, tech):
            if record:
                result.doc_records += 1
                result.total_records += 1
                yield record

        examples = list(self.examples_extractor.extract_from_repository(files, repo_path))
        examples.extend(self.examples_extractor.extract_from_docs(files, repo_path))
        result.examples_found = len(examples)
        for record in self.examples_extractor.generate_sft_records(examples, tech):
            if record:
                result.example_records += 1
                result.total_records += 1
                yield record

        ontology = self.ontology_builder.build_from_repository(repo_path, technologies, files, workflows)
        result.ontology_built = True
        entity_result = self.entity_linker.link_repository(repo_path, technologies, files)
        result.entity_links = len(entity_result.entities)

        yield result

    def extract_api(self, file_content: str, rel_path: str = "", technology: str = "") -> Iterator[SFTRecord]:
        """Extract API definitions from a single file.

        Args:
            file_content: Content of the file to extract from
            rel_path: Relative path of the file within the repository
            technology: Technology label for the generated records

        Yields:
            SFT records describing the extracted API definitions
        """
        apis = list(self.api_extractor.extract_from_files([rel_path] if rel_path else [], ""))
        yield from self.api_extractor.generate_sft_records(iter(apis), technology)

    def extract_patterns(self, workflow: Optional[Workflow] = None, files: Optional[List[str]] = None, repo_path: str = "", technology: str = "") -> Iterator[SFTRecord]:
        """Extract automation patterns from a workflow and/or repository files.

        Args:
            workflow: Optional workflow to extract patterns from
            files: Optional list of file paths to scan
            repo_path: Root path of the repository
            technology: Technology label for the generated records

        Yields:
            SFT records describing detected automation patterns
        """
        patterns = []
        if workflow:
            patterns.extend(self.pattern_extractor.extract_from_workflow(workflow))
        if files and repo_path:
            for pattern in self.pattern_extractor.extract_from_repository(files, repo_path):
                if pattern not in patterns:
                    patterns.append(pattern)
        yield from self.pattern_extractor.generate_sft_records(patterns, technology)

    def extract_errors(self, files: List[str], repo_path: str, technology: str = "") -> Iterator[SFTRecord]:
        """Extract error patterns from repository files.

        Args:
            files: List of file paths to scan
            repo_path: Root path of the repository
            technology: Technology label for the generated records

        Yields:
            SFT records describing extracted error patterns
        """
        errors = list(self.error_extractor.extract_from_repository(files, repo_path))
        yield from self.error_extractor.generate_sft_records(errors, technology)

    def build_ontology(self, repo_path: str, technologies: Dict[str, float], files: List[str], workflows: List[Workflow]) -> EnterpriseOntology:
        """Build an enterprise ontology from repository contents.

        Args:
            repo_path: Root path of the repository
            technologies: Mapping of technology names to confidence scores
            files: List of file paths to scan
            workflows: List of workflow definitions to analyze

        Returns:
            An EnterpriseOntology representing the repository domain
        """
        return self.ontology_builder.build_from_repository(repo_path, technologies, files, workflows)

    def get_extraction_stats(self, result: KnowledgeExtractionResult) -> Dict[str, Any]:
        """Return extraction statistics as a dictionary.

        Args:
            result: The extraction result to summarize

        Returns:
            Dictionary of extraction statistics
        """
        return result.to_dict()
