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
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class KnowledgeExtractionEngine:
    def __init__(self, max_apis: int = 50, max_errors: int = 100, max_sections: int = 100, max_examples: int = 50):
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
        apis = list(self.api_extractor.extract_from_files([rel_path] if rel_path else [], ""))
        yield from self.api_extractor.generate_sft_records(iter(apis), technology)

    def extract_patterns(self, workflow: Optional[Workflow] = None, files: Optional[List[str]] = None, repo_path: str = "", technology: str = "") -> Iterator[SFTRecord]:
        patterns = []
        if workflow:
            patterns.extend(self.pattern_extractor.extract_from_workflow(workflow))
        if files and repo_path:
            for pattern in self.pattern_extractor.extract_from_repository(files, repo_path):
                if pattern not in patterns:
                    patterns.append(pattern)
        yield from self.pattern_extractor.generate_sft_records(patterns, technology)

    def extract_errors(self, files: List[str], repo_path: str, technology: str = "") -> Iterator[SFTRecord]:
        errors = list(self.error_extractor.extract_from_repository(files, repo_path))
        yield from self.error_extractor.generate_sft_records(errors, technology)

    def build_ontology(self, repo_path: str, technologies: Dict[str, float], files: List[str], workflows: List[Workflow]) -> EnterpriseOntology:
        return self.ontology_builder.build_from_repository(repo_path, technologies, files, workflows)

    def get_extraction_stats(self, result: KnowledgeExtractionResult) -> Dict[str, Any]:
        return result.to_dict()
