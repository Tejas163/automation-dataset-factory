from .factory import ir, planning, semantic, ontology, validators, mutation, templates, synthesis, graph, exporters, metrics, replay, visualization, llm, execution, cli, plugins

__version__ = "12.0.0"


class AutomationDatasetFactory:
    def __init__(self, config_path: str = ""):
        from .factory.cli.config import FactoryConfig
        self.config = FactoryConfig.load(config_path) if config_path else FactoryConfig()
        from .factory.ontology.loader import OntologyLoader
        self.ontology = OntologyLoader()
        self.ontology.load_defaults()
        from .factory.templates.engine import TemplateEngine
        self.templates = TemplateEngine()
        from .factory.synthesis.engine import SynthesisEngine, SynthesisConfig
        self.synthesis = SynthesisEngine(self._make_synth_config())

    def _make_synth_config(self):
        from .factory.synthesis.engine import SynthesisConfig
        return SynthesisConfig(
            num_workflows=self.config.num_workflows,
            seed=self.config.seed,
            strategy=self.config.strategy,
            domains=self.config.domains,
            validate=self.config.validate,
            repair=self.config.repair,
            deduplicate=self.config.deduplicate,
            output_path=self.config.output_path,
        )

    def generate(self, count: int = 0):
        return self.synthesis.generate(count or self.config.num_workflows)

    def validate(self, workflow) -> tuple:
        from .factory.validators.base import WorkflowValidator
        v = WorkflowValidator()
        return v.validate(workflow)

    def export(self, workflows, fmt: str = "jsonl", path: str = ""):
        from .factory.exporters.base import get_exporter
        exporter = get_exporter(fmt)
        return exporter.export(workflows, path or self.config.output_path)
