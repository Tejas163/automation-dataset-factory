"""Factory package - core subsystems for the Automation Dataset Factory.

Aggregates all submodules including IR, planning, semantic analysis,
ontology, validators, mutation, templates, synthesis, graph, exporters,
metrics, replay, visualization, LLM, execution, CLI, plugins, parsers,
training, trainers, and more.
"""

from . import ir, planning, semantic, ontology, validators, mutation, templates, synthesis, graph, exporters, metrics, replay, visualization, llm, execution, cli, plugins
from . import instructions, curriculum, quality, balancer, benchmarks, pipeline
from . import storage, checkpoints, repositories, parsers, ingest, corpus, streaming, cleanup
from . import knowledge
from . import production
from . import training
from . import trainer
from . import evaluation, error_analysis, hard_examples, regeneration, metrics_v19, leaderboard, flywheel
from . import experiments
from . import reports
from . import datasets
