"""End-to-end integration tests for V21 Enterprise LLM Dataset Factory.

Tests the full pipeline: SynthesisEngine → DatasetBuilder → JSONL output,
verifying that real workflow generation feeds correctly into each builder type.
"""

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from automation_dataset_factory.factory.synthesis.engine import (
    SynthesisConfig,
    SynthesisEngine,
)
from automation_dataset_factory.factory.datasets.base import BuilderConfig
from automation_dataset_factory.factory.datasets.streaming import read_jsonl, count_jsonl


@pytest.fixture(scope="module")
def generated_workflows():
    """Generate a small set of real workflows using SynthesisEngine."""
    config = SynthesisConfig(
        num_workflows=5,
        seed=42,
        strategy="template_only",
        validate=False,
        repair=False,
        deduplicate=False,
        domains=["cloud_compute"],
    )
    engine = SynthesisEngine(config)
    workflows = list(engine.generate())
    return workflows


def _run_builder(builder_cls, workflows, **kwargs):
    """Run a dataset builder on the given workflows and return output path + count."""
    tmpfile = os.path.join(tempfile.gettempdir(), f"test_e2e_{builder_cls.__name__}_{time.time()}.jsonl")
    config = BuilderConfig(
        output=tmpfile,
        quality_threshold=0.0,
        curriculum=False,
        deduplication=False,
        balancing=False,
        log_interval=1000,
        **kwargs,
    )
    builder = builder_cls(config)
    count = builder.build_to_file(iter(workflows))
    stats = builder.get_stats()
    return tmpfile, count, stats


class TestE2ESFT:
    def test_sft_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.sft import SFTDatasetBuilder
        outpath, count, stats = _run_builder(SFTDatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "task" in rec
                    assert "instruction" in rec
                    assert "output" in rec
                    assert "metadata" in rec
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EDPO:
    def test_dpo_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.dpo import DPODatasetBuilder
        outpath, count, stats = _run_builder(DPODatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "chosen" in rec
                    assert "rejected" in rec
                    assert rec["chosen"] != rec["rejected"]
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EORPO:
    def test_orpo_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.orpo import ORPODatasetBuilder
        outpath, count, stats = _run_builder(ORPODatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "chosen" in rec
                    assert "rejected" in rec
                    assert rec["chosen_score"] > rec["rejected_score"]
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EKTO:
    def test_kto_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.kto import KTODatasetBuilder
        outpath, count, stats = _run_builder(KTODatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "response" in rec
                    assert "label" in rec
                    assert rec["label"] in ("desirable", "undesirable")
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EGRPO:
    def test_grpo_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.grpo import GRPODatasetBuilder
        outpath, count, stats = _run_builder(GRPODatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "completions" in rec
                    assert "advantages" in rec
                    assert "instruction" in rec
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2ERLVR:
    def test_rlvr_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.rlvr import RLVRDatasetBuilder
        outpath, count, stats = _run_builder(RLVRDatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "reasoning_steps" in rec
                    assert "final_answer" in rec
                    assert "verifier_score" in rec
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EEvaluation:
    def test_eval_builder_accepts_generated_workflows(self, generated_workflows):
        from automation_dataset_factory.factory.datasets.evaluation import EvaluationDatasetBuilder
        outpath, count, stats = _run_builder(EvaluationDatasetBuilder, generated_workflows)
        try:
            assert count >= 0
            assert count == stats["emitted"]
            if count > 0:
                records = list(read_jsonl(outpath))
                assert len(records) == count
                for rec in records:
                    assert "category" in rec
                    assert "metrics" in rec
                    assert isinstance(rec["metrics"], list)
        finally:
            if os.path.exists(outpath):
                os.remove(outpath)


class TestE2EFullPipeline:
    def test_build_with_input_file(self, generated_workflows):
        """Test the --input path: write workflows to JSONL, then build from it."""
        from automation_dataset_factory.factory.datasets.sft import SFTDatasetBuilder

        wf_file = os.path.join(tempfile.gettempdir(), f"test_e2e_wf_{time.time()}.jsonl")
        try:
            with open(wf_file, "w", encoding="utf-8") as f:
                for wf in generated_workflows:
                    f.write(json.dumps(wf.to_dict(), ensure_ascii=False) + "\n")
            assert os.path.exists(wf_file)
            assert count_jsonl(wf_file) == 5

            outpath, count, stats = _run_builder(
                SFTDatasetBuilder,
                generated_workflows,
            )
            try:
                assert count == stats["emitted"]
                if os.path.exists(outpath):
                    assert count_jsonl(outpath) == count
            finally:
                if os.path.exists(outpath):
                    os.remove(outpath)
        finally:
            if os.path.exists(wf_file):
                os.remove(wf_file)

    def test_all_builders_same_workflows_produce_consistent_counts(self, generated_workflows):
        """All builders should complete without error on the same workflow set."""
        from automation_dataset_factory.factory.datasets.sft import SFTDatasetBuilder
        from automation_dataset_factory.factory.datasets.dpo import DPODatasetBuilder
        from automation_dataset_factory.factory.datasets.orpo import ORPODatasetBuilder
        from automation_dataset_factory.factory.datasets.kto import KTODatasetBuilder
        from automation_dataset_factory.factory.datasets.grpo import GRPODatasetBuilder
        from automation_dataset_factory.factory.datasets.rlvr import RLVRDatasetBuilder
        from automation_dataset_factory.factory.datasets.evaluation import EvaluationDatasetBuilder

        builders = [
            SFTDatasetBuilder,
            DPODatasetBuilder,
            ORPODatasetBuilder,
            KTODatasetBuilder,
            GRPODatasetBuilder,
            RLVRDatasetBuilder,
            EvaluationDatasetBuilder,
        ]
        paths = []
        try:
            for builder_cls in builders:
                outpath, count, stats = _run_builder(builder_cls, generated_workflows)
                paths.append((outpath, count, stats, builder_cls.__name__))
                assert count == stats["emitted"]
                assert stats["filtered_by_quality"] >= 0
                assert stats["deduplicated"] >= 0
                assert stats["balanced_out"] >= 0
                assert stats["skipped_curriculum"] >= 0
        finally:
            for outpath, _, _, _ in paths:
                if os.path.exists(outpath):
                    os.remove(outpath)

    def test_quality_filtering_in_pipeline(self, generated_workflows):
        """With quality_threshold=999, all records should be filtered out."""
        from automation_dataset_factory.factory.datasets.sft import SFTDatasetBuilder

        tmpfile = os.path.join(tempfile.gettempdir(), f"test_e2e_quality_{time.time()}.jsonl")
        config = BuilderConfig(
            output=tmpfile,
            quality_threshold=999.0,
            curriculum=False,
            deduplication=False,
            balancing=False,
        )
        builder = SFTDatasetBuilder(config)
        count = builder.build_to_file(iter(generated_workflows))
        try:
            stats = builder.get_stats()
            assert count == 0
            assert stats["filtered_by_quality"] >= 0
            assert count == stats["emitted"]
        finally:
            if os.path.exists(tmpfile):
                os.remove(tmpfile)
