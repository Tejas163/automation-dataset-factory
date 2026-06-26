import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


EXPORT_TYPES = ["merged", "lora", "gguf", "tokenizer", "configs", "benchmark", "evaluation", "training_report"]


@dataclass
class ModelExportConfig:
    output_dir: str = "export"
    export_types: List[str] = field(default_factory=lambda: EXPORT_TYPES.copy())
    include_tokenizer: bool = True
    include_config: bool = True
    include_training_report: bool = True
    include_evaluation: bool = True
    include_benchmark: bool = True
    include_model_card: bool = True
    create_readme: bool = True
    zip_output: bool = False


@dataclass
class ExportResult:
    output_dir: str
    exported_paths: Dict[str, str] = field(default_factory=dict)
    missing_exports: List[str] = field(default_factory=list)
    total_size_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "exported_paths": self.exported_paths,
            "missing_exports": self.missing_exports,
            "total_size_bytes": self.total_size_bytes,
        }


class ModelExporter:
    def __init__(self, config: Optional[ModelExportConfig] = None):
        self.config = config or ModelExportConfig()

    def export(
        self,
        merged_model=None,
        lora_model=None,
        tokenizer=None,
        gguf_path: Optional[str] = None,
        configs_dir: Optional[str] = None,
        benchmark_path: Optional[str] = None,
        evaluation_path: Optional[str] = None,
        training_report_path: Optional[str] = None,
        model_card_path: Optional[str] = None,
    ) -> ExportResult:
        os.makedirs(self.config.output_dir, exist_ok=True)
        result = ExportResult(output_dir=self.config.output_dir)
        total_size = 0

        if merged_model is not None:
            merged_dir = os.path.join(self.config.output_dir, "merged_model")
            os.makedirs(merged_dir, exist_ok=True)
            merged_model.save_pretrained(merged_dir)
            if tokenizer is not None:
                tokenizer.save_pretrained(merged_dir)
            result.exported_paths["merged"] = merged_dir
            total_size += self._get_dir_size(merged_dir)

        if lora_model is not None:
            lora_dir = os.path.join(self.config.output_dir, "lora")
            os.makedirs(lora_dir, exist_ok=True)
            lora_model.save_pretrained(lora_dir)
            result.exported_paths["lora"] = lora_dir
            total_size += self._get_dir_size(lora_dir)

        if gguf_path and os.path.exists(gguf_path):
            gguf_dest = os.path.join(self.config.output_dir, "gguf")
            os.makedirs(gguf_dest, exist_ok=True)
            dest = os.path.join(gguf_dest, os.path.basename(gguf_path))
            shutil.copy2(gguf_path, dest)
            result.exported_paths["gguf"] = dest
            total_size += os.path.getsize(dest)

        if tokenizer is not None and self.config.include_tokenizer:
            tok_dir = os.path.join(self.config.output_dir, "tokenizer")
            os.makedirs(tok_dir, exist_ok=True)
            tokenizer.save_pretrained(tok_dir)
            result.exported_paths["tokenizer"] = tok_dir
            total_size += self._get_dir_size(tok_dir)

        if configs_dir and os.path.isdir(configs_dir):
            configs_dest = os.path.join(self.config.output_dir, "configs")
            if os.path.exists(configs_dest):
                shutil.rmtree(configs_dest)
            shutil.copytree(configs_dir, configs_dest)
            result.exported_paths["configs"] = configs_dest
            total_size += self._get_dir_size(configs_dest)

        if benchmark_path and os.path.exists(benchmark_path) and self.config.include_benchmark:
            bench_dir = os.path.join(self.config.output_dir, "benchmark")
            os.makedirs(bench_dir, exist_ok=True)
            dest = os.path.join(bench_dir, os.path.basename(benchmark_path))
            shutil.copy2(benchmark_path, dest)
            result.exported_paths["benchmark"] = dest
            total_size += os.path.getsize(dest)

        if evaluation_path and os.path.exists(evaluation_path) and self.config.include_evaluation:
            eval_dir = os.path.join(self.config.output_dir, "evaluation")
            os.makedirs(eval_dir, exist_ok=True)
            dest = os.path.join(eval_dir, os.path.basename(evaluation_path))
            shutil.copy2(evaluation_path, dest)
            result.exported_paths["evaluation"] = dest
            total_size += os.path.getsize(dest)

        if training_report_path and os.path.exists(training_report_path) and self.config.include_training_report:
            report_dir = os.path.join(self.config.output_dir, "training_report")
            os.makedirs(report_dir, exist_ok=True)
            dest = os.path.join(report_dir, os.path.basename(training_report_path))
            shutil.copy2(training_report_path, dest)
            result.exported_paths["training_report"] = dest
            total_size += os.path.getsize(dest)

        if model_card_path and os.path.exists(model_card_path):
            card_dir = os.path.join(self.config.output_dir, "model_card")
            os.makedirs(card_dir, exist_ok=True)
            dest = os.path.join(card_dir, os.path.basename(model_card_path))
            shutil.copy2(model_card_path, dest)
            result.exported_paths["model_card"] = dest
            total_size += os.path.getsize(dest)

        if self.config.create_readme:
            self._create_readme(result)

        result.total_size_bytes = total_size
        return result

    def export_artifacts(
        self,
        artifacts: Dict[str, Any],
    ) -> ExportResult:
        return self.export(
            merged_model=artifacts.get("merged_model"),
            lora_model=artifacts.get("lora_model"),
            tokenizer=artifacts.get("tokenizer"),
            gguf_path=artifacts.get("gguf_path"),
            configs_dir=artifacts.get("configs_dir"),
            benchmark_path=artifacts.get("benchmark_path"),
            evaluation_path=artifacts.get("evaluation_path"),
            training_report_path=artifacts.get("training_report_path"),
            model_card_path=artifacts.get("model_card_path"),
        )

    def _create_readme(self, result: ExportResult):
        lines = ["# Exported Model Package\n"]
        lines.append("## Contents\n")
        for key, path in sorted(result.exported_paths.items()):
            lines.append(f"- **{key}:** `{path}`")
        lines.append("")
        lines.append("## Usage\n")
        lines.append("### Load Merged Model\n")
        lines.append("```python\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n")
        if "merged" in result.exported_paths:
            lines.append(f'model = AutoModelForCausalLM.from_pretrained("{result.exported_paths["merged"]}")\n')
            lines.append(f'tokenizer = AutoTokenizer.from_pretrained("{result.exported_paths["merged"]}")\n')
        lines.append("```\n")
        readme_path = os.path.join(self.config.output_dir, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("".join(lines))

    def _get_dir_size(self, path: str) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total

    def save_result(self, result: ExportResult, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
