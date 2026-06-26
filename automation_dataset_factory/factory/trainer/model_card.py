import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class ModelCardConfig:
    model_name: str = "automation-slm"
    model_version: str = "1.0.0"
    base_model: str = "unsloth/Qwen2.5-7B-bnb-4bit"
    author: str = "Automation Dataset Factory"
    license: str = "apache-2.0"
    language: List[str] = field(default_factory=lambda: ["en"])
    tags: List[str] = field(default_factory=lambda: [
        "automation", "devops", "rpa", "workflow", "slm",
    ])
    output_dir: str = "model_card"


@dataclass
class ModelCard:
    model_name: str = ""
    model_version: str = ""
    base_model: str = ""
    author: str = ""
    license: str = ""
    language: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    description: str = ""
    training_summary: str = ""
    dataset_summary: str = ""
    evaluation_results: str = ""
    usage_examples: str = ""
    benchmarks: str = ""
    limitations: str = ""
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "base_model": self.base_model,
            "author": self.author,
            "license": self.license,
            "language": self.language,
            "tags": self.tags,
            "description": self.description,
            "training_summary": self.training_summary,
            "dataset_summary": self.dataset_summary,
            "evaluation_results": self.evaluation_results,
            "usage_examples": self.usage_examples,
            "benchmarks": self.benchmarks,
            "limitations": self.limitations,
            "generated_at": self.generated_at,
        }

    def to_markdown(self) -> str:
        lines = [f"# {self.model_name}\n"]
        lines.append(f"**Version:** {self.model_version}")
        lines.append(f"**Base Model:** {self.base_model}")
        lines.append(f"**Author:** {self.author}")
        lines.append(f"**License:** {self.license}")
        lines.append(f"**Language:** {', '.join(self.language)}")
        lines.append(f"**Tags:** {', '.join(self.tags)}")
        lines.append("")
        if self.description:
            lines.append("## Description\n")
            lines.append(self.description)
            lines.append("")
        if self.training_summary:
            lines.append("## Training Summary\n")
            lines.append(self.training_summary)
            lines.append("")
        if self.dataset_summary:
            lines.append("## Dataset Summary\n")
            lines.append(self.dataset_summary)
            lines.append("")
        if self.evaluation_results:
            lines.append("## Evaluation Results\n")
            lines.append(self.evaluation_results)
            lines.append("")
        if self.usage_examples:
            lines.append("## Usage\n")
            lines.append(self.usage_examples)
            lines.append("")
        if self.benchmarks:
            lines.append("## Benchmarks\n")
            lines.append(self.benchmarks)
            lines.append("")
        if self.limitations:
            lines.append("## Limitations\n")
            lines.append(self.limitations)
            lines.append("")
        lines.append(f"---\n*Generated at: {self.generated_at}*")
        return "\n".join(lines)


class ModelCardGenerator:
    def __init__(self, config: Optional[ModelCardConfig] = None):
        self.config = config or ModelCardConfig()
        self.card = ModelCard(
            model_name=self.config.model_name,
            model_version=self.config.model_version,
            base_model=self.config.base_model,
            author=self.config.author,
            license=self.config.license,
            language=self.config.language,
            tags=self.config.tags,
            generated_at=datetime.utcnow().isoformat(),
        )

    def set_description(self, text: str):
        self.card.description = text

    def set_training_summary(self, summary: str):
        self.card.training_summary = summary

    def set_dataset_summary(self, summary: str):
        self.card.dataset_summary = summary

    def set_evaluation_results(self, results: str):
        self.card.evaluation_results = results

    def set_usage_examples(self, examples: str):
        self.card.usage_examples = examples

    def set_benchmarks(self, benchmarks: str):
        self.card.benchmarks = benchmarks

    def set_limitations(self, text: str):
        self.card.limitations = text

    def generate_default(self) -> ModelCard:
        self.card.description = (
            f"{self.config.model_name} is a fine-tuned SLM for DevOps and RPA automation tasks. "
            f"Built on {self.config.base_model}, it supports planning, IR generation, workflow repair, "
            "backend translation, and tool selection across CloudSlang, UiPath, Camunda, Temporal, and LangGraph."
        )
        self.card.usage_examples = (
            "```python\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
            f'model = AutoModelForCausalLM.from_pretrained("{self.config.model_name}")\n'
            f'tokenizer = AutoTokenizer.from_pretrained("{self.config.model_name}")\n\n'
            'prompt = "Generate a CloudSlang workflow for EC2 deployment"\n'
            'inputs = tokenizer(prompt, return_tensors="pt")\n'
            "outputs = model.generate(**inputs, max_new_tokens=512)\n"
            "print(tokenizer.decode(outputs[0], skip_special_tokens=True))\n"
            "```"
        )
        self.card.limitations = (
            "- Limited to DevOps and RPA domains\n"
            "- May produce incorrect or unsafe workflows\n"
            "- Output should always be validated before production use\n"
            "- Resource usage depends on model size and quantization\n"
            "- Fine-tuned on synthetic data; real-world performance may vary"
        )
        return self.card

    def save(self, output_dir: Optional[str] = None):
        out = output_dir or self.config.output_dir
        os.makedirs(out, exist_ok=True)
        readme_path = os.path.join(out, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(self.card.to_markdown())
        json_path = os.path.join(out, "model_card.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.card.to_dict(), f, indent=2)
        return readme_path, json_path

    def get_card(self) -> ModelCard:
        return self.card
