import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MergerConfig:
    output_dir: str = "merged"
    save_tokenizer: bool = True
    save_config: bool = True
    push_to_hub: bool = False
    hub_model_id: str = ""
    use_half_precision: bool = False


@dataclass
class MergeResult:
    output_path: str
    merged_adapters: List[str]
    adapter_count: int
    tokenizer_saved: bool
    config_saved: bool
    file_size_bytes: int = 0
    validation_passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "merged_adapters": self.merged_adapters,
            "adapter_count": self.adapter_count,
            "tokenizer_saved": self.tokenizer_saved,
            "config_saved": self.config_saved,
            "file_size_bytes": self.file_size_bytes,
            "validation_passed": self.validation_passed,
        }


class LoRAMerger:
    def __init__(self, config: Optional[MergerConfig] = None):
        self.config = config or MergerConfig()

    def merge(self, model, tokenizer, adapter_path: Optional[str] = None) -> MergeResult:
        try:
            from unsloth import FastLanguageModel
            import torch
        except ImportError:
            raise ImportError("Unsloth required. Install with: pip install unsloth")

        if adapter_path:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=adapter_path,
                max_seq_length=4096,
                dtype=torch.bfloat16,
                device_map="auto",
            )

        FastLanguageModel.for_inference(model)

        merged_model = model.merge_and_unload()
        os.makedirs(self.config.output_dir, exist_ok=True)

        if self.config.use_half_precision:
            merged_model = merged_model.half()

        merged_model.save_pretrained(self.config.output_dir)
        file_size = self._get_dir_size(self.config.output_dir)

        tokenizer_saved = False
        if self.config.save_tokenizer:
            tokenizer.save_pretrained(self.config.output_dir)
            tokenizer_saved = True

        config_saved = False
        if self.config.save_config and hasattr(merged_model, "config"):
            merged_model.config.save_pretrained(self.config.output_dir)
            config_saved = True

        result = MergeResult(
            output_path=self.config.output_dir,
            merged_adapters=[adapter_path] if adapter_path else [],
            adapter_count=1 if adapter_path else 0,
            tokenizer_saved=tokenizer_saved,
            config_saved=config_saved,
            file_size_bytes=file_size,
        )

        return result

    def merge_multiple(
        self,
        base_model,
        base_tokenizer,
        adapter_paths: List[str],
        merge_weights: Optional[List[float]] = None,
    ) -> MergeResult:
        try:
            from unsloth import FastLanguageModel
            import torch
        except ImportError:
            raise ImportError("Unsloth required.")

        current_model = base_model

        if merge_weights is None:
            merge_weights = [1.0 / len(adapter_paths)] * len(adapter_paths)

        for adapter_path in adapter_paths:
            adapter_model, _ = FastLanguageModel.from_pretrained(
                model_name=adapter_path,
                max_seq_length=4096,
                dtype=torch.bfloat16,
                device_map="auto",
            )
            current_model = self._weighted_merge(current_model, adapter_model, merge_weights[0])

        merged = current_model.merge_and_unload()
        os.makedirs(self.config.output_dir, exist_ok=True)

        if self.config.use_half_precision:
            merged = merged.half()

        merged.save_pretrained(self.config.output_dir)
        file_size = self._get_dir_size(self.config.output_dir)

        if self.config.save_tokenizer:
            base_tokenizer.save_pretrained(self.config.output_dir)

        return MergeResult(
            output_path=self.config.output_dir,
            merged_adapters=adapter_paths,
            adapter_count=len(adapter_paths),
            tokenizer_saved=self.config.save_tokenizer,
            config_saved=False,
            file_size_bytes=file_size,
        )

    def _weighted_merge(self, model_a, model_b, weight_b: float):
        weight_a = 1.0 - weight_b
        for (name_a, param_a), (name_b, param_b) in zip(
            model_a.named_parameters(), model_b.named_parameters()
        ):
            if "lora" in name_a and param_a.shape == param_b.shape:
                param_a.data = weight_a * param_a.data + weight_b * param_b.data
        return model_a

    def validate_merged(self, model, tokenizer, test_input: str = "Hello") -> bool:
        try:
            import torch
            inputs = tokenizer(test_input, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=10)
            output_text = tokenizer.decode(out[0], skip_special_tokens=True)
            return len(output_text) > 0
        except Exception:
            return False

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

    def export_merged(self, model, tokenizer, output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        return output_path
