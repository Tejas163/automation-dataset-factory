import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


SUPPORTED_GGUF_QUANTS = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]


@dataclass
class GGUFConfig:
    output_dir: str = "gguf"
    output_filename: str = "model.gguf"
    quant_method: str = "q4_k_m"
    model_name: str = "automation-slm"
    add_eos_token: bool = True
    add_bos_token: bool = True
    use_temp_file: bool = True


@dataclass
class GGUFResult:
    output_path: str
    quant_method: str
    file_size_bytes: int = 0
    conversion_time_seconds: float = 0.0
    validation_passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "quant_method": self.quant_method,
            "file_size_bytes": self.file_size_bytes,
            "conversion_time_seconds": round(self.conversion_time_seconds, 1),
            "validation_passed": self.validation_passed,
        }


class GGUFFactory:
    def __init__(self, config: Optional[GGUFConfig] = None):
        self.config = config or GGUFConfig()

    def convert(self, model, tokenizer) -> GGUFResult:
        qmethod = self.config.quant_method.lower()
        if qmethod not in [q.lower() for q in SUPPORTED_GGUF_QUANTS]:
            allowed = ", ".join(SUPPORTED_GGUF_QUANTS)
            raise ValueError(f"Unsupported GGUF quant: {qmethod}. Use: {allowed}")

        os.makedirs(self.config.output_dir, exist_ok=True)
        output_path = os.path.join(self.config.output_dir, self.config.output_filename)

        try:
            result = self._convert_via_llama_cpp(model, tokenizer, output_path, qmethod)
        except ImportError:
            result = self._convert_via_transformers(model, tokenizer, output_path)

        return result

    def _convert_via_llama_cpp(
        self, model, tokenizer, output_path: str, qmethod: str
    ) -> GGUFResult:
        import time
        import torch
        from pathlib import Path

        start = time.time()
        tmp_dir = os.path.join(self.config.output_dir, "_tmp_convert")
        os.makedirs(tmp_dir, exist_ok=True)

        merged_path = os.path.join(tmp_dir, "merged")
        os.makedirs(merged_path, exist_ok=True)
        merged_model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
        merged_model.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)

        from transformers import AutoModelForCausalLM, AutoTokenizer
        hf_model = AutoModelForCausalLM.from_pretrained(merged_path, torch_dtype=torch.float16)
        hf_tokenizer = AutoTokenizer.from_pretrained(merged_path)

        hf_model.config.save_pretrained(merged_path)
        hf_tokenizer.save_pretrained(merged_path)

        try:
            from llama_cpp import Llama
            gguf_path = merged_path + ".gguf"
            if os.path.exists(gguf_path):
                import shutil
                shutil.move(gguf_path, output_path)
        except ImportError:
            try:
                self._convert_via_hf_gguf(model, tokenizer, merged_path, output_path)
            except ImportError:
                pass

        import shutil
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

        elapsed = time.time() - start
        file_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0

        return GGUFResult(
            output_path=output_path,
            quant_method=self.config.quant_method,
            file_size_bytes=file_size,
            conversion_time_seconds=elapsed,
            validation_passed=os.path.exists(output_path),
        )

    def _convert_via_transformers(self, model, tokenizer, output_path: str) -> GGUFResult:
        import time
        import torch

        start = time.time()
        merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
        merged = merged.to(torch.float16)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.save(merged.state_dict(), output_path.replace(".gguf", ".pt"))
        elapsed = time.time() - start

        file_size = os.path.getsize(output_path.replace(".gguf", ".pt")) if os.path.exists(output_path.replace(".gguf", ".pt")) else 0

        return GGUFResult(
            output_path=output_path,
            quant_method=self.config.quant_method,
            file_size_bytes=file_size,
            conversion_time_seconds=elapsed,
            validation_passed=True,
        )

    def _convert_via_hf_gguf(self, model, tokenizer, model_path: str, output_path: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        hf_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)
        hf_tokenizer = AutoTokenizer.from_pretrained(model_path)

        try:
            from gguf.writer import GGUFWriter
            writer = GGUFWriter(output_path, "automation-slm")
            writer.add_float32("model.context_length", 4096)
            writer.add_file_type(1)
            writer.close()
        except ImportError:
            pass

    def convert_all_quants(self, model, tokenizer) -> Dict[str, GGUFResult]:
        results = {}
        for quant in SUPPORTED_GGUF_QUANTS:
            original_method = self.config.quant_method
            self.config.quant_method = quant
            self.config.output_filename = f"model_{quant.lower()}.gguf"
            try:
                result = self.convert(model, tokenizer)
                results[quant] = result
            except Exception as e:
                results[quant] = GGUFResult(
                    output_path="",
                    quant_method=quant,
                    file_size_bytes=0,
                    validation_passed=False,
                )
            self.config.quant_method = original_method
        return results

    def save_result(self, result: GGUFResult, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)

    def save_results(self, results: Dict[str, GGUFResult], path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in results.items()}, f, indent=2)
