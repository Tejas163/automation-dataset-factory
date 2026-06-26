import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


QUANTIZATION_TYPES = ["4bit", "8bit", "fp16", "bf16"]


@dataclass
class QuantizationConfig:
    output_dir: str = "quantized"
    quant_type: str = "4bit"
    use_awq: bool = False
    use_gptq: bool = False
    use_bitsandbytes: bool = True
    double_quant: bool = True
    quant_type_4bit: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    use_fp16_cpu: bool = False


@dataclass
class QuantizationResult:
    output_path: str
    quant_type: str
    original_size_bytes: int = 0
    quantized_size_bytes: int = 0
    compression_ratio: float = 0.0
    validation_passed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "quant_type": self.quant_type,
            "original_size_bytes": self.original_size_bytes,
            "quantized_size_bytes": self.quantized_size_bytes,
            "compression_ratio": round(self.compression_ratio, 2),
            "validation_passed": self.validation_passed,
        }


class Quantizer:
    def __init__(self, config: Optional[QuantizationConfig] = None):
        self.config = config or QuantizationConfig()

    def quantize(self, model, tokenizer) -> QuantizationResult:
        os.makedirs(self.config.output_dir, exist_ok=True)
        original_size = self._estimate_model_size(model)
        qtype = self.config.quant_type.lower()

        if qtype == "4bit":
            quantized = self._quantize_4bit(model)
        elif qtype == "8bit":
            quantized = self._quantize_8bit(model)
        elif qtype == "fp16":
            quantized = self._quantize_fp16(model)
        elif qtype == "bf16":
            quantized = self._quantize_bf16(model)
        else:
            raise ValueError(f"Unsupported quantization type: {qtype}. Use: {QUANTIZATION_TYPES}")

        quantized.save_pretrained(self.config.output_dir)
        tokenizer.save_pretrained(self.config.output_dir)

        quantized_size = self._get_dir_size(self.config.output_dir)
        compression = original_size / max(quantized_size, 1)

        return QuantizationResult(
            output_path=self.config.output_dir,
            quant_type=qtype,
            original_size_bytes=original_size,
            quantized_size_bytes=quantized_size,
            compression_ratio=compression,
        )

    def _quantize_4bit(self, model):
        try:
            import torch
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.config.quant_type_4bit,
                bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
                bnb_4bit_use_double_quant=self.config.double_quant,
            )
            model.config.update({"quantization_config": bnb_config.to_dict()})
            return model
        except ImportError:
            return model.half()

    def _quantize_8bit(self, model):
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            model.config.update({"quantization_config": bnb_config.to_dict()})
            return model
        except ImportError:
            return model.half()

    def _quantize_fp16(self, model):
        return model.half()

    def _quantize_bf16(self, model):
        try:
            import torch
            return model.to(torch.bfloat16)
        except Exception:
            return model

    def _estimate_model_size(self, model) -> int:
        try:
            import torch
            param_size = sum(p.numel() * p.element_size() for p in model.parameters())
            buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
            return param_size + buffer_size
        except Exception:
            return 0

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

    def save_result(self, result: QuantizationResult, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
