import json
import os
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Iterator


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    num_tokens: int
    generation_time_ms: float
    tokens_per_second: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "num_tokens": self.num_tokens,
            "generation_time_ms": round(self.generation_time_ms, 1),
            "tokens_per_second": round(self.tokens_per_second, 1),
        }


@dataclass
class InferenceConfig:
    max_new_tokens: int = 512
    max_length: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 50
    repetition_penalty: float = 1.0
    do_sample: bool = False
    num_beams: int = 1
    batch_size: int = 1
    use_cache: bool = True
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None


class InferenceEngine:
    def __init__(self, config: Optional[InferenceConfig] = None):
        self.config = config or InferenceConfig()
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def load(self, model, tokenizer):
        self._model = model
        self._tokenizer = tokenizer

    def load_from_checkpoint(self, checkpoint_path: str, use_4bit: bool = True):
        try:
            from unsloth import FastLanguageModel
            import torch
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=checkpoint_path,
                max_seq_length=self.config.max_length,
                dtype=None,
                load_in_4bit=use_4bit,
                device_map="auto",
            )
            FastLanguageModel.for_inference(model)
            self._model = model
            self._tokenizer = tokenizer
            return model, tokenizer
        except ImportError:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            model.eval()
            self._model = model
            self._tokenizer = tokenizer
            return model, tokenizer

    def generate(self, prompt: str, **kwargs) -> GenerationResult:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() or load_from_checkpoint() first.")

        with self._lock:
            cfg = {**self.config.__dict__, **kwargs}

            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg["max_length"])
            import torch
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            pad_id = cfg.get("pad_token_id") or self._tokenizer.pad_token_id or self._tokenizer.eos_token_id
            eos_id = cfg.get("eos_token_id") or self._tokenizer.eos_token_id

            start = time.time()
            with torch.no_grad():
                gen = self._model.generate(
                    **inputs,
                    max_new_tokens=cfg["max_new_tokens"],
                    temperature=cfg["temperature"] if cfg["temperature"] > 0 else 1.0,
                    top_p=cfg["top_p"],
                    top_k=cfg["top_k"],
                    repetition_penalty=cfg["repetition_penalty"],
                    do_sample=cfg["do_sample"] or cfg["temperature"] > 0,
                    num_beams=cfg["num_beams"],
                    use_cache=cfg["use_cache"],
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            elapsed = (time.time() - start) * 1000

            input_len = inputs["input_ids"].shape[1]
            gen_ids = gen[0][input_len:].tolist()
            gen_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)

            num_tokens = len(gen_ids)
            tokens_per_second = num_tokens / max(elapsed / 1000, 0.001)

            return GenerationResult(
                text=gen_text.strip(),
                token_ids=gen_ids,
                num_tokens=num_tokens,
                generation_time_ms=elapsed,
                tokens_per_second=tokens_per_second,
            )

    def stream_generate(self, prompt: str, **kwargs) -> Iterator[str]:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded.")

        cfg = {**self.config.__dict__, **kwargs}
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=cfg["max_length"])
        import torch
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        pad_id = cfg.get("pad_token_id") or self._tokenizer.pad_token_id or self._tokenizer.eos_token_id

        from transformers import TextStreamer
        streamer = TextStreamer(self._tokenizer, skip_prompt=True)

        self._model.generate(
            **inputs,
            max_new_tokens=cfg["max_new_tokens"],
            temperature=cfg["temperature"] if cfg["temperature"] > 0 else 1.0,
            top_p=cfg["top_p"],
            do_sample=cfg["do_sample"] or cfg["temperature"] > 0,
            pad_token_id=pad_id,
            streamer=streamer,
            use_cache=cfg["use_cache"],
        )

    def batch_generate(self, prompts: List[str], **kwargs) -> List[GenerationResult]:
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, **kwargs))
        return results

    def chat(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> GenerationResult:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded.")

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=add_generation_prompt, tokenize=False
            )
        else:
            prompt = self._build_default_chat(messages)

        return self.generate(prompt, **kwargs)

    def instruction(self, instruction: str, input_text: str = "", **kwargs) -> GenerationResult:
        if input_text:
            prompt = f"Instruction:\n{instruction}\n\nInput:\n{input_text}\n\nResponse:\n"
        else:
            prompt = f"Instruction:\n{instruction}\n\nResponse:\n"
        return self.generate(prompt, **kwargs)

    def benchmark_latency(self, prompts: List[str], num_runs: int = 3) -> Dict[str, float]:
        latencies = []
        total_tokens = 0
        for prompt in prompts:
            for _ in range(num_runs):
                result = self.generate(prompt)
                latencies.append(result.generation_time_ms)
                total_tokens += result.num_tokens

        total_time = sum(latencies)
        return {
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
            "min_latency_ms": min(latencies) if latencies else 0,
            "max_latency_ms": max(latencies) if latencies else 0,
            "total_tokens_generated": total_tokens,
            "tokens_per_second": (total_tokens / max(total_time / 1000, 0.001)) if total_time > 0 else 0,
            "num_runs": len(latencies),
        }

    def _build_default_chat(self, messages: List[Dict[str, str]]) -> str:
        result = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                result.append(f"System: {content}\n")
            elif role == "user":
                result.append(f"User: {content}\n")
            elif role == "assistant":
                result.append(f"Assistant: {content}\n")
            else:
                result.append(f"{content}\n")
        return "".join(result).strip()

    def memory_usage(self) -> Dict[str, float]:
        import torch
        if not torch.cuda.is_available():
            return {"device": "cpu", "memory_gb": 0.0}
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        return {
            "device": "cuda",
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None
