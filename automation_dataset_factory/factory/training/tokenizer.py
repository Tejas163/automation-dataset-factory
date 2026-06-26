import os
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TokenizerReport:
    model_name: str = ""
    vocab_size: int = 0
    max_length: int = 2048
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None
    special_tokens: Dict[str, Any] = field(default_factory=dict)
    total_tokens: int = 0
    total_texts: int = 0
    avg_tokens_per_text: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "special_tokens": self.special_tokens,
            "total_tokens": self.total_tokens,
            "total_texts": self.total_texts,
            "avg_tokens_per_text": round(self.avg_tokens_per_text, 2),
        }

    def to_markdown(self) -> str:
        lines = ["# Tokenizer Report\n"]
        lines.append(f"**Model:** {self.model_name}")
        lines.append(f"**Vocab Size:** {self.vocab_size}")
        lines.append(f"**Max Length:** {self.max_length}")
        lines.append(f"**BOS ID:** {self.bos_token_id}")
        lines.append(f"**EOS ID:** {self.eos_token_id}")
        lines.append(f"**PAD ID:** {self.pad_token_id}")
        lines.append("")
        lines.append("## Tokenization Stats")
        lines.append(f"- Total texts: {self.total_texts}")
        lines.append(f"- Total tokens: {self.total_tokens}")
        lines.append(f"- Avg tokens/text: {self.avg_tokens_per_text:.2f}")
        return "\n".join(lines)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())

    def save_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class TrainingTokenizer:
    def __init__(
        self,
        model_name_or_path: str = "microsoft/phi-2",
        max_length: int = 2048,
        add_bos: bool = True,
        add_eos: bool = True,
        padding_side: str = "right",
        truncation_side: str = "right",
    ):
        self.model_name_or_path = model_name_or_path
        self.max_length = max_length
        self.add_bos = add_bos
        self.add_eos = add_eos
        self._tokenizer = None
        self._use_hf = False
        self._load_tokenizer(padding_side, truncation_side)

    def _load_tokenizer(self, padding_side: str, truncation_side: str):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model_name_or_path)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = padding_side
            tok.truncation_side = truncation_side
            if hasattr(tok, "model_max_length") and self.max_length > tok.model_max_length:
                self.max_length = tok.model_max_length
            self._tokenizer = tok
            self._use_hf = True
        except Exception:
            self._tokenizer = None
            self._use_hf = False

    @property
    def tokenizer(self):
        if self._tokenizer is None and not self._use_hf:
            self._load_tokenizer("right", "right")
        return self._tokenizer

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        tok = self.tokenizer
        if tok is not None:
            return tok.encode(text, add_special_tokens=add_special_tokens)
        return self._word_tokenize(text)

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        tok = self.tokenizer
        if tok is not None:
            return tok(texts, add_special_tokens=True, truncation=True, max_length=self.max_length)["input_ids"]
        return [self._word_tokenize(t) for t in texts]

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        tok = self.tokenizer
        if tok is not None:
            return tok.decode(token_ids, skip_special_tokens=skip_special_tokens)
        return " ".join(str(t) for t in token_ids)

    def apply_chat_template(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
        tok = self.tokenizer
        if tok is not None and hasattr(tok, "apply_chat_template"):
            return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False)
        return self._default_chat_template(messages)

    def _default_chat_template(self, messages: List[Dict[str, str]]) -> str:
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

    def encode_chat(
        self,
        messages: List[Dict[str, str]],
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        text = self.apply_chat_template(messages, add_generation_prompt=False)
        ml = max_length or self.max_length
        tok = self.tokenizer
        if tok is not None:
            encoded = tok(
                text,
                truncation=True,
                max_length=ml,
                return_tensors=None,
                add_special_tokens=True,
            )
            return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        ids = self.encode(text)
        if len(ids) > ml:
            ids = ids[:ml]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def _word_tokenize(self, text: str) -> List[int]:
        words = re.findall(r'\w+|[^\w\s]', text, re.UNICODE)
        return [hash(w) & 0x7FFFFFFF for w in words]

    @property
    def vocab_size(self) -> int:
        tok = self.tokenizer
        if tok is not None:
            return len(tok)
        return 0

    @property
    def bos_token_id(self) -> Optional[int]:
        tok = self.tokenizer
        if tok is not None:
            return tok.bos_token_id
        return None

    @property
    def eos_token_id(self) -> Optional[int]:
        tok = self.tokenizer
        if tok is not None:
            return tok.eos_token_id
        return None

    @property
    def pad_token_id(self) -> Optional[int]:
        tok = self.tokenizer
        if tok is not None:
            return tok.pad_token_id
        return None

    @property
    def special_tokens(self) -> Dict[str, Any]:
        tok = self.tokenizer
        if tok is not None:
            return {
                "bos_token": str(tok.bos_token) if tok.bos_token else None,
                "eos_token": str(tok.eos_token) if tok.eos_token else None,
                "pad_token": str(tok.pad_token) if tok.pad_token else None,
                "unk_token": str(tok.unk_token) if tok.unk_token else None,
                "additional_special_tokens": tok.additional_special_tokens if hasattr(tok, "additional_special_tokens") else [],
            }
        return {}

    @property
    def chat_template(self) -> Optional[str]:
        tok = self.tokenizer
        if tok is not None:
            return getattr(tok, "chat_template", None)
        return None

    def get_report(self, texts_tokenized: int = 0, total_tokens: int = 0) -> TokenizerReport:
        return TokenizerReport(
            model_name=self.model_name_or_path,
            vocab_size=self.vocab_size,
            max_length=self.max_length,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            special_tokens=self.special_tokens,
            total_tokens=total_tokens,
            total_texts=texts_tokenized,
            avg_tokens_per_text=(total_tokens / max(texts_tokenized, 1)),
        )
