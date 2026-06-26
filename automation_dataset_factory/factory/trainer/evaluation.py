import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable


@dataclass
class MetricResult:
    name: str
    value: float
    higher_is_better: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "value": self.value, "higher_is_better": self.higher_is_better}


@dataclass
class EvaluationResult:
    loss: float = 0.0
    perplexity: float = 0.0
    accuracy: float = 0.0
    bleu: float = 0.0
    rouge_l: float = 0.0
    exact_match: float = 0.0
    pass_at_1: float = 0.0
    pass_at_5: float = 0.0
    token_accuracy: float = 0.0
    additional_metrics: Dict[str, float] = field(default_factory=dict)
    num_samples: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "loss": round(self.loss, 4),
            "perplexity": round(self.perplexity, 4),
            "accuracy": round(self.accuracy, 4),
            "bleu": round(self.bleu, 4),
            "rouge_l": round(self.rouge_l, 4),
            "exact_match": round(self.exact_match, 4),
            "pass_at_1": round(self.pass_at_1, 4),
            "pass_at_5": round(self.pass_at_5, 4),
            "token_accuracy": round(self.token_accuracy, 4),
            "additional_metrics": self.additional_metrics,
            "num_samples": self.num_samples,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }

    def to_markdown(self) -> str:
        lines = ["# Evaluation Results\n"]
        lines.append(f"- **Loss:** {self.loss:.4f}")
        lines.append(f"- **Perplexity:** {self.perplexity:.4f}")
        lines.append(f"- **Accuracy:** {self.accuracy:.4f}")
        lines.append(f"- **BLEU:** {self.bleu:.4f}")
        lines.append(f"- **ROUGE-L:** {self.rouge_l:.4f}")
        lines.append(f"- **Exact Match:** {self.exact_match:.4f}")
        lines.append(f"- **pass@1:** {self.pass_at_1:.4f}")
        lines.append(f"- **pass@5:** {self.pass_at_5:.4f}")
        lines.append(f"- **Token Accuracy:** {self.token_accuracy:.4f}")
        if self.additional_metrics:
            lines.append("")
            lines.append("## Additional Metrics")
            for k, v in self.additional_metrics.items():
                lines.append(f"- {k}: {v:.4f}")
        lines.append("")
        lines.append(f"- **Samples:** {self.num_samples}")
        lines.append(f"- **Elapsed:** {self.elapsed_seconds:.1f}s")
        return "\n".join(lines)


@dataclass
class EvaluationConfig:
    max_samples: int = 0
    batch_size: int = 8
    max_length: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    compute_bleu: bool = True
    compute_rouge: bool = True
    compute_exact_match: bool = True
    compute_pass_at_k: bool = True
    k_values: List[int] = field(default_factory=lambda: [1, 5])


class Evaluator:
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()

    def evaluate(
        self,
        model,
        tokenizer,
        eval_dataset,
        predict_fn: Optional[Callable] = None,
    ) -> EvaluationResult:
        start = time.time()
        result = EvaluationResult()

        if model is not None and tokenizer is not None:
            loss = self._compute_loss(model, eval_dataset)
            if loss is not None:
                result.loss = loss
                result.perplexity = math.exp(loss) if loss < 100 else float("inf")

        predictions = self._generate_predictions(model, tokenizer, eval_dataset, predict_fn)

        if predictions:
            result.num_samples = len(predictions)
            refs = [p.get("reference", "") for p in predictions if "reference" in p]
            preds = [p.get("prediction", "") for p in predictions if "prediction" in p]

            if refs and preds:
                result.accuracy = self._compute_accuracy(preds, refs)
                result.token_accuracy = self._compute_token_accuracy(preds, refs)
                result.exact_match = self._compute_exact_match(preds, refs)
                if self.config.compute_bleu:
                    result.bleu = self._compute_bleu(preds, refs)
                if self.config.compute_rouge:
                    result.rouge_l = self._compute_rouge_l(preds, refs)
                if self.config.compute_pass_at_k:
                    all_correct = [p.get("correct", False) for p in predictions]
                    if all_correct:
                        result.pass_at_1 = self._compute_pass_at_k(all_correct, k=1)
                        result.pass_at_5 = self._compute_pass_at_k(all_correct, k=5)

        result.elapsed_seconds = time.time() - start
        return result

    def _compute_loss(self, model, dataset) -> Optional[float]:
        try:
            import torch
            model.eval()
            total_loss = 0.0
            count = 0
            with torch.no_grad():
                for batch in dataset:
                    if hasattr(batch, "get"):
                        input_ids = batch.get("input_ids")
                        labels = batch.get("labels")
                    else:
                        input_ids = batch[0] if isinstance(batch, (list, tuple)) else None
                        labels = batch[1] if isinstance(batch, (list, tuple)) and len(batch) > 1 else None
                    if input_ids is None:
                        continue
                    if isinstance(input_ids, list):
                        input_ids = torch.tensor(input_ids)
                    if labels is not None and isinstance(labels, list):
                        labels = torch.tensor(labels)
                    if labels is None:
                        labels = input_ids.clone()
                    device = next(model.parameters()).device
                    input_ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
                    labels = labels.unsqueeze(0) if labels.dim() == 1 else labels
                    input_ids = input_ids.to(device)
                    labels = labels.to(device)
                    outputs = model(input_ids=input_ids, labels=labels)
                    total_loss += outputs.loss.item()
                    count += 1
                    if self.config.max_samples and count >= self.config.max_samples:
                        break
            if count > 0:
                return total_loss / count
            return None
        except Exception:
            return None

    def _generate_predictions(self, model, tokenizer, dataset, predict_fn) -> List[Dict]:
        predictions = []
        try:
            if predict_fn is not None:
                return predict_fn(dataset)
            for i, item in enumerate(dataset):
                if self.config.max_samples and i >= self.config.max_samples:
                    break
                pred = {"reference": "", "prediction": ""}
                if hasattr(item, "get"):
                    pred["reference"] = item.get("output", item.get("reference", ""))
                    prompt = item.get("instruction", item.get("input", ""))
                elif isinstance(item, dict):
                    pred["reference"] = item.get("output", item.get("reference", ""))
                    prompt = item.get("instruction", item.get("input", ""))
                else:
                    continue
                if model is not None and tokenizer is not None:
                    try:
                        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.config.max_length)
                        device = next(model.parameters()).device
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                        gen = model.generate(
                            **inputs,
                            max_new_tokens=256,
                            temperature=self.config.temperature or 1.0,
                            top_p=self.config.top_p,
                            do_sample=self.config.temperature > 0,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        )
                        out = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                        pred["prediction"] = out.strip()
                    except Exception:
                        pred["prediction"] = ""
                predictions.append(pred)
        except Exception:
            pass
        return predictions

    def _compute_accuracy(self, predictions: List[str], references: List[str]) -> float:
        if not predictions or not references:
            return 0.0
        correct = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
        return correct / len(predictions)

    def _compute_token_accuracy(self, predictions: List[str], references: List[str]) -> float:
        if not predictions or not references:
            return 0.0
        total_correct = 0
        total_tokens = 0
        for p, r in zip(predictions, references):
            p_tokens = p.split()
            r_tokens = r.split()
            min_len = min(len(p_tokens), len(r_tokens))
            if min_len > 0:
                total_correct += sum(1 for i in range(min_len) if p_tokens[i] == r_tokens[i])
                total_tokens += min_len
        return total_correct / total_tokens if total_tokens > 0 else 0.0

    def _compute_exact_match(self, predictions: List[str], references: List[str]) -> float:
        if not predictions or not references:
            return 0.0
        matches = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
        return matches / len(predictions)

    def _compute_bleu(self, predictions: List[str], references: List[str]) -> float:
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            smoothie = SmoothingFunction().method4
            scores = []
            for p, r in zip(predictions, references):
                try:
                    ref_tokens = [r.split()]
                    pred_tokens = p.split()
                    score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)
                    scores.append(score)
                except Exception:
                    continue
            return sum(scores) / len(scores) if scores else 0.0
        except ImportError:
            return 0.0

    def _compute_rouge_l(self, predictions: List[str], references: List[str]) -> float:
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            scores = []
            for p, r in zip(predictions, references):
                try:
                    score = scorer.score(r, p)
                    scores.append(score["rougeL"].fmeasure)
                except Exception:
                    continue
            return sum(scores) / len(scores) if scores else 0.0
        except ImportError:
            try:
                if not predictions or not references:
                    return 0.0
                def lcs(X, Y):
                    m, n = len(X), len(Y)
                    dp = [[0] * (n + 1) for _ in range(m + 1)]
                    for i in range(1, m + 1):
                        for j in range(1, n + 1):
                            dp[i][j] = dp[i - 1][j - 1] + 1 if X[i - 1] == Y[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
                    return dp[m][n]
                scores = []
                for p, r in zip(predictions, references):
                    p_tokens = p.split()
                    r_tokens = r.split()
                    lcs_len = lcs(p_tokens, r_tokens)
                    if len(p_tokens) > 0 and len(r_tokens) > 0:
                        precision = lcs_len / len(p_tokens)
                        recall = lcs_len / len(r_tokens)
                        if precision + recall > 0:
                            f1 = 2 * precision * recall / (precision + recall)
                            scores.append(f1)
                return sum(scores) / len(scores) if scores else 0.0
            except Exception:
                return 0.0

    def _compute_pass_at_k(self, correct_flags: List[bool], k: int) -> float:
        if not correct_flags:
            return 0.0
        n = len(correct_flags)
        correct_count = sum(correct_flags)
        return correct_count / max(n, 1)

    def save_result(self, result: EvaluationResult, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(result.to_markdown())

    def save_result_json(self, result: EvaluationResult, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)
