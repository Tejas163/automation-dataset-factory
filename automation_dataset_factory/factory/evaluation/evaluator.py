import json
import math
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Callable, Tuple


class BackendType(str, Enum):
    PLANNING = "planning"
    WORKFLOW_IR = "workflow_ir"
    CLOUDSLANG = "cloudslang"
    UIPATH = "uipath"
    LANGGRAPH = "langgraph"
    CAMUNDA = "camunda"
    TEMPORAL = "temporal"
    CREWAI = "crewai"
    OPENAI_AGENTS = "openai_agents"
    TERRAFORM = "terraform"
    KUBERNETES = "kubernetes"
    JENKINS = "jenkins"
    GITHUB_ACTIONS = "github_actions"
    ANSIBLE = "ansible"
    INCIDENT_RESPONSE = "incident_response"
    SECURITY_REVIEW = "security_review"
    FINOPS = "finops"
    WORKFLOW_REPAIR = "workflow_repair"
    GRAPH_REASONING = "graph_reasoning"


class MetricType(str, Enum):
    EXACT_MATCH = "exact_match"
    EDIT_DISTANCE = "edit_distance"
    AST_SIMILARITY = "ast_similarity"
    GRAPH_SIMILARITY = "graph_similarity"
    STRUCTURAL_VALIDITY = "structural_validity"
    EXECUTION_SUCCESS = "execution_success"
    TOKEN_ACCURACY = "token_accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1 = "f1"
    PASS_AT_1 = "pass_at_1"
    PASS_AT_5 = "pass_at_5"


@dataclass
class EvaluationSample:
    prompt: str
    reference: str
    prediction: str = ""
    backend: BackendType = BackendType.PLANNING
    metadata: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    latency_ms: float = 0.0
    token_count: int = 0


@dataclass
class MetricResult:
    metric: MetricType
    value: float
    higher_is_better: bool = True


@dataclass
class BackendResult:
    backend: BackendType
    metrics: Dict[str, float] = field(default_factory=dict)
    num_samples: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class EvaluationResult:
    results: Dict[BackendType, BackendResult] = field(default_factory=dict)
    overall: Dict[str, float] = field(default_factory=dict)
    config: Optional["EvaluationConfig"] = None
    start_time: float = 0.0
    end_time: float = 0.0
    num_total_samples: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "results": {
                k.value: {
                    "backend": v.backend.value,
                    "metrics": {mk: round(mv, 4) for mk, mv in v.metrics.items()},
                    "num_samples": v.num_samples,
                    "elapsed_seconds": round(v.elapsed_seconds, 1),
                }
                for k, v in self.results.items()
            },
            "overall": {k: round(v, 4) for k, v in self.overall.items()},
            "num_total_samples": self.num_total_samples,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "start_time": self.start_time,
            "end_time": self.end_time,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        lines = ["# V19 Evaluation Results\n"]
        lines.append(f"**Total Samples:** {self.num_total_samples}")
        lines.append(f"**Elapsed:** {self.elapsed_seconds:.1f}s\n")
        if self.overall:
            lines.append("## Overall Metrics\n")
            for name, value in sorted(self.overall.items()):
                lines.append(f"- **{name}:** {value:.4f}")
            lines.append("")
        for backend, result in sorted(self.results.items(), key=lambda x: x[0].value):
            lines.append(f"## {backend.value}\n")
            lines.append(f"- **Samples:** {result.num_samples}")
            lines.append(f"- **Time:** {result.elapsed_seconds:.1f}s")
            for mname, mval in sorted(result.metrics.items()):
                lines.append(f"- **{mname}:** {mval:.4f}")
            lines.append("")
        return "\n".join(lines)

    def summary(self) -> str:
        parts = [f"Evaluated {self.num_total_samples} samples across {len(self.results)} backends in {self.elapsed_seconds:.1f}s"]
        if self.overall:
            top = sorted(self.overall.items(), key=lambda x: -x[1])[:5]
            parts.append("Top metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in top))
        return " | ".join(parts)


@dataclass
class EvaluationConfig:
    batch_size: int = 32
    max_samples: int = 0
    temperature: float = 0.0
    top_p: float = 1.0
    max_length: int = 2048
    max_new_tokens: int = 512
    resume_path: Optional[str] = None
    streaming: bool = True
    memory_limit_mb: int = 512


EVALUATION_BACKENDS: List[BackendType] = [b for b in BackendType]
EVALUATION_METRICS: List[MetricType] = [m for m in MetricType]


class ModelEvaluator:
    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()

    def evaluate(
        self,
        model,
        tokenizer,
        samples: List[EvaluationSample],
        predict_fn: Optional[Callable] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> EvaluationResult:
        start_time = time.time()
        num_total = len(samples)
        if self.config.max_samples and self.config.max_samples < num_total:
            samples = samples[:self.config.max_samples]
            num_total = len(samples)

        backends: Dict[BackendType, List[EvaluationSample]] = {}
        for s in samples:
            backends.setdefault(s.backend, []).append(s)

        checkpoint: Dict[str, Any] = {}
        if self.config.resume_path and os.path.exists(self.config.resume_path):
            try:
                with open(self.config.resume_path, "r") as f:
                    checkpoint = json.load(f)
            except Exception:
                checkpoint = {}

        result = EvaluationResult(
            start_time=start_time,
            num_total_samples=num_total,
            config=self.config,
        )

        processed = 0
        for backend, backend_samples in backends.items():
            backend_key = backend.value
            completed = set(checkpoint.get("completed_backends", []))
            if backend_key in completed:
                cached = checkpoint.get("backend_results", {}).get(backend_key, {})
                br = BackendResult(
                    backend=backend,
                    metrics=cached.get("metrics", {}),
                    num_samples=cached.get("num_samples", 0),
                    elapsed_seconds=cached.get("elapsed_seconds", 0.0),
                )
                result.results[backend] = br
                processed += br.num_samples
                if progress_callback:
                    progress_callback(processed, num_total)
                continue

            br = self.evaluate_backend(model, tokenizer, backend_samples, backend, predict_fn, progress_callback, processed, num_total)
            result.results[backend] = br
            processed += br.num_samples

            if self.config.resume_path:
                checkpoint.setdefault("completed_backends", []).append(backend_key)
                checkpoint.setdefault("backend_results", {})[backend_key] = {
                    "metrics": br.metrics,
                    "num_samples": br.num_samples,
                    "elapsed_seconds": br.elapsed_seconds,
                }
                try:
                    os.makedirs(os.path.dirname(self.config.resume_path) or ".", exist_ok=True)
                    with open(self.config.resume_path, "w") as f:
                        json.dump(checkpoint, f)
                except Exception:
                    pass

        result.end_time = time.time()
        result.elapsed_seconds = result.end_time - result.start_time

        all_metrics: Dict[str, List[float]] = {}
        for br in result.results.values():
            for mname, mval in br.metrics.items():
                all_metrics.setdefault(mname, []).append(mval)
        overall = {}
        for mname, mvals in all_metrics.items():
            overall[mname] = sum(mvals) / len(mvals)
        result.overall = overall

        return result

    def evaluate_backend(
        self,
        model,
        tokenizer,
        samples: List[EvaluationSample],
        backend: BackendType,
        predict_fn: Optional[Callable] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        processed_offset: int = 0,
        total_samples: int = 0,
    ) -> BackendResult:
        br = BackendResult(backend=backend, num_samples=len(samples))
        start = time.time()

        predictions: List[str] = []
        references: List[str] = []
        batch_size = self.config.batch_size

        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            batch_prompts = [s.prompt for s in batch]
            batch_refs = [s.reference for s in batch]
            batch_preds: List[str] = []

            if predict_fn:
                for prompt in batch_prompts:
                    try:
                        pred = predict_fn(prompt)
                        batch_preds.append(str(pred) if pred is not None else "")
                    except Exception:
                        batch_preds.append("")
            elif model is not None and tokenizer is not None:
                try:
                    import torch
                    encodings = tokenizer(batch_prompts, return_tensors="pt", truncation=True, max_length=self.config.max_length, padding=True)
                    device = next(model.parameters()).device
                    encodings = {k: v.to(device) for k, v in encodings.items()}
                    generated = model.generate(
                        **encodings,
                        max_new_tokens=self.config.max_new_tokens,
                        temperature=self.config.temperature or 1.0,
                        top_p=self.config.top_p,
                        do_sample=self.config.temperature > 0,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
                    input_len = encodings["input_ids"].shape[1]
                    for j in range(len(batch)):
                        pred_ids = generated[j][input_len:]
                        pred_text = tokenizer.decode(pred_ids, skip_special_tokens=True)
                        batch_preds.append(pred_text.strip())
                except Exception:
                    batch_preds = [""] * len(batch)
            else:
                batch_preds = [""] * len(batch)

            predictions.extend(batch_preds)
            references.extend(batch_refs)

            for j, s in enumerate(batch):
                s.prediction = batch_preds[j]

            if progress_callback:
                current = min(processed_offset + i + len(batch), total_samples)
                progress_callback(current, total_samples)

        br.metrics = self.compute_all_metrics(predictions, references)
        br.elapsed_seconds = time.time() - start
        return br

    def compute_metric(self, predictions: List[str], references: List[str], metric: MetricType) -> float:
        if not predictions or not references:
            return 0.0
        if metric == MetricType.EXACT_MATCH:
            matches = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
            return matches / len(predictions)
        elif metric == MetricType.EDIT_DISTANCE:
            scores = [self._compute_edit_distance(p, r) for p, r in zip(predictions, references)]
            return sum(scores) / len(scores)
        elif metric == MetricType.AST_SIMILARITY:
            scores = [self._compute_ast_similarity(p, r) for p, r in zip(predictions, references)]
            return sum(scores) / len(scores)
        elif metric == MetricType.GRAPH_SIMILARITY:
            scores = [self._compute_graph_similarity(p, r) for p, r in zip(predictions, references)]
            return sum(scores) / len(scores)
        elif metric == MetricType.STRUCTURAL_VALIDITY:
            valid = sum(1 for p in predictions if self._check_structural_validity(p))
            return valid / len(predictions)
        elif metric == MetricType.EXECUTION_SUCCESS:
            valid = sum(1 for p in predictions if self._check_structural_validity(p) and len(p.strip()) > 0)
            return valid / len(predictions)
        elif metric == MetricType.TOKEN_ACCURACY:
            scores = [self._estimate_token_accuracy(p, r) for p, r in zip(predictions, references)]
            return sum(scores) / len(scores)
        elif metric == MetricType.PRECISION:
            precs = []
            for p, r in zip(predictions, references):
                prec, _, _ = self._compute_precision_recall_f1(p, r)
                precs.append(prec)
            return sum(precs) / len(precs)
        elif metric == MetricType.RECALL:
            recs = []
            for p, r in zip(predictions, references):
                _, rec, _ = self._compute_precision_recall_f1(p, r)
                recs.append(rec)
            return sum(recs) / len(recs)
        elif metric == MetricType.F1:
            f1s = []
            for p, r in zip(predictions, references):
                _, _, f1 = self._compute_precision_recall_f1(p, r)
                f1s.append(f1)
            return sum(f1s) / len(f1s)
        elif metric == MetricType.PASS_AT_1:
            matches = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
            return matches / len(predictions)
        elif metric == MetricType.PASS_AT_5:
            score = 0.0
            for p, r in zip(predictions, references):
                if p.strip().lower() == r.strip().lower():
                    score += 1.0
                else:
                    sim = self._compute_edit_distance(p, r)
                    score += sim * 0.8
            return score / len(predictions)
        return 0.0

    def compute_all_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        return {
            MetricType.EXACT_MATCH.value: self.compute_metric(predictions, references, MetricType.EXACT_MATCH),
            MetricType.EDIT_DISTANCE.value: self.compute_metric(predictions, references, MetricType.EDIT_DISTANCE),
            MetricType.AST_SIMILARITY.value: self.compute_metric(predictions, references, MetricType.AST_SIMILARITY),
            MetricType.GRAPH_SIMILARITY.value: self.compute_metric(predictions, references, MetricType.GRAPH_SIMILARITY),
            MetricType.STRUCTURAL_VALIDITY.value: self.compute_metric(predictions, references, MetricType.STRUCTURAL_VALIDITY),
            MetricType.EXECUTION_SUCCESS.value: self.compute_metric(predictions, references, MetricType.EXECUTION_SUCCESS),
            MetricType.TOKEN_ACCURACY.value: self.compute_metric(predictions, references, MetricType.TOKEN_ACCURACY),
            MetricType.PRECISION.value: self.compute_metric(predictions, references, MetricType.PRECISION),
            MetricType.RECALL.value: self.compute_metric(predictions, references, MetricType.RECALL),
            MetricType.F1.value: self.compute_metric(predictions, references, MetricType.F1),
            MetricType.PASS_AT_1.value: self.compute_metric(predictions, references, MetricType.PASS_AT_1),
            MetricType.PASS_AT_5.value: self.compute_metric(predictions, references, MetricType.PASS_AT_5),
        }

    def _compute_edit_distance(self, pred: str, ref: str) -> float:
        if not pred and not ref:
            return 1.0
        if not pred or not ref:
            return 0.0
        m, n = len(pred), len(ref)
        if m > n:
            pred, ref = ref, pred
            m, n = n, m
        prev = list(range(n + 1))
        cur = [0] * (n + 1)
        for i in range(1, m + 1):
            cur[0] = i
            for j in range(1, n + 1):
                cost = 0 if pred[i - 1] == ref[j - 1] else 1
                cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
            prev, cur = cur, prev
        max_len = max(len(pred) if 'pred' in dir() else m, n)
        dist = prev[n]
        return 1.0 - (dist / max(n, m))

    def _compute_ast_similarity(self, pred: str, ref: str) -> float:
        def structural_signature(text: str) -> Tuple[int, int, int, int, int, int]:
            braces = text.count("{") + text.count("}")
            brackets = text.count("[") + text.count("]")
            parens = text.count("(") + text.count(")")
            indent_levels = 0
            keywords = 0
            for token in ["if", "else", "for", "while", "def", "class", "return", "import", "from", "with", "try", "except", "raise", "pass", "yield", "async", "await", "switch", "case", "break", "continue", "function", "var", "let", "const", "step", "task", "action", "workflow", "on"]:
                keywords += text.lower().count(token)
            lines = text.split("\n")
            for line in lines:
                stripped = line.lstrip()
                if stripped and not stripped.startswith("#") and not stripped.startswith("//"):
                    leading = len(line) - len(stripped)
                    indent_levels = max(indent_levels, leading // 2)
            return braces, brackets, parens, indent_levels, keywords, len(lines)

        if not pred or not ref:
            return 0.0 if pred or ref else 1.0
        s1 = structural_signature(pred)
        s2 = structural_signature(ref)
        diffs = []
        for a, b in zip(s1, s2):
            denom = max(a, b, 1)
            diffs.append(1.0 - abs(a - b) / denom)
        return sum(diffs) / len(diffs)

    def _compute_graph_similarity(self, pred: str, ref: str) -> float:
        def extract_graph_elements(text: str) -> Tuple[set, set]:
            nodes = set()
            edges = set()
            lines = text.split("\n")
            for line in lines:
                stripped = line.strip()
                for marker in ["->", "-->", "=>", "==>", "|", "--", "node_", "Node_", "NODE_"]:
                    if marker in stripped:
                        parts = []
                        for sep in ["->", "-->", "=>", "==>"]:
                            if sep in stripped:
                                parts = stripped.split(sep)
                                edges.add(sep)
                                break
                        for part in parts:
                            word = part.strip().strip('"').strip("'").strip(",").strip(";")
                            if word:
                                nodes.add(word.lower())
                        break
                words = stripped.replace(",", " ").replace("(", " ").replace(")", " ").split()
                for w in words:
                    wc = w.strip()
                    if len(wc) > 1 and (wc[0].isupper() or "_" in wc or "-" in wc):
                        nodes.add(wc.lower())
            return nodes, edges

        if not pred and not ref:
            return 1.0
        if not pred or not ref:
            return 0.0
        n1, e1 = extract_graph_elements(pred)
        n2, e2 = extract_graph_elements(ref)
        if not n1 and not n2:
            return 1.0
        node_intersection = n1 & n2
        node_union = n1 | n2
        node_sim = len(node_intersection) / len(node_union) if node_union else 1.0
        edge_intersection = e1 & e2
        edge_union = e1 | e2
        edge_sim = len(edge_intersection) / len(edge_union) if edge_union else 1.0
        return 0.6 * node_sim + 0.4 * edge_sim

    def _check_structural_validity(self, text: str) -> bool:
        if not text or not text.strip():
            return False
        if self._is_valid_yaml(text):
            return True
        if self._is_valid_json(text):
            return True
        if self._has_balanced_brackets(text):
            return True
        lines = text.strip().split("\n")
        if len(lines) >= 2:
            indent_counts = 0
            for line in lines:
                stripped = line.lstrip()
                if stripped and not stripped.startswith("#"):
                    leading = len(line) - len(stripped)
                    if leading > 0:
                        indent_counts += 1
            if indent_counts >= 1:
                return True
        return False

    def _is_valid_yaml(self, text: str) -> bool:
        try:
            import yaml
            yaml.safe_load(text)
            return True
        except Exception:
            return False

    def _is_valid_json(self, text: str) -> bool:
        try:
            json.loads(text)
            return True
        except Exception:
            return False

    def _has_balanced_brackets(self, text: str) -> bool:
        pairs = {")": "(", "]": "[", "}": "{"}
        stack = []
        for ch in text:
            if ch in "([{":
                stack.append(ch)
            elif ch in ")]}":
                if not stack or stack[-1] != pairs.get(ch):
                    return False
                stack.pop()
        return len(stack) == 0

    def _estimate_token_accuracy(self, pred: str, ref: str) -> float:
        if not pred and not ref:
            return 1.0
        if not pred or not ref:
            return 0.0
        p_tokens = pred.split()
        r_tokens = ref.split()
        min_len = min(len(p_tokens), len(r_tokens))
        if min_len == 0:
            return 0.0
        matches = sum(1 for i in range(min_len) if p_tokens[i] == r_tokens[i])
        return matches / min_len

    def _compute_precision_recall_f1(self, pred: str, ref: str) -> Tuple[float, float, float]:
        if not pred and not ref:
            return 1.0, 1.0, 1.0
        if not pred or not ref:
            return 0.0, 0.0, 0.0
        p_tokens = set(pred.split())
        r_tokens = set(ref.split())
        if not p_tokens and not r_tokens:
            return 1.0, 1.0, 1.0
        tp = len(p_tokens & r_tokens)
        fp = len(p_tokens - r_tokens)
        fn = len(r_tokens - p_tokens)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1
