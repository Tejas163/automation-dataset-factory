import json
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Callable
from ..ir.models import Workflow


class LLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        ...

    @abstractmethod
    def paraphrase_workflow(self, workflow: Workflow) -> Workflow:
        ...


class MockLLMClient(LLMClient):
    def __init__(self):
        self.rng = random.Random(42)

    def generate(self, prompt: str, **kwargs) -> str:
        return f"Generated response for: {prompt[:50]}..."

    def paraphrase_workflow(self, workflow: Workflow) -> Workflow:
        import copy
        wf = copy.deepcopy(workflow)
        for node in wf.nodes.values():
            if self.rng.random() < 0.3:
                node.description = f"Paraphrased: {node.description}" if node.description else f"Execute {node.name} (paraphrased)"
        return wf


class LocalLLMClient(LLMClient):
    def __init__(self, model_path: str = "", endpoint: str = "http://localhost:8080/v1/completions"):
        self.model_path = model_path
        self.endpoint = endpoint

    def generate(self, prompt: str, **kwargs) -> str:
        import urllib.request
        data = json.dumps({"prompt": prompt, "max_tokens": kwargs.get("max_tokens", 256), "temperature": kwargs.get("temperature", 0.7)}).encode()
        try:
            req = urllib.request.Request(self.endpoint, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode())
                return result.get("choices", [{}])[0].get("text", "")
        except Exception as e:
            return f"[[LLM Error: {e}]]"

    def paraphrase_workflow(self, workflow: Workflow) -> Workflow:
        import copy
        wf = copy.deepcopy(workflow)
        for node in wf.nodes.values():
            prompt = f"Paraphrase this automation task description: '{node.description}'"
            result = self.generate(prompt, max_tokens=50, temperature=0.8)
            if result and not result.startswith("[["):
                node.description = result.strip()
        return wf


ParaphraseHook = Callable[[Workflow], Workflow]


def create_paraphrase_hook(client: LLMClient) -> ParaphraseHook:
    return client.paraphrase_workflow
