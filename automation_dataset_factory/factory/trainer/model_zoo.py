import json
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4


class ModelZoo:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = os.path.abspath(models_dir)
        os.makedirs(self.models_dir, exist_ok=True)
        self._index_path = os.path.join(self.models_dir, "index.json")
        self._index: Dict[str, Any] = self._load_index()

    def _load_index(self) -> Dict[str, Any]:
        if os.path.exists(self._index_path):
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                pass
        return {"models": [], "updated_at": ""}

    def _save_index(self):
        self._index["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self._index_path, "w", encoding="utf-8") as f:
            json.dump(self._index, f, indent=2, default=str)

    def register_model(self, name: str, path: str, run_id: str = "",
                        base_model: str = "", model_type: str = "",
                        dataset_version: str = "", dataset_id: str = "",
                        training_config: Optional[Dict[str, Any]] = None,
                        metrics: Optional[Dict[str, float]] = None,
                        description: str = "",
                        tags: Optional[List[str]] = None) -> Dict[str, Any]:
        model_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        abs_path = os.path.abspath(path) if path else ""
        entry = {
            "id": model_id,
            "name": name,
            "path": abs_path,
            "run_id": run_id,
            "base_model": base_model,
            "model_type": model_type,
            "dataset_version": dataset_version,
            "dataset_id": dataset_id,
            "training_config": training_config or {},
            "metrics": metrics or {},
            "description": description,
            "tags": tags or [],
            "created_at": now,
            "updated_at": now,
        }
        for i, m in enumerate(self._index["models"]):
            if m.get("name") == name:
                entry["id"] = m["id"]
                entry["created_at"] = m.get("created_at", now)
                self._index["models"][i] = entry
                self._save_index()
                return entry
        self._index["models"].append(entry)
        self._save_index()
        return entry

    def get_model(self, name: str) -> Optional[Dict[str, Any]]:
        for m in self._index["models"]:
            if m.get("name") == name:
                return m
        return None

    def get_model_by_id(self, model_id: str) -> Optional[Dict[str, Any]]:
        for m in self._index["models"]:
            if m.get("id") == model_id:
                return m
        return None

    def list_models(self, tag: Optional[str] = None) -> List[Dict[str, Any]]:
        models = self._index.get("models", [])
        if tag:
            models = [m for m in models if tag in m.get("tags", [])]
        return sorted(models, key=lambda m: m.get("created_at", ""), reverse=True)

    def update_model(self, name: str, **updates) -> Optional[Dict[str, Any]]:
        for i, m in enumerate(self._index["models"]):
            if m.get("name") == name:
                m.update(updates)
                m["updated_at"] = datetime.now(timezone.utc).isoformat()
                self._index["models"][i] = m
                self._save_index()
                return m
        return None

    def remove_model(self, name: str):
        self._index["models"] = [m for m in self._index["models"] if m.get("name") != name]
        self._save_index()

    def export_model(self, name: str, source_dir: str,
                     include_weights: bool = True,
                     include_adapter: bool = True,
                     include_gguf: bool = True,
                     include_config: bool = True,
                     include_readme: bool = True,
                     include_license: bool = True,
                     include_evaluation: bool = True) -> Optional[str]:
        model = self.get_model(name)
        if model is None:
            return None
        model_dir = os.path.join(self.models_dir, name)
        os.makedirs(model_dir, exist_ok=True)
        if include_weights:
            src_weights = os.path.join(source_dir, "merged")
            if os.path.exists(src_weights):
                dst = os.path.join(model_dir, "weights")
                self._copy_dir(src_weights, dst)
        if include_adapter:
            src_adapter = os.path.join(source_dir, "training")
            if os.path.exists(src_adapter):
                dst = os.path.join(model_dir, "adapter")
                self._copy_dir(src_adapter, dst)
        if include_gguf:
            src_gguf = os.path.join(source_dir, "gguf")
            if os.path.exists(src_gguf):
                dst = os.path.join(model_dir, "gguf")
                self._copy_dir(src_gguf, dst)
        if include_config:
            configs = {
                "training_config.json": model.get("training_config", {}),
                "dataset_version.json": {"dataset_version": model.get("dataset_version", ""), "dataset_id": model.get("dataset_id", "")},
                "metrics.json": model.get("metrics", {}),
            }
            for fname, data in configs.items():
                with open(os.path.join(model_dir, fname), "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, default=str)
        if include_readme:
            readme = self._generate_readme(model)
            with open(os.path.join(model_dir, "README.md"), "w", encoding="utf-8") as f:
                f.write(readme)
        if include_license:
            license_path = os.path.join(model_dir, "LICENSE")
            if not os.path.exists(license_path):
                with open(license_path, "w", encoding="utf-8") as f:
                    f.write("MIT License\n\nCopyright (c) 2026 Automation Dataset Factory\n")
        if include_evaluation:
            src_eval = os.path.join(source_dir, "evaluation")
            if os.path.exists(src_eval):
                dst = os.path.join(model_dir, "evaluation")
                self._copy_dir(src_eval, dst)
        model["path"] = model_dir
        model["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save_index()
        return model_dir

    def publish(self, name: str, source_dir: str, run_id: str = "",
                base_model: str = "", metrics: Optional[Dict[str, float]] = None,
                training_config: Optional[Dict[str, Any]] = None,
                description: str = "", tags: Optional[List[str]] = None) -> str:
        self.register_model(
            name=name, path="", run_id=run_id, base_model=base_model,
            metrics=metrics, training_config=training_config,
            description=description, tags=tags,
        )
        dst = self.export_model(name, source_dir)
        return dst or ""

    def _generate_readme(self, model: Dict[str, Any]) -> str:
        name = model.get("name", "Unknown Model")
        base = model.get("base_model", "Unknown")
        desc = model.get("description", "Fine-tuned automation model")
        metrics = model.get("metrics", {})
        metrics_str = "\n".join(f"- {k}: {v}" for k, v in sorted(metrics.items())) if metrics else "- None recorded"
        tags = ", ".join(model.get("tags", []))
        return f"""# {name}

{desc}

## Model Details

- **Base Model:** {base}
- **Model Type:** {model.get("model_type", "Unknown")}
- **Tags:** {tags or "None"}
- **Dataset Version:** {model.get("dataset_version", "N/A")}

## Performance

{metrics_str}

## Usage

Load the model using the appropriate framework:

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained("models/{name}/weights")
tokenizer = AutoTokenizer.from_pretrained("models/{name}/weights")
```

## License

MIT
"""

    def _copy_dir(self, src: str, dst: str):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst, dirs_exist_ok=True)

    def get_stats(self) -> Dict[str, Any]:
        models = self._index.get("models", [])
        total_size = 0
        for m in models:
            mpath = m.get("path", "")
            if os.path.exists(mpath):
                total_size += self._dir_size(mpath)
        return {
            "total_models": len(models),
            "total_size_bytes": total_size,
            "total_size_gb": round(total_size / (1024**3), 2),
            "models_dir": self.models_dir,
            "updated_at": self._index.get("updated_at", ""),
        }

    @staticmethod
    def _dir_size(path: str) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total
