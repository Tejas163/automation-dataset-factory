import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class TrainingConfig:
    model_name_or_path: str = "microsoft/phi-2"
    dataset_path: str = "training_data"
    output_dir: str = "output"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_seq_length: int = 2048
    packing: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    use_lora: bool = True
    use_flash_attention: bool = True
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    optim: str = "adamw_8bit"
    weight_decay: float = 0.01


def _fmt_target_modules(modules: List[str]) -> str:
    parts = [f'"{m}"' for m in modules]
    return ", ".join(parts)


def _strbool(val: bool) -> str:
    return "true" if val else "false"


class ConfigGenerator:
    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()

    def generate_unsloth(self) -> str:
        c = self.config
        target_mods = _fmt_target_modules(c.lora_target_modules)
        return f"""# Unsloth Training Config
# Auto-generated for DevOps + RPA SLM

model_name: {c.model_name_or_path}
dataset_path: {c.dataset_path}
output_dir: {c.output_dir}

# Training Arguments
num_train_epochs: {c.num_train_epochs}
per_device_train_batch_size: {c.per_device_train_batch_size}
per_device_eval_batch_size: {c.per_device_eval_batch_size}
gradient_accumulation_steps: {c.gradient_accumulation_steps}
learning_rate: {c.learning_rate}
warmup_steps: {c.warmup_steps}
logging_steps: {c.logging_steps}
save_steps: {c.save_steps}
eval_steps: {c.eval_steps}
max_seq_length: {c.max_seq_length}
packing: {_strbool(c.packing)}

# LoRA Configuration
use_lora: {_strbool(c.use_lora)}
lora_r: {c.lora_r}
lora_alpha: {c.lora_alpha}
lora_dropout: {c.lora_dropout}
lora_target_modules: [{target_mods}]

# Optimization
use_flash_attention: {_strbool(c.use_flash_attention)}
bf16: {_strbool(c.bf16)}
fp16: {_strbool(c.fp16)}
gradient_checkpointing: {_strbool(c.gradient_checkpointing)}
optim: {c.optim}
weight_decay: {c.weight_decay}

# Dataset Format
dataset_format: chat_template
"""

    def generate_transformers(self) -> str:
        c = self.config
        return f"""# HuggingFace Transformers Training Config
# Auto-generated for DevOps + RPA SLM

{json.dumps({
    "model_name_or_path": c.model_name_or_path,
    "dataset_path": c.dataset_path,
    "output_dir": c.output_dir,
    "trainer": {
        "num_train_epochs": c.num_train_epochs,
        "per_device_train_batch_size": c.per_device_train_batch_size,
        "per_device_eval_batch_size": c.per_device_eval_batch_size,
        "gradient_accumulation_steps": c.gradient_accumulation_steps,
        "learning_rate": c.learning_rate,
        "warmup_steps": c.warmup_steps,
        "logging_steps": c.logging_steps,
        "save_steps": c.save_steps,
        "eval_steps": c.eval_steps,
        "max_seq_length": c.max_seq_length,
        "bf16": c.bf16,
        "fp16": c.fp16,
        "gradient_checkpointing": c.gradient_checkpointing,
        "optim": c.optim,
        "weight_decay": c.weight_decay,
    },
    "lora": {
        "enabled": c.use_lora,
        "r": c.lora_r,
        "alpha": c.lora_alpha,
        "dropout": c.lora_dropout,
        "target_modules": c.lora_target_modules,
    },
    "flash_attention": c.use_flash_attention,
    "packing": c.packing,
}, indent=2)}
"""

    def generate_axolotl(self) -> str:
        c = self.config
        target_mods = _fmt_target_modules(c.lora_target_modules)
        return f"""# Axolotl Training Config
# Auto-generated for DevOps + RPA SLM

model_config:
  base_model: {c.model_name_or_path}
  model_type: AutoModelForCausalLM
  tokenizer_type: AutoTokenizer
  trust_remote_code: true

datasets:
  - path: {c.dataset_path}
    type: chat_template
    split: train
    field_instruction: instruction
    field_input: input
    field_output: output

dataset_prepared_path: {c.output_dir}/prepared

training:
  num_epochs: {c.num_train_epochs}
  micro_batch_size: {c.per_device_train_batch_size}
  gradient_accumulation_steps: {c.gradient_accumulation_steps}
  learning_rate: {c.learning_rate}
  warmup_steps: {c.warmup_steps}
  logging_steps: {c.logging_steps}
  save_steps: {c.save_steps}
  eval_steps: {c.eval_steps}
  max_seq_length: {c.max_seq_length}
  bf16: {_strbool(c.bf16)}
  fp16: {_strbool(c.fp16)}
  gradient_checkpointing: {_strbool(c.gradient_checkpointing)}
  optim: {c.optim}
  weight_decay: {c.weight_decay}

lora:
  r: {c.lora_r}
  alpha: {c.lora_alpha}
  dropout: {c.lora_dropout}
  target_modules: [{target_mods}]
  train_on_eval: false

flash_attention: {_strbool(c.use_flash_attention)}

output_dir: {c.output_dir}
"""

    def generate_llama_factory(self) -> str:
        c = self.config
        target_mods = _fmt_target_modules(c.lora_target_modules)
        return f"""# LLaMA Factory Training Config
# Auto-generated for DevOps + RPA SLM

model_name_or_path: {c.model_name_or_path}
dataset: {c.dataset_path}
dataset_dir: {c.dataset_path}
output_dir: {c.output_dir}

# Training
num_train_epochs: {c.num_train_epochs}
per_device_train_batch_size: {c.per_device_train_batch_size}
per_device_eval_batch_size: {c.per_device_eval_batch_size}
gradient_accumulation_steps: {c.gradient_accumulation_steps}
learning_rate: {c.learning_rate}
warmup_steps: {c.warmup_steps}
logging_steps: {c.logging_steps}
save_steps: {c.save_steps}
eval_steps: {c.eval_steps}
max_seq_length: {c.max_seq_length}

# Precision
bf16: {_strbool(c.bf16)}
fp16: {_strbool(c.fp16)}

# Optimization
gradient_checkpointing: {_strbool(c.gradient_checkpointing)}
optim: {c.optim}
weight_decay: {c.weight_decay}

# LoRA
finetuning_type: lora
lora_rank: {c.lora_r}
lora_alpha: {c.lora_alpha}
lora_dropout: {c.lora_dropout}
lora_target: [{target_mods}]

# Dataset
dataset_format: alpaca
packing: {_strbool(c.packing)}
"""

    def save_all(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        configs = {
            "unsloth.yaml": self.generate_unsloth(),
            "transformers.json": self.generate_transformers(),
            "axolotl.yaml": self.generate_axolotl(),
            "llama_factory.yaml": self.generate_llama_factory(),
        }
        saved = []
        for filename, content in configs.items():
            path = os.path.join(output_dir, filename)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            saved.append(path)
        return saved

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self.config)
