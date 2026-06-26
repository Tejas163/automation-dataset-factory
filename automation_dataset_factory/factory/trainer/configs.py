import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


SUPPORTED_HARDWARE = ["colab", "rtx_3060", "rtx_3090", "rtx_4090", "a100_80gb", "h100_80gb"]


@dataclass
class HardwareProfile:
    name: str = ""
    display_name: str = ""
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    use_4bit: bool = True
    use_flash_attention: bool = True
    bf16: bool = True
    fp16: bool = False
    lora_r: int = 16
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    optim: str = "adamw_8bit"
    num_train_epochs: int = 3
    warmup_steps: int = 100
    learning_rate: float = 2e-5
    model_type: str = "Qwen2.5"
    model_name_or_path: str = "unsloth/Qwen2.5-7B-bnb-4bit"
    recommended: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "colab": HardwareProfile(
        name="colab",
        display_name="Google Colab (T4 GPU - 16GB VRAM)",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_seq_length=1024,
        use_4bit=True,
        use_flash_attention=False,
        bf16=False,
        fp16=True,
        lora_r=8,
        lora_target_modules=["q_proj", "v_proj"],
        optim="adamw_8bit",
        num_train_epochs=3,
        warmup_steps=50,
        learning_rate=3e-5,
        model_type="Phi",
        model_name_or_path="unsloth/phi-2-bnb-4bit",
        recommended="For free-tier Colab. Use phi-2 with 1024 context.",
    ),
    "rtx_3060": HardwareProfile(
        name="rtx_3060",
        display_name="NVIDIA RTX 3060 (12GB VRAM)",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        use_4bit=True,
        use_flash_attention=False,
        bf16=False,
        fp16=True,
        lora_r=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        optim="adamw_8bit",
        num_train_epochs=3,
        warmup_steps=100,
        learning_rate=2e-5,
        model_type="Mistral",
        model_name_or_path="unsloth/mistral-7b-bnb-4bit",
        recommended="For Mistral-7B with 2048 context.",
    ),
    "rtx_3090": HardwareProfile(
        name="rtx_3090",
        display_name="NVIDIA RTX 3090 (24GB VRAM)",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        max_seq_length=4096,
        use_4bit=True,
        use_flash_attention=True,
        bf16=False,
        fp16=True,
        lora_r=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        optim="adamw_8bit",
        num_train_epochs=3,
        warmup_steps=100,
        learning_rate=2e-5,
        model_type="Qwen2.5",
        model_name_or_path="unsloth/Qwen2.5-7B-bnb-4bit",
        recommended="For Qwen2.5-7B with 4096 context.",
    ),
    "rtx_4090": HardwareProfile(
        name="rtx_4090",
        display_name="NVIDIA RTX 4090 (24GB VRAM)",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        max_seq_length=8192,
        use_4bit=True,
        use_flash_attention=True,
        bf16=True,
        fp16=False,
        lora_r=16,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        optim="adamw_8bit",
        num_train_epochs=3,
        warmup_steps=100,
        learning_rate=2e-5,
        model_type="Qwen2.5",
        model_name_or_path="unsloth/Qwen2.5-7B-bnb-4bit",
        recommended="For Qwen2.5-7B with full 8192 context.",
    ),
    "a100_80gb": HardwareProfile(
        name="a100_80gb",
        display_name="NVIDIA A100 80GB",
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        max_seq_length=8192,
        use_4bit=False,
        use_flash_attention=True,
        bf16=True,
        fp16=False,
        lora_r=32,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        optim="adamw_bnb_8bit",
        num_train_epochs=3,
        warmup_steps=200,
        learning_rate=1e-5,
        model_type="Qwen2.5",
        model_name_or_path="Qwen/Qwen2.5-7B",
        recommended="For full-precision Qwen2.5-7B training.",
    ),
    "h100_80gb": HardwareProfile(
        name="h100_80gb",
        display_name="NVIDIA H100 80GB",
        per_device_train_batch_size=16,
        gradient_accumulation_steps=1,
        max_seq_length=8192,
        use_4bit=False,
        use_flash_attention=True,
        bf16=True,
        fp16=False,
        lora_r=64,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        optim="adamw_bnb_8bit",
        num_train_epochs=3,
        warmup_steps=200,
        learning_rate=1e-5,
        model_type="Llama3",
        model_name_or_path="unsloth/Llama-3.3-70B-bnb-4bit",
        recommended="For 70B-scale model fine-tuning.",
    ),
}


class HardwareConfigGenerator:
    def __init__(self):
        self.profiles = HARDWARE_PROFILES

    def get_profile(self, name: str) -> Optional[HardwareProfile]:
        return self.profiles.get(name.lower().replace("-", "_").replace(" ", "_"))

    def list_profiles(self) -> List[str]:
        return list(self.profiles.keys())

    def generate_yaml(self, profile_name: str) -> str:
        profile = self.get_profile(profile_name)
        if profile is None:
            raise ValueError(f"Unknown profile: {profile_name}. Use: {', '.join(self.list_profiles())}")
        return f"""# Unsloth Training Config - {profile.display_name}
# Auto-generated for {profile.recommended}

model_name: {profile.model_name_or_path}
dataset_path: training_data
output_dir: output

# Training Arguments
num_train_epochs: {profile.num_train_epochs}
per_device_train_batch_size: {profile.per_device_train_batch_size}
per_device_eval_batch_size: {profile.per_device_train_batch_size}
gradient_accumulation_steps: {profile.gradient_accumulation_steps}
learning_rate: {profile.learning_rate}
warmup_steps: {profile.warmup_steps}
max_seq_length: {profile.max_seq_length}
packing: true

# LoRA Configuration
use_lora: true
lora_r: {profile.lora_r}
lora_alpha: {profile.lora_r * 2}
lora_dropout: 0.05
lora_target_modules: [{', '.join(f'"{m}"' for m in profile.lora_target_modules)}]

# Optimization
use_flash_attention: {'true' if profile.use_flash_attention else 'false'}
bf16: {'true' if profile.bf16 else 'false'}
fp16: {'true' if profile.fp16 else 'false'}
gradient_checkpointing: true
optim: {profile.optim}
weight_decay: 0.01

# Dataset Format
dataset_format: chat_template

# Hardware
use_4bit: {'true' if profile.use_4bit else 'false'}
use_qlora: {'true' if profile.use_4bit else 'false'}
"""

    def generate_colab_notebook(self, profile_name: str = "colab") -> str:
        profile = self.get_profile(profile_name) or self.profiles["colab"]
        return f'''# Google Colab Training Notebook
# Hardware: {profile.display_name}

# @title Install Dependencies
!pip install unsloth
!pip install --upgrade --no-deps trl peft accelerate bitsandbytes

# @title Load Model
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="{profile.model_name_or_path}",
    max_seq_length={profile.max_seq_length},
    dtype=None,
    load_in_4bit={str(profile.use_4bit).lower()},
    device_map="auto",
)

model = FastLanguageModel.get_peft_model(
    model,
    r={profile.lora_r},
    target_modules={json.dumps(profile.lora_target_modules)},
    lora_alpha={profile.lora_r * 2},
    lora_dropout=0.05,
    use_gradient_checkpointing=True,
    random_state=42,
)

# @title Load Dataset
from datasets import load_from_disk
dataset = load_from_disk("training_data")

# @title Train
from trl import SFTTrainer
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="output",
    num_train_epochs={profile.num_train_epochs},
    per_device_train_batch_size={profile.per_device_train_batch_size},
    gradient_accumulation_steps={profile.gradient_accumulation_steps},
    warmup_steps={profile.warmup_steps},
    logging_steps=10,
    save_steps=500,
    learning_rate={profile.learning_rate},
    optim="{profile.optim}",
    weight_decay=0.01,
    bf16={str(profile.bf16).lower()},
    fp16={str(profile.fp16).lower()},
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=args,
    train_dataset=dataset,
    max_seq_length={profile.max_seq_length},
    packing=True,
)

trainer.train()

# @title Save Model
model.save_pretrained("output/lora")
tokenizer.save_pretrained("output/lora")
'''

    def save_all(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        saved = []
        for name in self.list_profiles():
            yaml = self.generate_yaml(name)
            path = os.path.join(output_dir, f"unsloth_{name}.yaml")
            with open(path, "w", encoding="utf-8") as f:
                f.write(yaml)
            saved.append(path)
        return saved

    def save_profile_json(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "hardware_profiles.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in self.profiles.items()}, f, indent=2)
        return path
