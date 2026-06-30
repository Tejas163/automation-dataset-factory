# Demo Script: Automation Dataset Factory

**Duration:** 7 minutes  
**Project:** Automation Dataset Factory v1.0.0  
**Narrator:** Developer / Project Lead  
**Audience:** Engineers, ML practitioners, enterprise automation teams

---

## Recording Checklist

- [ ] Terminal: 80×24 minimum, 120×32 recommended, dark theme
- [ ] Font: Monospace 14–16pt (JetBrains Mono, Fira Code, or Cascadia Code)
- [ ] Window: Full-screen terminal, no distractions
- [ ] Screen capture: 1920×1080 at 30 fps minimum
- [ ] Audio: Clean microphone, no background noise, moderate pace
- [ ] Recording tool: OBS Studio, ScreenFlow, or built-in OS screen recorder
- [ ] Cursor: Visible, normal speed (not accelerated)
- [ ] Terminal prompt: Short (`$` or `❯`), no full path
- [ ] Pre-open: Terminal at project root, Python venv activated
- [ ] Pre-install: `pip install automation-dataset-factory` already run
- [ ] Timing: Keep to 7 minutes — practice each section

---

## Script

---

### 0:00 – 0:30 | Introduction

**Narration:**
> Enterprise automation is everywhere — CI/CD pipelines, cloud orchestration, RPA bots, infrastructure as code. But training Small Language Models to understand these systems is hard. You need diverse, high-quality datasets across platforms like Airflow, Ansible, Kubernetes, and GitHub Actions.
>
> Automation Dataset Factory solves this. It generates synthetic workflow datasets for any automation platform, in any training format — SFT, DPO, ORPO, KTO, GRPO, RLVR, or evaluation. One tool, one IR, unlimited datasets.

**Visual:** Title card / logo + project URL

---

### 0:30 – 1:00 | Installation & Setup

**Narration:**
> Installation is a single pip command. Let's verify it works.

**Terminal:**
```bash
❯ pip install automation-dataset-factory

❯ adf --version
adf, version 21.0.0

❯ adf --help
usage: adf [-h] [-v] {generate,validate,export,stats,...} ...
```

**Expected Output:** CLI help screen with 57+ subcommands grouped by version (V12–V21).

---

### 1:00 – 1:45 | Generate First Dataset

**Narration:**
> Let's generate our first dataset. We'll create 500 workflow records across multiple domains — DevOps, cloud, and database automation.

**Terminal:**
```bash
❯ adf generate -n 500 -o demo_data.jsonl \
    --domains devops cloud database \
    --strategy balanced
```

**Expected Output:**
```
[12:34:56] Generating 500 workflow records...
           Domains: devops, cloud, database
           Strategy: balanced
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 500/500 — 0:00:03
           Generated: 500 workflows (167.2 Wf/s)
           Output: demo_data.jsonl (2.3 MB)
```

```bash
❯ adf stats demo_data.jsonl
Records:      500
Domains:      3 (devops, cloud, database)
Platforms:    7
Avg nodes:    12.4
Avg edges:    14.1
Memory:       2.3 MB
```

**Narration:** 500 workflows generated in 3 seconds — about 167 workflows per second. The dataset spans 7 automation platforms and 3 domains.

---

### 1:45 – 2:30 | Build SFT Dataset

**Narration:**
> Now let's build a supervised fine-tuning dataset from our generated workflows. The SFT builder converts each IR workflow into an instruction-response pair.

**Terminal:**
```bash
❯ adf build-sft -i demo_data.jsonl -o demo_sft/ \
    --instruction-field nl_instruction \
    --response-field code_plan \
    --quality-threshold 0.7
```

**Expected Output:**
```
[12:35:10] Building SFT dataset...
           Input: demo_data.jsonl (500 records)
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 500/500 — 0:00:02
           Records written: 500
           Avg instruction length: 142 tokens
           Avg response length: 384 tokens
           Output: demo_sft/train.jsonl
                   demo_sft/validation.jsonl
```

**Narration:** 500 SFT records ready in 2 seconds. The SFT builder also creates a validation split automatically.

---

### 2:30 – 3:15 | Knowledge Extraction

**Narration:**
> The factory can also extract domain knowledge from existing code repositories. Let's analyze a sample repository for automation patterns, API usage, and error handling.

**Terminal:**
```bash
❯ adf extract-knowledge . -o demo_knowledge/ \
    --extract-types api patterns errors docs
```

**Expected Output:**
```
[12:35:15] Scanning repository...
           Files found: 312
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 312/312 — 0:00:12
           API endpoints:   47
           Patterns:        23
           Error handlers:  18
           Doc examples:    31
           SFT records generated: 119
           Output: demo_knowledge/
```

**Narration:** In 12 seconds we extracted 119 SFT records from 312 source files — API endpoints, automation patterns, error handling, and documentation examples.

---

### 3:15 – 4:00 | Corpus Ingestion

**Narration:**
> For larger projects, the corpus builder ingests entire git repositories and streams them into training-ready datasets.

**Terminal:**
```bash
❯ adf corpus repos.txt -o demo_corpus/ \
    --max-records 2000 \
    --checkpoint corpus_checkpoint
```

**Expected Output:**
```
[12:35:30] Processing repository list...
           Repositories: 3
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2000/2000 — 0:00:45
           Status: completed
           Output: demo_corpus/train.jsonl
                   demo_corpus/validation.jsonl
           Checkpoint: corpus_checkpoint/state.db
```

**Narration:** The corpus builder processes 3 repositories and streams 2000 records with checkpoint support. If it's interrupted, it resumes from where it left off.

---

### 4:00 – 5:00 | Training Pipeline

**Narration:**
> Now let's train a model. We'll fine-tune Qwen2.5-Coder-1.5B on our SFT dataset using the medium hardware profile — suitable for an 8 GB GPU.

**Terminal:**
```bash
❯ adf train -i demo_sft/ -o demo_model/ \
    --base-model Qwen/Qwen2.5-Coder-1.5B \
    --hardware medium \
    --epochs 1 \
    --learning-rate 2e-4
```

**Expected Output:**
```
[12:35:45] Training configuration
           Base model: Qwen/Qwen2.5-Coder-1.5B
           Hardware:   medium (8 GB VRAM)
           Epochs:     1
           Batch:      4 (gradient accumulation: 2)
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 125/125 steps — 0:02:30
           Training loss: 0.423
           Validation loss: 0.451
           Output: demo_model/
```

**Narration (voiceover during training wait):**
> While we wait for training, here's what's happening under the hood: The trainer uses Unsloth for efficient 4-bit QLoRA fine-tuning, applies curriculum learning, tracks metrics, and checkpoints every 25 steps. On medium hardware, 125 steps take about 2.5 minutes.

---

### 5:00 – 5:45 | Evaluation & Inference

**Narration:**
> Let's evaluate the trained model and run some quick inference.

**Terminal:**
```bash
❯ adf evaluate-model demo_model/ \
    --benchmarks planning execution repair \
    -o demo_eval/
```

**Expected Output:**
```
[12:38:20] Evaluating model...
           Benchmarks: planning, execution, repair
           ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 150/150 — 0:00:30
           Planning accuracy:  0.87
           Execution accuracy: 0.82
           Repair accuracy:    0.79
           Output: demo_eval/results.json
```

```bash
❯ adf inference demo_model/ \
    --prompt "Deploy a web application to Kubernetes with a canary rollout"
```

**Expected Output:**
```json
{
  "workflow": {
    "nodes": [
      {"type": "build_image", "params": {"dockerfile": "Dockerfile"}},
      {"type": "push_to_registry", "params": {"tag": "latest"}},
      {"type": "canary_deploy", "params": {"replicas": 2, "traffic": "10%"}},
      {"type": "health_check", "params": {"endpoint": "/health"}},
      {"type": "full_rollout", "params": {"replicas": 10}}
    ]
  }
}
```

**Narration:** 87% planning accuracy. And when we ask the model to generate a deployment workflow, it produces a proper canary rollout with health checks.

---

### 5:45 – 6:30 | Export & Production

**Narration:**
> For production, we can export the model to GGUF format for efficient inference, package datasets into sharded formats, and generate reports.

**Terminal:**
```bash
❯ adf export-gguf demo_model/ -o demo_model.q4_k_m.gguf
```

**Expected Output:**
```
[12:38:55] Exporting model to GGUF...
           Quantization: Q4_K_M
           Output: demo_model.q4_k_m.gguf (891 MB)
```

```bash
❯ adf production-package demo_data.jsonl \
    --format parquet \
    --shard-size 100 \
    -o demo_production/
```

**Expected Output:**
```
[12:39:05] Packaging production dataset...
           Shards: 5
           Formats: parquet
           Output: demo_production/
           Report: demo_production/report.json
```

**Narration:** GGUF export gives us an 891 MB quantized model, and production packaging creates sharded Parquet files with a manifest and report.

---

### 6:30 – 7:00 | Wrap-up & Call to Action

**Narration:**
> That's the Automation Dataset Factory in 7 minutes. To recap:
>
> - Generate 500 workflow records in 3 seconds
> - Build SFT/DPO/ORPO/KTO/GRPO/RLVR datasets
> - Extract knowledge from code repositories
> - Train, evaluate, and export models
> - All with a single CLI tool
>
> The project is MIT-licensed and open source. Star us on GitHub, check the docs, and join the community.
>
> Happy dataset building!

**Visual:** Final screen with links:
- **GitHub:** github.com/Tejas163/automation-dataset-factory
- **Docs:** automation-dataset-factory.readthedocs.io
- **PyPI:** pip install automation-dataset-factory

---

## Appendices

### A. Full Terminal Session (copy-paste ready)

```bash
adf --version
adf --help
adf generate -n 500 -o demo_data.jsonl --domains devops cloud database --strategy balanced
adf stats demo_data.jsonl
adf build-sft -i demo_data.jsonl -o demo_sft/ --instruction-field nl_instruction --response-field code_plan --quality-threshold 0.7
adf extract-knowledge . -o demo_knowledge/ --extract-types api patterns errors docs
adf corpus repos.txt -o demo_corpus/ --max-records 2000 --checkpoint corpus_checkpoint
adf train -i demo_sft/ -o demo_model/ --base-model Qwen/Qwen2.5-Coder-1.5B --hardware medium --epochs 1 --learning-rate 2e-4
adf evaluate-model demo_model/ --benchmarks planning execution repair -o demo_eval/
adf inference demo_model/ --prompt "Deploy a web application to Kubernetes with a canary rollout"
adf export-gguf demo_model/ -o demo_model.q4_k_m.gguf
adf production-package demo_data.jsonl --format parquet --shard-size 100 -o demo_production/
```

### B. Materials Needed

| Item | Description |
|------|-------------|
| `repos.txt` | Text file with 3 git repository URLs, one per line |
| Terminal | 120×32, dark theme, monospace font |
| Python | 3.11+ with venv activated |
| GPU (optional) | 8 GB VRAM for training demo (falls back to CPU) |

### C. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `adf: command not found` | Activate venv, verify `pip install` succeeded |
| Training too slow | Use `--hardware low` or skip training section |
| Knowledge extraction finds no files | Run from a directory with Python/source files |
| Corpus ingestion hangs | Remove `--checkpoint` flag or delete stale checkpoint |
