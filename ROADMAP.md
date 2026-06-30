# Roadmap

**Automation Dataset Factory v1.0.0** consolidates 10 internal releases (V12–V21) into a single public release under semantic versioning. This document outlines where we've been, where we are, and where we're going.

---

## Current Release: v1.0.0 (V21)

The factory delivers 10 major feature layers, each accessible through the `adf` CLI:

| Version | Feature | Status |
|---------|---------|--------|
| **V12** | Core generation engine: 10K+ Wf/s, 7 backends, IR pipeline, 10 domains | Released |
| **V13** | SFT/DPO/ORPO/KTO/GRPO/RLVR dataset builders, curriculum, quality, balance | Released |
| **V14** | Streaming corpus builder from git repos, checkpoint/resume, workspace mgmt | Released |
| **V15** | Enterprise knowledge extraction (APIs, patterns, errors, configs, docs, examples) | Released |
| **V16** | Production dataset builder, sharding, splits, tokenization, reports, manifests | Released |
| **V17** | Unsloth training integration, curriculum learning, GGUF export, model card gen | Released |
| **V18** | Training orchestrator, 4-bit/LoRA, evaluation suite, benchmark, H/W profiles | Released |
| **V19** | Automated evaluation, error analysis, hard example mining, data flywheel | Released |
| **V20** | Experiment tracking, model zoo, leaderboard, comparison reports, dataset registry | Released |
| **V21** | Enterprise LLM dataset builders (SFT/DPO/ORPO/KTO/GRPO/RLVR/Eval), streaming checkpoint | Current |

---

## Short-Term: v1.1.0 – v1.2.0

| Version | Focus | Target |
|---------|-------|--------|
| **1.1.0** | Bug fixes, documentation polish, community onboarding | Q3 2026 |
| **1.2.0** | Multi-agent workflow generation with role definitions and inter-agent communication (V22) | Q3 2026 |

**V22 — Multi-Agent Workflows**

Extend the IR to model multi-agent topologies:
- Agent role definitions, communication channels, and tool-use boundaries
- Generated workflows spanning multiple coordinating agents
- Backend code generation for CrewAI, LangGraph, and OpenAI Agents SDK

---

## Medium-Term: v1.3.0 – v2.0.0

| Version | Focus | Target |
|---------|-------|--------|
| **1.3.0** | RL from execution feedback in sandbox environments (V23) | Q4 2026 |
| **2.0.0** | Active learning for targeted regeneration based on model uncertainty (V24) | Q1 2027 |

**V23 — Execution-Feedback RL**

Close the loop from execution to training:
- Sandbox execution environment for generated workflows
- Reward signal extraction from execution traces
- RL training pipeline integrating feedback signals

**V24 — Active Learning**

Make data generation adaptive:
- Uncertainty estimation on trained models
- Targeted regeneration of high-uncertainty regions
- Coverage-driven curriculum scheduling

---

## Long-Term: v2.1.0+

| Version | Focus | Target |
|---------|-------|--------|
| **2.1.0** | Federated generation across compute nodes (V25) | Q2 2027 |

**V25 — Federated Generation**

Scale to petabyte datasets:
- Distributed generation across compute clusters
- Sharded coordination and merge
- Cloud-native deployment (Kubernetes, Slurm)

---

## Vision

Beyond V25, we envision:

- **Real-time generation** — sub-millisecond workflow generation for online training
- **Multimodal workflows** — GUIs, document processing, and human-in-the-loop steps
- **Cross-platform transpilation** — translate workflows between automation platforms
- **Community plugin marketplace** — shared backends, parsers, and dataset builders

---

*See [CHANGELOG.md](docs/CHANGELOG.md) for detailed per-release changes and [RELEASE_NOTES_v1.0.md](docs/RELEASE_NOTES_v1.0.md) for the v1.0.0 announcement.*
