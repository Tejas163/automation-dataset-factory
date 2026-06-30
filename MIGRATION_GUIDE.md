# Migration Guide

## Upgrading to v1.0.0 (First Public Release)

This guide covers migration paths from internal research versions (V12–V21)
to the first public release (1.0.0). The entire codebase has been
consolidated under semantic versioning with no functional changes to
generation, training, or pipeline logic.

---

### From Internal V12–V21 to 1.0.0

The internal research codebase used a V-prefixed versioning scheme
(V12 through V21). The public release renumbers this body of work as
version 1.0.0 under semantic versioning.

**Version mapping:**

| Internal Version | Public Version | Description |
|-----------------|----------------|-------------|
| V12 | 1.0.0 | Core generation engine |
| V13 | 1.0.0 | Production pipeline (SFT, quality, curriculum, dedup, balance) |
| V14 | 1.0.0 | Streaming corpus builder |
| V15 | 1.0.0 | Enterprise knowledge extraction |
| V16 | 1.0.0 | Production dataset builder |
| V17 | 1.0.0 | Dataset formats and packaging |
| V18 | 1.0.0 | Training orchestrator |
| V19 | 1.0.0 | Automated evaluation flywheel |
| V20 | 1.0.0 | Experiment tracking, model zoo, leaderboard |
| V21 | 1.0.0 | Enterprise LLM dataset builders |

All versions V12 through V21 map to the single 1.0.0 release. There is no
intermediate upgrade path — migrate directly to 1.0.0.

---

### What Changed

#### Package Name

- **Before** (internal): `automation_dataset_factory` (installed from local
  checkout or internal registry)
- **After** (public): `automation-dataset-factory` on PyPI

```bash
# Old (internal)
pip install -e /path/to/internal/checkout

# New (public)
pip install automation-dataset-factory
```

#### Version Numbering

- **Before**: V12, V13, ..., V21 (research versioning)
- **After**: 1.0.0 (semantic versioning — MAJOR.MINOR.PATCH)

```python
# Old
import automation_dataset_factory
automation_dataset_factory.__version__  # "21.0.0" (internal)

# New
import automation_dataset_factory
automation_dataset_factory.__version__  # "1.0.0"
```

#### CLI Entry Points

No changes. The `adf` and `automation-dataset-factory` CLI entry points
remain identical:

```bash
adf generate -n 10000 -o dataset.jsonl   # Same syntax
automation-dataset-factory generate ...   # Also works
```

#### Python API

No changes. The `AutomationDatasetFactory` class and all subpackage imports
remain identical:

```python
from automation_dataset_factory import AutomationDatasetFactory
from automation_dataset_factory.factory.ir import Workflow
from automation_dataset_factory.factory.plugins.manager import PluginManager
# All imports unchanged
```

#### Configuration Files

No changes. YAML configuration files, ontology definitions, and template
files are fully compatible:

```bash
adf generate --config my_config.yaml   # Same format
```

#### Output Formats

No changes. JSONL, Parquet, CSV, SQLite, DuckDB, and Arrow formats are
identical. Datasets produced by V12–V21 are directly consumable by 1.0.0
and vice versa.

---

### What's New (Added in 1.0.0)

These are additions to the public release that were not present in the
internal versions:

| Asset | Location | Description |
|-------|----------|-------------|
| Documentation suite | `docs/*.md` | 14 comprehensive documentation files |
| MkDocs site | `mkdocs.yml`, `docs/` | Material-themed documentation website |
| Architecture diagrams | `docs/diagrams/*.md` | 8 Mermaid diagram sources |
| SVG diagrams | `docs/images/*.svg` | 8 rendered SVG architecture diagrams |
| Examples | `examples/*.md` | 6 end-to-end usage walkthroughs |
| Folder READMEs | `*/README.md` | 49 per-package documentation files |
| Community standards | `.github/*` | Issue templates, PR template, CODE_OF_CONDUCT, etc. |
| Docstrings | All `.py` files | Google-style docstrings in ~120+ files |
| MODEL_CARD.md | Root | Comprehensive model card |
| CHANGELOG.md | Root | Full version history |
| MIGRATION_GUIDE.md | Root | This file |
| pyproject.toml metadata | Root | Enhanced classifiers, keywords, URLs, optional deps |
| CLI help text | `cli/main.py` | Improved help/description/epilog for all 36+ commands |
| README.md | Root | Complete rewrite with architecture, tables, badges |

**None of these additions modify any functional code.** Generation,
training, ingestion, extraction, and pipeline behavior are unchanged.

---

### Migration Steps

#### Step 1: Install the Public Package

```bash
pip install automation-dataset-factory
```

Or from source:

```bash
git clone https://github.com/Tejas163/automation-dataset-factory.git
cd automation-dataset-factory
pip install -e .
```

#### Step 2: Verify Installation

```bash
adf --version
# Expected: automation-dataset-factory, version 1.0.0

adf generate --help
# Should show updated help text
```

#### Step 3: Run Your Existing Workflows

All existing commands, scripts, and configuration files work without
changes:

```bash
# If you had this before:
adf generate -n 50000 -o training.jsonl --strategy balanced

# It still works identically:
adf generate -n 50000 -o training.jsonl --strategy balanced
```

#### Step 4: Migrate any Imports (if needed)

If your code directly imports from the package, verify imports work:

```bash
python -c "
from automation_dataset_factory import AutomationDatasetFactory
from automation_dataset_factory.factory.ir import Workflow
from automation_dataset_factory.factory.plugins.manager import PluginManager
print('All imports successful')
"
```

#### Step 5: Update Version Pins

If you have version pins in `requirements.txt`, `pyproject.toml`, or CI
configurations:

```text
# Old (internal)
-e git+https://github.com/your-org/internal-repo.git@v21#egg=automation_dataset_factory

# New (public)
automation-dataset-factory>=1.0.0
```

---

### Rollback

If you need to revert to an internal version:

```bash
pip uninstall automation-dataset-factory
pip install -e /path/to/internal/checkout
```

All data files, checkpoints, and configuration are forward and backward
compatible between internal V21 and public 1.0.0.

---

### Frequently Asked Questions

**Q: Do I need to regenerate my datasets?**

No. All datasets produced by V12–V21 are fully compatible with 1.0.0.

**Q: Do I need to retrain my models?**

No. Models trained with V18+ are unaffected by this release.

**Q: Will my existing checkpoint files work?**

Yes. Checkpoint format is unchanged.

**Q: What about custom backend plugins I wrote?**

They continue to work. The `BackendPlugin` ABC interface is unchanged.

**Q: Do I need to update my ontology YAML files?**

No. The ontology format is unchanged.

---

### Support

If you encounter issues during migration:

- **GitHub Issues**: [github.com/Tejas163/automation-dataset-factory/issues](https://github.com/Tejas163/automation-dataset-factory/issues)
- **Documentation**: [automation-dataset-factory.readthedocs.io](https://automation-dataset-factory.readthedocs.io)
- **Troubleshooting Guide**: [docs/Troubleshooting.md](docs/Troubleshooting.md)
- **FAQ**: [docs/FAQ.md](docs/FAQ.md)
