# BioDirFuse

Knowledge graph completion for biomedical link prediction (Disease-Gene, Protein-Chemical, UMLS). This repository implements the **BioDirFuse** architecture, an enhanced version of the original BioGraphFusion model with Direction-aware Query-Attention Propagation (DQAP) and gated tail-aware relation refinement (GateFusion).

## Demo

A walkthrough of the interactive case-study explorer — ranking candidates for an
`(entity, relation)` query and stepping through the attention-weighted reasoning path:

https://github.com/user-attachments/assets/ed3c588f-7a1e-41ef-93ef-9b1a1af043cc

Prefer to try it yourself? **[Open the live demo on Hugging Face Spaces](https://huggingface.co/spaces/NATSTAN/biodirfuse-explorer)**.

## Setup

### Prerequisites

- **Python 3.10 or 3.11** (the project targets 3.10). `torch==2.1.0` and the PyG
  `torch-scatter` wheels have no cp312 build, so **Python 3.12 is not supported**.
- **[uv](https://docs.astral.sh/uv/)** for dependency and environment management.
- ~40 MB for datasets; a GPU is recommended for full training but CPU works for
  the bundled mock quick-run and inference.
- **GPU (`cu121`) targets CUDA 12.1.** `torch` and `torch-scatter` install as
  **prebuilt CUDA 12.1 wheels** (no local compilation), so you only need an NVIDIA
  driver supporting the CUDA 12.1+ runtime — any CUDA 12.x driver works (e.g. a
  CUDA 12.6 host is fine). The CUDA **toolkit** does not need to be installed and its
  version does not need to match.

```bash
# install uv if needed (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows-native (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install dependencies (Linux / macOS)

On Unix the `bash/` scripts are the intended path. `bash/setup.sh` wraps `uv sync`
— pass the PyTorch extra(s) to install (defaults to CPU):

```bash
bash bash/setup.sh             # CPU — any Unix, incl. macOS
bash bash/setup.sh cu121       # GPU — CUDA 12.1
bash bash/setup.sh cu121 dev   # GPU + dev tools (pytest, ruff)
```

**Windows-native** has no bash — run the equivalent `uv sync` command directly
(see the matrix below).

### Environment — OS × hardware matrix (what `setup.sh` runs)

These are the `uv sync` commands `bash/setup.sh` runs under the hood, and the path
to use directly on Windows-native. `cpu` and `cu121` are mutually exclusive PyTorch
builds (declared as conflicting extras in `pyproject.toml`), so `uv` will refuse to
install both at once.

| OS + hardware | Command | Notes |
|---|---|---|
| Linux + NVIDIA GPU (CUDA 12.1) | `uv sync --extra cu121` | Installs `torch` + `torch-scatter` (the latter resolved via the `data.pyg.org` find-links index configured in `pyproject.toml`). Full training speed. |
| Windows-native + NVIDIA GPU (CUDA 12.1) | `uv sync --extra cu121` | Same command as Linux. `torch-scatter` builds from source on some setups; if the build fails, install [MSVC Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) first, or fetch a prebuilt `torch-scatter` wheel for your Python/CUDA combo from `https://data.pyg.org/whl/`. |
| macOS (Apple Silicon / Intel) | `uv sync --extra cpu` | No CUDA. CPU only (MPS is not assumed/used). Fine for the mock quick-run and inference; full-size training will be slow. |
| Any OS, CPU-only (no GPU) | `uv sync --extra cpu` | The `cpu` extra installs `torch` **without** `torch-scatter` — some model paths that depend on `torch-scatter` require the `cu121` extra (a GPU is not strictly required to *have* `torch-scatter`, but the `cpu` extra does not ship it). Use for the mock quick-run, inference, and CPU-safe development. |

```bash
# GPU (CUDA 12.1) — Linux or Windows-native
uv sync --extra cu121

# CPU only — any OS, including macOS
uv sync --extra cpu

# Add development tools (pytest, ruff)
uv sync --extra cpu --extra dev
```

Verify GPU availability after install:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

> `bash bash/setup.sh [extra...]` (above) just wraps these `uv sync` commands for
> Unix. On Windows-native, run `uv sync` directly — it is the cross-OS equivalent.

### Environment variables

Some preprocessing steps call an LLM to canonicalize relations. Create a `.env`
(copy `.env.example`):

```bash
MODEL_NAME="gemini/gemini-2.5-flash"
LLM_API_KEY="your_api_key_here"
```

The LLM key is only required to **re-run** LLM-assisted relation preprocessing.
Training, inference, and the demo do not need it.

## Quick start (mock data, any OS)

`configs/template.yaml` is a self-contained, fully-commented config that runs
out of the box against the bundled `data/mock/` dataset — no download, no GPU,
no dataset config required.

```bash
# Train a tiny model on mock data
uv run biodirfuse-train --config configs/template.yaml --num-epochs 1

# Run inference against the resulting checkpoint (or omit --checkpoint for a
# random-init smoke test)
uv run biodirfuse-infer --config configs/template.yaml \
  --entity disease1 --relation disease_gene --top-k 5
```

`disease1` and `disease_gene` are a valid entity/relation pair present in
`data/mock/`. Add `--checkpoint <path/to/best_*.pt>` to score with a trained
model, `--json` for machine-readable output, or `--hide-known-positives` to
exclude training-graph links from the ranking.

The ablation flags `use_gated_fusion` and `use_dqap` select the BioDirFuse
variant (see [Configuration](#configuration) below).

### `biodirfuse-train` flags

`--config` (required), `--seed`, `--save-dir`, `--num-epochs`,
`--eval-interval`, `--resume-from`, `--max-train-batches`, `--train-batch-sampling`,
`--max-eval-queries`, `--eval-query-sampling`, `--num-threads`, `--require-cuda`,
`--log-to-file`, `--log-level`.

### `biodirfuse-infer` flags

`--config` (required), `--entity` (required), `--relation` (required),
`--top-k` (default 10), `--device` (default cpu), `--checkpoint`,
`--hide-known-positives`, `--json`.

Training metrics (MRR, Hits@K, MAP) are logged to TensorBoard — view them with
`tensorboard --logdir results/`.

## Data

One script downloads and prepares **all four** datasets into `data/`:

```bash
bash bash/download_datasets.sh
```

It fetches Disease-Gene, Protein-Chemical, and UMLS from the Hugging Face Hub (moving
their background-KG files from `facts/` to the `background_knowledge/` layout the configs
reference), and downloads **PharmGKB** from PharmGKB's public API and builds its
deterministic train/valid/test split. The script is fail-fast and safe to re-run.

The **mock** dataset used by the quick start (`data/mock/`) is already bundled — no
download needed for it.

> Because PharmGKB is re-downloaded live and its split rebuilt locally, it may differ
> slightly from the paper's frozen snapshot; the other three come from a fixed mirror.

> **Windows-native** has no bash — run the underlying steps directly: `uv run python
> download_datasets.py` (then move each `data/<ds>/facts/` to `background_knowledge/`,
> and `data/umls/facts.txt` → `data/umls/background_knowledge/facts.txt`), then
> `uv run python scripts/preprocessing/pharmgkb/download_pharmgkb.py` and
> `uv run python scripts/preprocessing/pharmgkb/preprocess_pharmgkb.py`. Or use WSL / Git Bash.

## Reproducing real dataset results

Each dataset ships a **config skeleton** at `configs/<dataset>/default.yaml`
(`pharmgkb`, `stitch`, `umls`, `disgenet`). The dataset wiring is filled in; the
tuned `model:`/`trainer:` hyperparameters are intentionally **not shipped** and
appear as `<SET_ME>` placeholders. To reproduce a real result:

1. Download the dataset ([Data](#data)) so its `data/<...>/` directory exists.
2. Open `configs/<dataset>/default.yaml` and replace every `<SET_ME>` with the
   hyperparameters for the run you want (model dimensions, `use_gated_fusion`,
   `use_dqap`, `refinement_cell`, `gate`, learning rate, etc. — every field is
   documented inline in `configs/template.yaml`). Or start from a fresh copy of
   `configs/template.yaml`.
3. Train:

```bash
uv run biodirfuse-train --config configs/disgenet/default.yaml --log-to-file
```

Outputs (checkpoints `*.pt`, `train.log`, TensorBoard events, JSON metrics) are
written under `results/...` (gitignored). Aggregate finished runs into a CSV with:

```bash
uv run python -m scripts.training.summarize_runs results/my_run --csv summary.csv
```

> `scripts/training/run.py` is kept as a backwards-compatible shim that
> re-exports `biodirfuse.cli.train`; prefer `uv run biodirfuse-train` for new
> work. `bash/relation_preprocessing.sh` (LLM-assisted relation canonicalization
> from raw sources) is an author-only, Unix-only step and is not needed for the
> standard reproduction flow.

## Interactive demo

`app.py` is a Gradio demo that ranks candidate entities for a `(entity, relation)`
query **and uncovers how the model gets there**. A single correlated view shows the
ranked candidates (with names, scores and offline-curated literature evidence) beside
an interactive reasoning graph: ▶ Play animates BioDirFuse's message-passing
frontier one propagation layer at a time — with each step narrated and every edge's
DQAP attention `α` encoded by width/opacity — and **selecting a candidate** (in the
table or the graph) highlights the attention-weighted reasoning path that connects it
to your query and shows a short "why this rank" explanation. Evidence labels are
offline curated, not a live PubMed lookup. It is the same underlying engine as
`biodirfuse-infer` ([Quick start](#quick-start-mock-data-any-os)).

**Try it end to end with zero external data.** Train a mock model, then launch the
demo on that checkpoint — the `mock` dataset uses the loadable
`configs/mock/template.yaml`, so nothing else is required (it appears in the
dropdown only when `CASE_STUDY_MOCK_CHECKPOINT` is set):

```bash
# `&&` launches the demo ONLY if training succeeded, so a failed run can't silently
# fall back to an older checkpoint; `ls -t … | head -1` selects the most recent run.
uv run biodirfuse-train --config configs/mock/template.yaml --num-epochs 1 --save-dir results \
  && CASE_STUDY_MOCK_CHECKPOINT=$(ls -t results/mock/*/best_*.pt | head -1) \
     uv run --extra cpu --extra app python app.py
```

For a **real dataset**, the shipped `configs/<dataset>/default.yaml` is a redacted
skeleton that **will not load as-is** — fill in its `<SET_ME>` hyperparameters first
(see [Reproducing real dataset results](#reproducing-real-dataset-results)), then set
`_CONFIG` to that filled-in file and `_CHECKPOINT` to a model you trained:

```bash
CASE_STUDY_DISGENET_CONFIG=<your-filled-in-config>.yaml \
CASE_STUDY_DISGENET_CHECKPOINT=<path-to-your-checkpoint>.pt \
uv run --extra cpu --extra app python app.py
```

On a Hugging Face Space the ~51 MB checkpoint is fetched from a model repo at
startup instead of being committed. Each dataset is configured independently (it
appears in the dropdown only once its checkpoint is configured). For dataset
`<KEY>` in {`DISGENET`, `STITCH`, `PHARMGKB`, `UMLS`, `MOCK`}:

| Variable | Purpose |
| --- | --- |
| `CASE_STUDY_<KEY>_HF_REPO` | model repo id holding that dataset's checkpoint |
| `CASE_STUDY_<KEY>_HF_FILENAME` | checkpoint filename within that repo |
| `CASE_STUDY_<KEY>_CONFIG` | config path. `MOCK` defaults to the loadable `configs/mock/template.yaml`; the real datasets default to their **redacted** `configs/<dataset>/default.yaml` skeleton, so set this to a filled-in config that matches your checkpoint. |
| `CASE_STUDY_<KEY>_CHECKPOINT` | local checkpoint path (alternative to the HF vars) |
| `CASE_STUDY_<KEY>_HF_TOKEN` | (optional) explicit token for a **private** checkpoint repo; public repos download anonymously — leave unset |

`CASE_STUDY_DEVICE` (default `cpu`) is global. For backward compatibility,
`disgenet` also accepts the bare `CASE_STUDY_CONFIG` / `CASE_STUDY_CHECKPOINT`
/ `CASE_STUDY_HF_REPO` / `CASE_STUDY_HF_FILENAME`.

> **Public checkpoints are downloaded anonymously.** Do **not** leave a stale or
> invalid `HF_TOKEN` secret (or an enabled but broken OAuth login) on the Space —
> an invalid token is sent with the request and makes even a *public* repo fail with
> `Repository Not Found` / `OAuth token signature verification failed`. Set
> `CASE_STUDY_HF_TOKEN` (global) or `CASE_STUDY_<KEY>_HF_TOKEN` only for **private**
> checkpoint repos.

> The demo's curated PharmGKB literature evidence reads
> `data/pharmgkb/raw/relationships.tsv` (part of the author-only PharmGKB
> pipeline, not shipped). Without it the demo still runs and simply falls back to
> raw entity IDs with no curated evidence labels.

## Tests

```bash
uv run pytest            # full suite
uv run ruff check .      # lint
```

## Configuration

Key `model` configuration flags:

- `use_gated_fusion`: (bool) Enable/disable tail-entity gating innovation.
- `refinement_cell`: (`LSTMCell` | `GRUCell` | `RNNCell`) Recurrent cell used for relation refinement.
- `use_dqap`: (bool) Enable/disable Direction-aware Query-Attention Propagation (DQAP).
- `gate`: (`LSTM` | `GRU`) Inter-layer gate for state propagation.

Every field is documented inline in [`configs/template.yaml`](configs/template.yaml).

## Project structure

```text
BioDirFuse/
├── configs/                # YAML configs: template + per-dataset skeletons
│   ├── template.yaml       # generic, fully-commented; runs on mock out of the box
│   ├── umls/ disgenet/     # per-dataset default.yaml skeletons (hyperparameters
│   ├── stitch/ pharmgkb/   #   blanked; fill in to reproduce)
│   └── mock/               # mock configs used by the quick start / tests
│
├── results/                # Output of training runs (logs, checkpoints, TB) — gitignored
│
├── src/biodirfuse/
│   ├── config/             # Pydantic schema and YAML parser
│   ├── dataloader/         # Registry-based DataLoaders
│   ├── models/             # GNN architecture (GatedFusionCRR, DQAP)
│   ├── case_study/         # Inference + reasoning-path engine behind the demo
│   ├── training/           # Trainer logic and Loss
│   └── evaluation/         # Metrics (MRR, Hits@K, MAP)
│
├── baselines/              # KGE + GNN + foundation-model comparison harness
└── tests/                  # Pytest suite
```

