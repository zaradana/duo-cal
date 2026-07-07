# Calibrating LLM Ratings to Human Consensus Without Retraining

Post-hoc calibration method for LLM ordinal distributions. DUO-Cal extends
Dirichlet calibration with soft ordinal-encoded targets (SORD) and unimodality
regularization, producing consensus-centered, unimodal distributions from frozen
LLM logprobs without model retraining.

**All paper results can be reproduced from the cached predictions without any API calls.**

## Setup

```bash
# Requires Python >= 3.10
pip install uv
uv sync --dev

# Verify installation
uv run pytest tests/ -v
```

## Reproducing paper results

### Step 1: Main pipeline — Table 2, Tables 9-16

Reads pre-cached inference from `cache/`, fits all calibration methods, evaluates on test split.

```bash
DATASETS="amazon onestop asap_set1 asap_set3 asap_set5 csc imdb paraphrase"
for ds in $DATASETS; do
  uv run python -m src.cli.main run --config config/experiment.yaml --dataset "$ds"
done
```

Each run creates `output/<timestamp>_<dataset>/` with `metrics.json`, `agreement.json`, and `predictions.jsonl`.

```bash
# Save output dir names for subsequent steps (replace <ts> with actual timestamp)
DIRS="output/<ts>_amazon output/<ts>_onestop output/<ts>_asap_set1 \
      output/<ts>_asap_set3 output/<ts>_asap_set5 output/<ts>_csc \
      output/<ts>_imdb output/<ts>_paraphrase"
```

### Step 2: Ablation study — Table 3

```bash
# DUO-Cal vs each variant
for method_b in dirichlet/ce_odir/hard dirichlet/ce_orcu/hard dirichlet/sce/hard \
                dirichlet/sce_odir/hard dirichlet/ce/hard dirichlet/sce_orcu/soft; do
  uv run python -m src.cli.main compare --run-dir $DIRS \
    --comparison ablation \
    --ablation-method-a dirichlet/sce_orcu/hard \
    --ablation-method-b "$method_b" \
    --metric all
done
```

### Step 3: Reliability diagrams — Figure 3, Appendix F

```bash
for dir in $DIRS; do
  uv run python -m src.cli.main figure --run-dir "$dir" --figure reliability --no-title
done
```

### Step 4: Sensitivity analysis — Appendix A (Tables 6-7)

DUO-Cal has three hyperparameters: `t` (log-barrier sharpness), `λ` (unimodality weight), and `σ` (SORD bandwidth). The sensitivity CLI sweeps any combination of these with the others held fixed.

```bash
# (t, λ) grid with σ=1.0 (default) — Table 6
uv run python -m src.cli.main sensitivity \
  --config config/experiment.yaml \
  --datasets $DATASETS \
  --output results/sensitivity.csv

# σ sweep with t=2.0, λ=0.1 fixed — Table 7
uv run python -m src.cli.main sensitivity \
  --config config/experiment.yaml \
  --datasets $DATASETS \
  --t-values 2.0 \
  --lambda-values 0.1 \
  --sigma-values 0.5 1.0 2.0 \
  --output results/sigma_sensitivity.csv
```

Default sweep ranges: `t ∈ {0.5, 1.0, 2.0, 3.0}`, `λ ∈ {0.01, 0.05, 0.1, 0.5, 1.0}`, `σ ∈ {1.0}`. Override with `--t-values`, `--lambda-values`, `--sigma-values`.

### Step 5: Bootstrap CIs — Appendix E (Table 18)

```bash
uv run python -m src.cli.main bootstrap-ci \
  --run-dir output/<ts>_paraphrase \
  --output results/bootstrap_paraphrase.csv
```

### Step 6: Sampling simulation — Appendix G (Table 19)

Requires Step 1 output directories (uses cached logprob distributions to simulate sampling).

```bash
for ds in $DATASETS; do
  uv run python -m src.cli.main sampling-robustness simulate \
    --config config/experiment.yaml \
    --dataset "$ds" \
    --run-dir output/<ts>_${ds}
done
```

### Step 7: Per-model improvement — Appendix D (Table 17)

```bash
uv run python -m src.cli.main per-model-improvement \
  --run-dirs $DIRS \
  --output results/per_model_improvement.csv
```

### Step 8: Claude sampling validation — Table 5

Claude Sonnet 4 uses real stochastic samples (pre-cached). N=3 for K≤6, N=7 for K≥10.

```bash
# K≤6 datasets (N=3)
for ds in amazon onestop asap_set1 asap_set3 asap_set5 csc; do
  uv run python -m src.cli.main run \
    --config config/sampling/experiment_n3.yaml --dataset "$ds"
done

# K≥10 datasets (N=7)
for ds in imdb paraphrase; do
  uv run python -m src.cli.main run \
    --config config/sampling/experiment_n7.yaml --dataset "$ds"
done
```

### Step 9: Annotator spread analysis — Appendix B (Table 8)

```bash
uv run python -m src.cli.main annotator-spread
```

## Paper table to step mapping

| Paper element | Step | Appendix |
|--------------|------|----------|
| Table 1 (dataset summary) | — | — |
| Table 2 (main results) | Step 1 | — |
| Table 3 (ablation) | Step 2 | — |
| Table 4 (deployment recommendations) | Summary of Steps 6, 8 | — |
| Table 5 (Claude) | Step 8 | — |
| Figure 1 (method diagram) | — | — |
| Figure 2 (distribution shift) | `uv run python -m src.cli.main figure --run-dir <dir> --figure distribution_shift` | — |
| Figure 3 (reliability) | Step 3 | — |
| Tables 6-7 (t,λ,σ sensitivity) | Step 4 | Appendix A |
| Table 8 (annotator spread) | Step 9 | Appendix B |
| Tables 9-16 (per-dataset results) | Step 1 | Appendix C |
| Table 17 (per-model improvement) | Step 7 | Appendix D |
| Table 18 (bootstrap CI) | Step 5 | Appendix E |
| Figures 4-5 (reliability all models) | Step 3 | Appendix F |
| Table 19 (sampling simulation) | Step 6 | Appendix G |

## Models

| Model | Provider | Size | Logprobs |
|-------|----------|------|----------|
| qwen3-8b | Fireworks | 8B | Yes (top-5) |
| mistral-7b-instruct-v3 | Fireworks | 7B | Yes (top-5) |
| gpt-4.1-mini | OpenAI | -- | Yes (top-20) |
| llama-3.3-70b | Fireworks | 70B | Yes (top-5) |
| qwen3-235b-a22b | Fireworks | 235B | Yes (top-5) |
| gpt-4o | OpenAI | -- | Yes (top-20) |
| claude-sonnet-4 | Anthropic | -- | No (stochastic sampling) |

## Datasets

| Dataset | K | Raters | Items | Domain |
|---------|---|--------|-------|--------|
| Amazon Reviews | 5 | 1 | 250 | Product reviews |
| OneStopEnglish | 3 | 1 | 150 | Reading difficulty |
| ASAP set 1 | 6 | 2 | 300 | Essay scoring |
| ASAP set 3 | 4 | 2 | 200 | Essay scoring |
| ASAP set 5 | 5 | 2 | 250 | Essay scoring |
| CSC Sarcasm | 6 | 4-6 | 300 | Sarcasm rating |
| IMDB | 10 | 1 | 500 | Movie reviews |
| Paraphrase | 11 | 4 | 500 | Semantic similarity |

## Project structure

```
src/
  adapters/       LLM API adapters (OpenAI, Fireworks, Anthropic)
  cli/            CLI commands (run, compare, sensitivity, figure, etc.)
  evaluation/     Calibration methods, metrics, losses, decoding
  pipeline/       Pipeline orchestration
  figures/        Figure generation (reliability diagrams, etc.)
  data/           Dataset loading, caching, schemas
tests/            Test suite (625+ tests)
config/
  experiment.yaml Main config (models, objectives, metrics, hyperparameters)
  datasets.yaml   Dataset registry
  sampling/       Claude sampling configs (N=3, N=7)
prompts/          Prompt templates (one per dataset)
data/             Dataset CSV files
cache/            Pre-cached inference results (7 models × 8 datasets)
```

## Running tests

```bash
uv run pytest tests/ -v
```
