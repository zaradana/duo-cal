"""CLI handler for sampling robustness experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.core.logger import get_logger

logger = get_logger(__name__)


def _derive_prompt_version(prompt_template_path: Path) -> str:
    """Derive prompt version hash matching InferenceOrchestrator convention."""
    if not prompt_template_path.exists():
        return "no_template"
    content = prompt_template_path.read_text()
    return hashlib.sha256(content.encode()).hexdigest()[:8]


def _find_prompt_version_in_cache(cache_dir: Path, model: str, dataset: str) -> str | None:
    """Find the prompt version directory in the cache for a model/dataset pair.

    Returns the hash matching the current prompt template. If the current
    hash can't be computed, falls back to the single available hash (if
    exactly one exists). Returns None if no matching cache is found — the
    caller should skip or re-run rather than use stale data.
    """
    model_ds_dir = cache_dir / model / dataset
    if not model_ds_dir.exists():
        return None
    subdirs = [d.name for d in model_ds_dir.iterdir() if d.is_dir()]
    if not subdirs:
        return None

    # Try to derive the current prompt hash from the template file
    current_hash = _current_prompt_hash_for_dataset(dataset)
    if current_hash and current_hash in subdirs:
        return current_hash

    # If we can't compute the current hash, only return if there's exactly one option
    if current_hash is None and len(subdirs) == 1:
        return subdirs[0]

    # Multiple hashes and none matches current — don't guess
    return None


def _current_prompt_hash_for_dataset(dataset: str) -> str | None:
    """Compute the current prompt template hash for a dataset.

    Reads the prompt template from config/datasets.yaml and hashes it
    the same way InferenceOrchestrator does.
    """
    import hashlib
    from pathlib import Path

    # Try both configs
    for config_path in ["config/datasets.yaml", "config/sampling/datasets.yaml"]:
        try:
            import yaml
            with open(config_path) as f:
                cfg = yaml.safe_load(f)
            ds_cfg = cfg.get("datasets", {}).get(dataset)
            if ds_cfg and "prompt_template" in ds_cfg:
                template_path = ds_cfg["prompt_template"]
                with open(template_path) as f:
                    content = f.read()
                return hashlib.sha256(content.encode()).hexdigest()[:8]
        except (FileNotFoundError, KeyError):
            continue
    return None


def _load_cached_results(
    cache,
    items: list,
    model_name: str,
    dataset: str,
) -> tuple[list, list]:
    """Load cached results for a model/dataset, matching items by ID.

    Finds the prompt version from the cache directory, then loads all items
    that have cached results. Returns (matched_items, matched_results) aligned.
    """
    prompt_version = _find_prompt_version_in_cache(cache.cache_dir, model_name, dataset)
    if prompt_version is None:
        logger.warning(f"No cache found for {model_name}/{dataset}, skipping")
        return [], []

    matched_items = []
    matched_results = []
    for item in items:
        cached = cache.get(model_name, dataset, prompt_version, item.item_id)
        if cached is not None:
            matched_items.append(item)
            matched_results.append(cached)

    if not matched_results:
        logger.warning(f"No cached results for {model_name}/{dataset}, skipping")
        return [], []

    logger.info(f"  {model_name}/{dataset}: {len(matched_results)}/{len(items)} items (pv={prompt_version})")
    return matched_items, matched_results


def cmd_sampling_robustness(args):
    """Dispatch sampling-robustness subcommands."""
    subcmd = args.sr_command
    if subcmd == "simulate":
        _cmd_simulate(args)
    elif subcmd == "analyze":
        _cmd_analyze(args)
    elif subcmd == "figure":
        _cmd_figure(args)
    elif subcmd == "alpha-sweep":
        _cmd_alpha_sweep(args)
    else:
        logger.error(f"Unknown subcommand: {subcmd}")


def _cmd_simulate(args):
    """Experiment A: simulated convergence."""
    from src.data.schemas import ExperimentConfig
    from src.data.dataset import DatasetLoader
    from src.data.cache import InferenceCache
    from src.experiments.convergence_runner import run_convergence_experiment, save_convergence_results

    exp_config = ExperimentConfig.from_yaml(Path(args.config))
    sr_config = exp_config.sampling_robustness

    run_dir = Path(args.run_dir)
    sr_dir = run_dir / "sampling_robustness" / "convergence"
    sr_dir.mkdir(parents=True, exist_ok=True)

    # Build trimmed calibration config for simulation
    from src.data.schemas import CalibrationConfig
    sim_cal = exp_config.calibration.model_copy(update={
        "methods": sr_config.simulate_methods,
        "objectives": sr_config.simulate_objectives,
    })
    logger.info(
        f"Running simulated convergence: N={sr_config.n_values}, trials={sr_config.n_trials}, "
        f"methods={sim_cal.methods}, objectives={sim_cal.objectives}"
    )

    loader = DatasetLoader(
        emotions_config=Path(exp_config.dataset.emotions_config),
        split_ratio=exp_config.dataset.split_ratio,
        seed=exp_config.dataset.seed,
    )
    items = loader.load_emotion(args.dataset)

    cache = InferenceCache()  # uses default cache dir (./cache)
    models = [m for m in exp_config.models if m.supports_logprobs]
    if args.model:
        models = [m for m in models if m.name == args.model]

    for model_config in models:
        matched_items, matched_results = _load_cached_results(
            cache, items, model_config.name, args.dataset,
        )
        if not matched_items:
            continue

        results = run_convergence_experiment(
            items=matched_items, logprobs_results=matched_results,
            calibration_config=sim_cal,
            n_values=sr_config.n_values, n_trials=sr_config.n_trials,
            seed=sr_config.seed,
        )
        out_path = sr_dir / f"{model_config.name}_{args.dataset}.jsonl"
        save_convergence_results(results, out_path)
        logger.info(f"Saved {len(results)} results to {out_path}")


def _cmd_analyze(args):
    """Compute per-model degradation at each N relative to logprobs baseline."""
    from collections import defaultdict
    from src.data.schemas import ExperimentConfig
    from src.experiments.convergence_runner import ConvergenceResult

    import numpy as np

    exp_config = ExperimentConfig.from_yaml(Path(args.config))
    sr_config = exp_config.sampling_robustness

    run_dir = Path(args.run_dir)
    sr_dir = run_dir / "sampling_robustness"
    convergence_dir = sr_dir / "convergence"
    analysis_dir = sr_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Load convergence results
    all_results: list[ConvergenceResult] = []
    if convergence_dir.exists():
        for jsonl_path in convergence_dir.glob("*.jsonl"):
            with open(jsonl_path) as f:
                for line in f:
                    data = json.loads(line)
                    all_results.append(ConvergenceResult(**data))
    logger.info(f"Loaded {len(all_results)} convergence results")

    if not all_results:
        logger.warning("No convergence results found — run 'simulate' first")
        return

    # Load logprobs baselines from metrics.json (RPS, MAE) and agreement.json (kappa)
    baselines: dict[tuple[str, str], dict[str, float]] = {}  # (model, method) -> {rps, mae, kappa}

    mpath = run_dir / "metrics.json"
    if mpath.exists():
        with open(mpath) as f:
            mdata = json.load(f)
        for model_name, methods_data in mdata.items():
            if not isinstance(methods_data, dict):
                continue
            for mk, metrics in methods_data.items():
                if not isinstance(metrics, dict):
                    continue
                # Strip decoder and learning mode suffixes to match convergence method keys
                # e.g. "dirichlet/ce_l2/soft/median/zero" -> "dirichlet/ce_l2/soft"
                parts = mk.split("/")
                method_key = mk
                for suffix in ["/zero", "/few", "/median", "/expected"]:
                    method_key = method_key.rsplit(suffix, 1)[0]
                key = (model_name, method_key)
                if key not in baselines:
                    baselines[key] = {}
                for m in ["rps", "mae"]:
                    val = metrics.get(m)
                    if val is not None:
                        baselines[key][m] = val

    apath = run_dir / "agreement.json"
    if apath.exists():
        with open(apath) as f:
            adata = json.load(f)
        for mk, ag_data in adata.items():
            em = ag_data.get("expert_model", {})
            if not em:
                continue
            method_key = mk
            for suffix in ["/zero", "/few", "/median", "/expected"]:
                method_key = method_key.rsplit(suffix, 1)[0]
            for model_name, model_ag in em.items():
                kappa = model_ag.get("kappa")
                if kappa is not None:
                    key = (model_name, method_key)
                    if key not in baselines:
                        baselines[key] = {}
                    baselines[key]["kappa"] = kappa

    logger.info(f"Loaded baselines for {len(baselines)} (model, method) pairs")

    # Compute degradation at each N
    models = sorted({r.model for r in all_results})
    methods = sorted({r.method for r in all_results})
    n_values = sorted({r.n for r in all_results})
    eval_metrics = sr_config.metrics

    # {model: {method: {n: {metric: {mean, std, pct_change}}}}}
    degradation: dict = {}

    for model in models:
        degradation[model] = {}
        for method in methods:
            method_results = [r for r in all_results if r.model == model and r.method == method]
            if not method_results:
                continue
            degradation[model][method] = {}
            baseline = baselines.get((model, method), {})

            for n in n_values:
                n_results = [r for r in method_results if r.n == n]
                if not n_results:
                    continue
                n_data = {}
                for m in eval_metrics:
                    vals = [getattr(r, m, None) for r in n_results]
                    vals = [v for v in vals if v is not None]
                    if not vals:
                        continue
                    mean_val = float(np.mean(vals))
                    std_val = float(np.std(vals))
                    base = baseline.get(m)
                    if base is not None and base != 0:
                        pct = (mean_val - base) / abs(base) * 100
                    else:
                        pct = None
                    n_data[m] = {"mean": mean_val, "std": std_val, "baseline": base, "pct_change": pct}
                degradation[model][method][n] = n_data

    # Log summary table for DiCE
    # Use the first simulate method+objective as the primary method for reporting
    _sim_method = sr_config.simulate_methods[0] if sr_config.simulate_methods else "dirichlet"
    _sim_obj = sr_config.simulate_objectives[0] if sr_config.simulate_objectives else "ce"
    dice_method = f"{_sim_method}/{_sim_obj}/soft"
    logger.info(f"\n=== Degradation vs logprobs baseline ({dice_method}) ===")
    for m in eval_metrics:
        for n in n_values:
            header = f"  {m.upper()} at N={n}:"
            vals = []
            for model in models:
                entry = degradation.get(model, {}).get(dice_method, {}).get(n, {}).get(m, {})
                pct = entry.get("pct_change")
                if pct is not None:
                    vals.append(f"{model}: {pct:+.0f}%")
                else:
                    vals.append(f"{model}: ---")
            logger.info(f"{header} {', '.join(vals)}")

    # Save
    out_path = analysis_dir / "degradation.json"
    with open(out_path, "w") as f:
        json.dump(degradation, f, indent=2)
    logger.info(f"\nSaved to {out_path}")


def _cmd_figure(args):
    """Render sampling robustness figures."""
    run_dir = Path(args.run_dir)
    sr_dir = run_dir / "sampling_robustness"
    output_dir = sr_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Figures will be saved to {output_dir}")


def _cmd_alpha_sweep(args):
    """Sweep rps_ce alpha parameter."""
    import numpy as np
    from collections import defaultdict

    from src.data.schemas import ExperimentConfig
    from src.data.dataset import DatasetLoader
    from src.data.cache import InferenceCache
    from src.experiments.alpha_sweep import run_alpha_sweep, save_alpha_sweep_results
    from src.figures.alpha_sweep import plot_alpha_sweep, plot_alpha_sweep_kappa, plot_alpha_sweep_top_prob, plot_alpha_sweep_diversity
    from src.figures.styles import save_figure

    exp_config = ExperimentConfig.from_yaml(Path(args.config))

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "alpha_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    alpha_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    loader = DatasetLoader(
        emotions_config=Path(exp_config.dataset.emotions_config),
        split_ratio=exp_config.dataset.split_ratio,
        seed=exp_config.dataset.seed,
    )
    items = loader.load_emotion(args.dataset)

    cache = InferenceCache()  # uses default cache dir (./cache)
    models = [m for m in exp_config.models if m.supports_logprobs]
    if args.model:
        models = [m for m in models if m.name == args.model]

    all_results = []
    for model_config in models:
        matched_items, matched_results = _load_cached_results(
            cache, items, model_config.name, args.dataset,
        )
        if not matched_items:
            continue

        logger.info(f"Alpha sweep: {model_config.name}/{args.dataset}")
        results = run_alpha_sweep(matched_items, matched_results, alpha_values)
        all_results.extend(results)

        out_path = output_dir / f"{model_config.name}_{args.dataset}.jsonl"
        save_alpha_sweep_results(results, out_path)
        logger.info(f"Saved {len(results)} results to {out_path}")

    # Generate figures if we have results
    if all_results:
        by_alpha = defaultdict(list)
        kappa_by_alpha = defaultdict(list)
        top_prob_by_alpha = defaultdict(list)
        diversity_by_alpha = defaultdict(list)
        for r in all_results:
            by_alpha[r.alpha].append(r.rps)
            kappa_by_alpha[r.alpha].append(r.kappa)
            top_prob_by_alpha[r.alpha].append(r.mean_top_prob)
            diversity_by_alpha[r.alpha].append(r.n_unique_modes)

        def _build_sweep(by_alpha_dict):
            data = {}
            for a in alpha_values:
                vals = by_alpha_dict.get(a, [])
                if vals:
                    mean = np.mean(vals)
                    ci = 1.96 * np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                    data[a] = (mean, ci)
            return {"all models": data}

        fig_rps = plot_alpha_sweep(_build_sweep(by_alpha))
        save_figure(fig_rps, output_dir / "alpha_vs_rps")
        logger.info("Saved alpha_vs_rps figure")

        fig_kappa = plot_alpha_sweep_kappa(_build_sweep(kappa_by_alpha))
        save_figure(fig_kappa, output_dir / "alpha_vs_kappa")
        logger.info("Saved alpha_vs_kappa figure")

        fig_tp = plot_alpha_sweep_top_prob(_build_sweep(top_prob_by_alpha))
        save_figure(fig_tp, output_dir / "alpha_vs_top_prob")
        logger.info("Saved alpha_vs_top_prob figure")

        fig_div = plot_alpha_sweep_diversity(_build_sweep(diversity_by_alpha))
        save_figure(fig_div, output_dir / "alpha_vs_diversity")
        logger.info("Saved alpha_vs_diversity figure")
