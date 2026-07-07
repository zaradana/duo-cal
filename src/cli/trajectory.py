# src/cli/trajectory.py
"""CLI handler: trajectory mini-pipeline (inference + calibration + plotting)."""
from __future__ import annotations

import asyncio
from pathlib import Path

from src.adapters.factory import build_adapters
from src.core.env import load_dotenv
from src.core.logger import get_logger
from src.data.cache import InferenceCache
from src.data.schemas import ExperimentConfig
from src.inference.inference import InferenceOrchestrator

logger = get_logger(__name__)

# Duplicated in figure.py to avoid circular import
_TITLE_ACRONYMS = {
    "Rps": "RPS", "rps": "RPS",
    "Ece": "ECE", "ece": "ECE",
    "Ace": "ACE", "ace": "ACE",
    "Sce": "SCE", "sce": "SCE",
    "Mae": "MAE", "mae": "MAE",
    "Rmse": "RMSE", "rmse": "RMSE",
    "Nll": "NLL", "nll": "NLL",
    "soft_nll": "Soft NLL",
    "wasserstein_1": "Wasserstein-1",
}


def _fix_title_acronyms(title: str) -> str:
    """Replace known acronyms that .title() or raw keys get wrong."""
    for wrong, right in _TITLE_ACRONYMS.items():
        title = title.replace(wrong, right)
    return title


def _build_trajectory_template(original_path: Path) -> Path:
    """Wrap a prompt template with trajectory-specific 0='not present' instruction.

    Returns a temporary file path containing the modified template.
    The InferenceOrchestrator will hash this modified content, so cache keys
    are distinct from the benchmark pipeline.
    """
    import tempfile

    original = original_path.read_text()

    # Insert "0 = Not Present" at the top of the Scale section
    zero_def = (
        "0 = Not Present\n"
        " The text does not express {{emotion}} at all."
        " The emotion is absent or irrelevant to this message.\n"
    )
    if "Scale:" in original:
        original = original.replace("Scale:\n", "Scale:\n" + zero_def)
    else:
        # No Scale section — prepend instruction
        original = zero_def + "\n" + original

    # Add emphasis before the final return instruction
    emphasis = (
        "\nIMPORTANT: If the text does not express {{emotion}} at all, "
        "you MUST return 0.\n\n"
    )
    if "Return exactly one number" in original:
        original = original.replace(
            "Return exactly one number",
            emphasis + "Return exactly one number",
        )
    else:
        original += "\n" + emphasis

    fd, tmp_path = tempfile.mkstemp(suffix=".txt", prefix="trajectory_prompt_")
    with open(fd, "w") as f:
        f.write(original)
    return Path(tmp_path)


def _resolve_run_config(run_dir: Path, filename: str, fallback: Path | None = None) -> Path | None:
    """Return a config file from the run dir (root or first subdir), with optional fallback."""
    run_copy = run_dir / filename
    if run_copy.exists():
        return run_copy
    for d in sorted(run_dir.iterdir()):
        if d.is_dir():
            candidate = d / filename
            if candidate.exists():
                return candidate
    return fallback


def _resolve_datasets_yaml(run_dir: Path) -> Path:
    """Return the datasets.yaml from the run dir, falling back to config/datasets.yaml."""
    return _resolve_run_config(run_dir, "datasets.yaml", Path("config/datasets.yaml"))


def run_all_trajectories(args, output_dir, save_figure):
    """Run trajectory for every emotion in the registry."""
    from src.data.schemas import EmotionRegistry

    run_dir = Path(args.run_dir)
    datasets_yaml = _resolve_datasets_yaml(run_dir)
    registry = EmotionRegistry.from_yaml(datasets_yaml)
    emotions = [
        name for name, cfg in registry.datasets.items()
        if not getattr(cfg, "internal", False)
    ]
    logger.info(f"Running trajectory for {len(emotions)} emotions: {emotions}")

    for emotion_name in emotions:
        _run_trajectory(args, emotion_name, output_dir, save_figure, registry=registry)


def _run_trajectory(args, emotion_name, output_dir, save_figure, registry=None):
    """Run inference on conversation turns and plot trajectory for one emotion.

    Iterates over all calibration methods/objectives and decoders from config.
    Output: <output_dir>/<emotion>/<model>/<method_objective>/<decoder>/trajectory_expected.{pdf,png}
    """
    from src.analysis.trajectory import load_conversation, build_trajectory_data
    from src.data.dataset import EmotionItem
    from src.figures.trajectory import plot_trajectory_expected

    load_dotenv()

    conversation_path = Path(args.conversation)
    turns = load_conversation(conversation_path, role_filter="user")

    # Look up emotion config for prompt template and label range
    if registry is None:
        from src.data.schemas import EmotionRegistry
        datasets_yaml = _resolve_datasets_yaml(Path(args.run_dir))
        registry = EmotionRegistry.from_yaml(datasets_yaml)
    if emotion_name not in registry.datasets:
        logger.error(f"Unknown emotion: {emotion_name!r}. Check config/datasets.yaml.")
        return
    emotion_config = registry.datasets[emotion_name]

    items = [
        EmotionItem(
            item_id=f"turn_{t['turn_id']:03d}",
            sentence=t["sentence"],
            emotion=emotion_name,
            split="test",
            label_min=0,
            label_max=emotion_config.label_max,
        )
        for t in turns
    ]

    run_dir = Path(args.run_dir)
    config_path = _resolve_run_config(run_dir, "config_snapshot.yaml")
    if config_path is None:
        logger.error("No config_snapshot.yaml found in run dir %s, skipping trajectory", run_dir)
        return

    import numpy as np
    from src.evaluation.decoding import decode_median, decode_mode, decode_expected
    from src.evaluation.stats import softmax
    from src.pipeline.pipeline import build_distributions

    decoder_fns = {
        "median": decode_median,
        "mode": decode_mode,
        "expected": lambda dist, label_min=0: round(decode_expected(dist, label_min)),
    }

    config = ExperimentConfig.from_yaml(config_path)
    adapters = build_adapters(config)
    if not adapters:
        logger.warning("No matching adapters found")
        return

    cache = InferenceCache()
    trajectory_template = _build_trajectory_template(Path(emotion_config.prompt_template))
    orch = InferenceOrchestrator(cache=cache, prompt_template_path=trajectory_template)
    all_results = asyncio.run(orch.run_all(adapters, items, config.inference))

    # Build raw distributions per model (before calibration)
    raw_dists_per_model: dict[str, list[list[float]]] = {}
    for adapter, results in zip(adapters, all_results):
        raw_dists_per_model[adapter.name] = build_distributions(items, results)

    # Determine calibration combos and decoders from config
    methods = config.calibration.methods if config.calibration.methods else ["temperature"]
    objectives = config.calibration.objectives if config.calibration.objectives else ["rps"]
    target_types = config.calibration.target_types if config.calibration.target_types else ["soft"]
    decoders = config.evaluation.decoders if config.evaluation.decoders else ["mode"]
    use_plain = len(methods) == 1 and methods[0] == "temperature"

    # Build list of calibration keys: uncalibrated + each method/objective/target_type/learning_mode
    learning_modes = config.inference.learning_modes if config.inference.learning_modes else ["zero_shot"]
    mode_suffixes = {"zero_shot": "zero", "few_shot": "few"}

    cal_keys = []
    for lm in learning_modes:
        cal_keys.append(f"uncalibrated/{mode_suffixes[lm]}")
    for m in methods:
        for o in objectives:
            for tt in target_types:
                for lm in learning_modes:
                    base = o if use_plain else f"{m}/{o}"
                    cal_keys.append(f"{base}/{tt}/{mode_suffixes[lm]}")

    for cal_key in cal_keys:
        for decoder_name in decoders:
            decode = decoder_fns[decoder_name]

            model_predictions: dict[str, list[int | None]] = {}
            model_distributions: dict[str, list[list[float] | None]] = {}

            for adapter in adapters:
                dists = list(raw_dists_per_model[adapter.name])  # copy

                # Apply calibration from run artifacts
                if cal_key != "uncalibrated" and "/" in cal_key:
                    tau = _load_tau_from_run(
                        run_dir, emotion_name, adapter.name, cal_key,
                    )
                    if tau is not None:
                        eps = 1e-10
                        calibrated = []
                        for dist in dists:
                            pseudo_logits = np.log(np.array(dist) + eps)
                            calibrated.append(softmax(pseudo_logits, tau).tolist())
                        dists = calibrated

                decoded: list[int | None] = []
                kept_dists: list[list[float] | None] = []
                for dist in dists:
                    val = decode(dist, label_min=0)
                    if val and val > 0:
                        decoded.append(val)
                        kept_dists.append(dist)
                    else:
                        decoded.append(None)
                        kept_dists.append(None)
                model_predictions[adapter.name] = decoded
                model_distributions[adapter.name] = kept_dists

            data = build_trajectory_data(turns, model_predictions, model_distributions or None)
            safe_cal = cal_key.replace("/", "_")
            emotion_out = output_dir / emotion_name
            emotion_out.mkdir(parents=True, exist_ok=True)

            for mname in model_distributions:
                single_data = dict(data)
                single_data["models"] = {mname: data["models"][mname]}
                single_data["distributions"] = {mname: data["distributions"][mname]}
                title = _fix_title_acronyms(f"{emotion_name.title()} — {mname} — {cal_key} — {decoder_name}")
                fig = plot_trajectory_expected(single_data, title=title, label_min=0)
                save_figure(fig, emotion_out / f"trajectory_{mname}_{safe_cal}_{decoder_name}")
                import matplotlib.pyplot as _plt
                _plt.close(fig)

    logger.info(f"Saved trajectory for {emotion_name} to {output_dir / emotion_name}")


def _load_tau_from_run(run_dir: Path, emotion: str, model: str, cal_key: str) -> float | None:
    """Load calibration tau from run artifacts.

    Looks in <run_dir>/<emotion>/calibration/<model>_<emotion>_<method>_<objective>.json
    """
    # Strip learning mode suffix (/zero, /few) — artifacts are saved without it
    base_key = cal_key
    for suffix in ("/zero", "/few"):
        if base_key.endswith(suffix):
            base_key = base_key[:-len(suffix)]
            break
    artifact_name = base_key.replace("/", "_")
    # Try emotion subdir first (multi-emotion runs), then root (single-emotion)
    for cal_dir in [
        run_dir / emotion / "calibration",
        run_dir / "calibration",
    ]:
        path = cal_dir / f"{model}_{emotion}_{artifact_name}.json"
        if path.exists():
            import json as _json
            data = _json.loads(path.read_text())
            return data.get("tau")
    return None
