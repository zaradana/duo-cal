# src/cli/figure.py
"""CLI handler: generate publication figures from completed runs."""
from __future__ import annotations

from pathlib import Path

from src.cli.trajectory import _resolve_datasets_yaml
from src.core.logger import get_logger

logger = get_logger(__name__)

# Duplicated in trajectory.py to avoid circular import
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


def _generate_from_emotion_dirs(
    run_dir: Path,
    output_dir: Path,
    fig_type: str,
    file_name: str,
    plot_fn,
) -> None:
    """Generate a figure for every emotion subdir + combined in run_dir.

    Output goes to <output_dir>/<fig_type>/<emotion>/<file_name>.{pdf,png}.
    For single-emotion runs (no subdirs), output goes to <output_dir>/<fig_type>/.
    """
    from src.figures.styles import save_figure

    subdirs = sorted([
        d for d in run_dir.iterdir()
        if d.is_dir() and (d / "metrics.json").exists()
    ])

    import matplotlib.pyplot as _plt

    if subdirs:
        for subdir in subdirs:
            emotion_out = output_dir / fig_type / subdir.name
            emotion_out.mkdir(parents=True, exist_ok=True)
            pretty = _fix_title_acronyms(fig_type.replace("_", " ").title())
            label = "Combined" if subdir.name == "combined" else subdir.name.title()
            fig = plot_fn(subdir, f"{pretty} — {label}")
            save_figure(fig, emotion_out / file_name)
            _plt.close(fig)
    elif (run_dir / "metrics.json").exists():
        type_out = output_dir / fig_type
        type_out.mkdir(parents=True, exist_ok=True)
        fig = plot_fn(run_dir, _fix_title_acronyms(fig_type.replace("_", " ").title()))
        save_figure(fig, type_out / file_name)
        _plt.close(fig)
    else:
        logger.warning(f"No metrics.json found in {run_dir}")


def _extract_mode(segment: str) -> tuple[str, str | None]:
    """Extract learning mode from a key segment.

    Handles both slash-separated ('soft/zero') and underscore-suffixed ('soft_zero').
    Returns (cleaned_segment, mode) or (segment, None).
    """
    if segment in ("zero", "few"):
        return "", segment
    for suffix in ("_zero", "_few"):
        if segment.endswith(suffix):
            return segment[: -len(suffix)], suffix[1:]  # strip leading _
    return segment, None


def _normalize_cal_key(key: str) -> str:
    """Normalize a metrics key, keeping the learning mode suffix.

    Strips decoder from uncalibrated (e.g. uncalibrated/median/zero -> uncalibrated/zero)
    but preserves the learning mode suffix for all keys.
    Handles both slash ('hard/zero') and underscore ('hard_zero') mode suffixes.
    """
    parts = key.split("/")
    # Check last segment for mode (slash-separated: .../zero)
    mode = None
    if parts[-1] in ("zero", "few"):
        mode = parts[-1]
    else:
        # Check for underscore suffix: ..._zero
        _, mode = _extract_mode(parts[-1])

    if parts[0] == "uncalibrated":
        if mode:
            return f"uncalibrated/{mode}"
        return "uncalibrated"
    # Normalize underscore-suffixed keys to slash format
    if mode and not parts[-1] in ("zero", "few"):
        cleaned, _ = _extract_mode(parts[-1])
        parts[-1] = cleaned
        return "/".join(parts) + f"/{mode}"
    return key


def _split_cal_key(key: str) -> tuple[str, str | None]:
    """Split a full metrics key into (prediction_objective, learning_mode).

    'temperature/rps/soft/zero' -> ('temperature/rps/soft', 'zero')
    'greedy/zero' -> ('greedy', 'zero')
    'uncalibrated/zero' -> ('uncalibrated', 'zero')
    'temperature/rps/soft' -> ('temperature/rps/soft', None)
    Also handles underscore format from corrupted runs:
    'temperature/rps/soft_zero' -> ('temperature/rps/soft', 'zero')
    'uncalibrated_zero' -> ('uncalibrated', 'zero')
    """
    parts = key.split("/")
    # Slash-separated mode
    if parts[-1] in ("zero", "few"):
        mode = parts[-1]
        rest = parts[:-1]
        if rest[0] == "uncalibrated":
            return "uncalibrated", mode
        if rest[0] == "greedy":
            return "greedy", mode
        return "/".join(rest), mode
    # Underscore-suffixed mode
    cleaned, mode = _extract_mode(parts[-1])
    if mode:
        if len(parts) == 1:
            # e.g. 'uncalibrated_zero'
            return cleaned if cleaned else parts[0], mode
        parts[-1] = cleaned
        return "/".join(parts), mode
    return key, None


def _load_run_calibration_rows(run_dir: Path) -> list[str]:
    """Discover calibration objective keys from the run's predictions.

    Returns keys matching calibration_objective in predictions.jsonl,
    e.g. ['greedy', 'temperature/rps/soft', 'uncalibrated', ...].
    """
    import json as _json
    # Check subdirs first (multi-emotion), then root (single-emotion)
    for candidate in sorted([d for d in run_dir.iterdir() if d.is_dir()]) + [run_dir]:
        metrics_path = candidate / "metrics.json"
        if metrics_path.exists():
            model_metrics = _json.loads(metrics_path.read_text())
            first_model = next(iter(model_metrics.values()), {})
            objectives = list(dict.fromkeys(
                _normalize_cal_key(k) for k in first_model.keys()
            ))
            return objectives

    return []


def _generate_leaderboard_all(run_dir, output_dir, cal_rows, save_figure):
    """Generate one leaderboard per calibration row, for each emotion."""
    import json as _json
    from src.figures.leaderboard import plot_leaderboard_for_row

    subdirs = sorted([
        d for d in run_dir.iterdir()
        if d.is_dir() and (d / "metrics.json").exists()
    ])

    targets = subdirs if subdirs else ([run_dir] if (run_dir / "metrics.json").exists() else [])

    for subdir in targets:
        model_metrics = _json.loads((subdir / "metrics.json").read_text())
        label = subdir.name if subdirs else ""
        emotion_out = output_dir / "leaderboard" / label if label else output_dir / "leaderboard"
        emotion_out.mkdir(parents=True, exist_ok=True)

        for row_key in cal_rows:
            safe_name = row_key.replace("/", "_")
            obj, mode = _split_cal_key(row_key)
            pretty_label = label.title() if label and label != "combined" else label.capitalize()
            raw_title = f"Leaderboard — {pretty_label} — {row_key}" if pretty_label else f"Leaderboard — {row_key}"
            title = _fix_title_acronyms(raw_title)
            fig = plot_leaderboard_for_row(model_metrics, obj, title=title, learning_mode=mode)
            save_figure(fig, emotion_out / safe_name)
            import matplotlib.pyplot as _plt
            _plt.close(fig)

    logger.info(f"Generated leaderboard for {len(cal_rows)} calibration rows")


def cmd_figure(args):
    """Generate publication figures from a completed run."""
    import matplotlib
    matplotlib.use("Agg")
    from src.figures.styles import save_figure

    run_dirs = [Path(d) for d in args.run_dir]
    run_dir = run_dirs[0]  # primary dir for single-dir figures
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    show_title = not getattr(args, "no_title", False)

    figures_to_generate = (
        ["dataset_stats", "leaderboard", "reliability", "agreement", "sharpness", "calibration_confidence", "score_distribution"]
        if args.figure == "all"
        else [args.figure]
    )

    cal_rows = _load_run_calibration_rows(run_dir)

    for fig_name in figures_to_generate:
        if fig_name == "dataset_stats":
            from src.figures.dataset_stats import plot_dataset_stats
            from src.data.schemas import EmotionRegistry

            datasets_yaml = _resolve_datasets_yaml(run_dir)
            registry = EmotionRegistry.from_yaml(datasets_yaml)
            data_dir = Path(args.data_dir) if args.data_dir else Path("data")

            emotions = sorted([
                d.name for d in run_dir.iterdir()
                if d.is_dir() and d.name != "combined" and d.name != "figures"
                and (d / "metrics.json").exists()
            ])
            if not emotions:
                logger.warning("No emotion subdirs found in run, skipping dataset_stats")
                continue

            # Get label range from registry for the first emotion
            first_cfg = registry.datasets.get(emotions[0])
            label_min = first_cfg.label_min if first_cfg else 1
            label_max = first_cfg.label_max if first_cfg else 10

            fig = plot_dataset_stats(data_dir, emotions, label_min=label_min, label_max=label_max)
            ds_out = output_dir / "dataset_stats"
            ds_out.mkdir(parents=True, exist_ok=True)
            save_figure(fig, ds_out / "dataset_stats")
            import matplotlib.pyplot as _plt
            _plt.close(fig)
            logger.info(f"Saved dataset_stats to {ds_out}")

        elif fig_name == "topic_distribution":
            from src.figures.topic_distribution import plot_topic_distribution
            import asyncio as _asyncio
            import matplotlib.pyplot as _plt

            data_dir = Path(args.data_dir) if args.data_dir else Path("data")
            td_out = output_dir / "topic_distribution"
            td_out.mkdir(parents=True, exist_ok=True)

            # Limit to emotions present in the run
            run_emotions = sorted([
                d.name for d in run_dir.iterdir()
                if d.is_dir() and d.name not in ("combined", "figures", "tables", "calibration")
                and (d / "metrics.json").exists()
            ])
            # Single-emotion run: infer from config or predictions
            if not run_emotions and (run_dir / "predictions.jsonl").exists():
                import json as _json_td
                with open(run_dir / "predictions.jsonl") as _pf:
                    _first = _pf.readline()
                if _first:
                    _em = _json_td.loads(_first).get("emotion")
                    if _em:
                        run_emotions = [_em]

            # Auto-extract topics for emotions missing topics.csv
            for emotion in run_emotions:
                emotion_dir = data_dir / emotion
                if emotion_dir.is_dir() and (emotion_dir / "reference.csv").exists() and not (emotion_dir / "topics.csv").exists():
                    from src.core.env import load_dotenv
                    from src.topics.extraction import run_topic_extraction
                    load_dotenv()
                    logger.info(f"Running topic-extract for {emotion}...")
                    _asyncio.run(run_topic_extraction(data_dir=emotion_dir))

            for emotion in run_emotions:
                topics_csv = data_dir / emotion / "topics.csv"
                if topics_csv.exists():
                    fig = plot_topic_distribution(topics_csv, emotion)
                    save_figure(fig, td_out / emotion)
                    _plt.close(fig)
                    logger.info(f"Saved topic_distribution for {emotion}")

        elif fig_name == "leaderboard":
            import json as _json
            from src.figures.leaderboard import plot_leaderboard_for_row
            _generate_leaderboard_all(run_dir, output_dir, cal_rows, save_figure)

        elif fig_name == "reliability":
            from src.figures.reliability import plot_reliability_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "reliability", safe_name,
                    lambda d, title, ck=obj, m=mode, st=show_title: plot_reliability_from_run(
                        d, objective=ck, learning_mode=m, title=title, show_title=st,
                    ),
                )

        elif fig_name == "agreement":
            from src.figures.agreement import plot_agreement_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "agreement", safe_name,
                    lambda d, title, ck=obj, m=mode: plot_agreement_from_run(
                        d, objective=ck, learning_mode=m, title=title,
                    ),
                )

        elif fig_name == "crowd_agreement":
            from src.figures.agreement import plot_crowd_agreement_from_run
            from src.figures.styles import save_figure as _save_fig
            import matplotlib.pyplot as _plt2
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                subdirs = sorted([
                    d for d in run_dir.iterdir()
                    if d.is_dir() and (d / "agreement.json").exists()
                ])
                targets = subdirs if subdirs else ([run_dir] if (run_dir / "agreement.json").exists() else [])
                for subdir in targets:
                    emotion_out = output_dir / "crowd_agreement" / subdir.name if subdirs else output_dir / "crowd_agreement"
                    emotion_out.mkdir(parents=True, exist_ok=True)
                    label = "Combined" if subdir.name == "combined" else subdir.name.title()
                    pretty = _fix_title_acronyms("Crowd Agreement")
                    fig = plot_crowd_agreement_from_run(subdir, objective=obj, learning_mode=mode, title=f"{pretty} — {label}")
                    if fig is not None:
                        _save_fig(fig, emotion_out / safe_name)
                        _plt2.close(fig)

        elif fig_name == "trajectory":
            if not args.conversation:
                logger.warning("--conversation required for trajectory figure, skipping")
                continue
            from src.cli.trajectory import run_all_trajectories
            run_all_trajectories(args, output_dir, save_figure)

        elif fig_name == "sharpness":
            from src.figures.sharpness import plot_sharpness_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "sharpness", safe_name,
                    lambda d, title, ck=obj, m=mode: plot_sharpness_from_run(
                        d, objective=ck, learning_mode=m, title=title,
                    ),
                )

        elif fig_name == "calibration_confidence":
            from src.figures.calibration_confidence import plot_calibration_confidence_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "calibration_confidence", safe_name,
                    lambda d, title, ck=obj, m=mode, st=show_title: plot_calibration_confidence_from_run(
                        d, objective=ck, learning_mode=m, title=title, show_title=st,
                    ),
                )

        elif fig_name == "score_distribution":
            from src.figures.score_distribution import plot_score_distribution_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "score_distribution", safe_name,
                    lambda d, title, ck=obj, m=mode: plot_score_distribution_from_run(
                        d, objective=ck, learning_mode=m, title=title,
                    ),
                )

        elif fig_name == "distribution_shift":
            from src.figures.distribution_shift import plot_distribution_shift_from_run
            for cal_key in cal_rows:
                safe_name = cal_key.replace("/", "_")
                obj, mode = _split_cal_key(cal_key)
                _generate_from_emotion_dirs(
                    run_dir, output_dir, "distribution_shift", safe_name,
                    lambda d, title, ck=obj, m=mode, st=show_title: plot_distribution_shift_from_run(
                        d, objective=ck, learning_mode=m, title=title, show_title=st,
                    ),
                )

        elif fig_name in ("length_mae", "length_agreement", "length_confidence", "length_heatmap"):
            import matplotlib.pyplot as _plt_len
            from src.figures.length_analysis import (
                plot_length_mae_from_run,
                plot_length_agreement_from_run,
                plot_length_confidence_from_run,
                plot_length_heatmap_from_run,
            )
            _len_plot_fns = {
                "length_mae": plot_length_mae_from_run,
                "length_confidence": plot_length_confidence_from_run,
                "length_heatmap": plot_length_heatmap_from_run,
            }
            # length_agreement handled separately below (requires expert_paths for expert-expert baseline)

            # Discover emotion subdirs (multi-emotion) or root (single-emotion)
            _all_pred_dirs = sorted([
                d for d in run_dir.iterdir()
                if d.is_dir() and (d / "predictions.jsonl").exists()
                and d.name != "figures"
            ])
            emotion_subdirs = [d for d in _all_pred_dirs if d.name != "combined"]
            _combined_dir = next((d for d in _all_pred_dirs if d.name == "combined"), None)
            data_dir = Path("data")
            targets = emotion_subdirs if emotion_subdirs else (
                [run_dir] if (run_dir / "predictions.jsonl").exists() else []
            )
            if _combined_dir is not None and emotion_subdirs:
                targets = list(targets) + [_combined_dir]

            # Load registry for label range lookups
            from src.data.schemas import EmotionRegistry
            _len_datasets_yaml = _resolve_datasets_yaml(run_dir)
            _len_registry = EmotionRegistry.from_yaml(_len_datasets_yaml) if _len_datasets_yaml.exists() else None

            for subdir in targets:
                if emotion_subdirs:
                    emotion_name = subdir.name
                else:
                    # Single-emotion run: read emotion name from config_snapshot
                    snapshot_path = run_dir / "config_snapshot.yaml"
                    if snapshot_path.exists():
                        import yaml as _yaml
                        _snap = _yaml.safe_load(snapshot_path.read_text())
                        _snap_emotion = _snap.get("emotion")
                        emotion_name = _snap_emotion if isinstance(_snap_emotion, str) else None
                    else:
                        emotion_name = None
                    # Fallback: read from first predictions.jsonl record
                    if not emotion_name:
                        _pred_path = run_dir / "predictions.jsonl"
                        if _pred_path.exists():
                            import json as _json_len
                            with open(_pred_path) as _pf:
                                _first_line = _pf.readline()
                            if _first_line:
                                _emotion_name = _json_len.loads(_first_line).get("emotion")
                                emotion_name = _emotion_name if isinstance(_emotion_name, str) else None
                    if not emotion_name:
                        emotion_name = run_dir.name

                if subdir.name == "combined" and emotion_subdirs:
                    # Build a merged reference from all per-emotion reference.csvs
                    import pandas as _pd_ref
                    import tempfile as _tmpfile
                    _ref_dfs = []
                    for _sdir in emotion_subdirs:
                        _srp = data_dir / _sdir.name / "reference.csv"
                        if _srp.exists():
                            _ref_dfs.append(_pd_ref.read_csv(_srp))
                    if not _ref_dfs:
                        logger.warning(f"No per-emotion reference.csvs found for combined, skipping {fig_name}")
                        continue
                    _merged_ref = _pd_ref.concat(_ref_dfs, ignore_index=True).drop_duplicates("item_id")
                    _tmp_ref = _tmpfile.NamedTemporaryFile(
                        mode="w", suffix=".csv", delete=False, prefix="combined_ref_"
                    )
                    _merged_ref.to_csv(_tmp_ref.name, index=False)
                    _tmp_ref.close()
                    ref_path = Path(_tmp_ref.name)
                    expert_paths = []  # no combined expert CSVs
                else:
                    ref_path = data_dir / emotion_name / "reference.csv"
                    if not ref_path.exists():
                        logger.warning(f"reference.csv not found at {ref_path}, skipping {fig_name} for {emotion_name}")
                        continue
                    # Resolve expert CSVs for length_agreement
                    expert_paths = sorted((data_dir / emotion_name).glob("expert*.csv"))

                # Get label range for this emotion from registry
                _sent_cfg = _len_registry.datasets.get(emotion_name) if _len_registry else None
                _label_min = _sent_cfg.label_min if _sent_cfg else 1
                _label_max = _sent_cfg.label_max if _sent_cfg else 10

                # Discover agreement metrics from agreement.json for length_agreement
                if fig_name == "length_agreement":
                    import json as _json_agr
                    _agr_path = subdir / "agreement.json"
                    _agr_metrics = ["kappa", "spearman_rho", "alpha"]
                    if _agr_path.exists():
                        _agr = _json_agr.loads(_agr_path.read_text())
                        _baseline = _agr.get("baseline", {}).get("expert_expert", {})
                        _discovered = [k for k in _baseline if not k.endswith("_ci") and k != "spearman_p_value"]
                        if _discovered:
                            _agr_metrics = _discovered

                # Pre-scan predictions.jsonl to find which (objective, learning_mode) pairs have records
                _pred_file = subdir / "predictions.jsonl"
                _available_pairs: set[tuple[str, str]] = set()
                if _pred_file.exists():
                    import json as _json_scan
                    with open(_pred_file) as _pf_scan:
                        for _line in _pf_scan:
                            _rec = _json_scan.loads(_line)
                            _co = _rec.get("calibration_objective")
                            _lm = _rec.get("learning_mode", "")
                            if _co:
                                _available_pairs.add((_co, _lm))

                for cal_key in cal_rows:
                    obj, mode = _split_cal_key(cal_key)
                    if (obj, mode or "") not in _available_pairs:
                        continue
                    safe_name = cal_key.replace("/", "_")
                    emotion_out = output_dir / fig_name / subdir.name if emotion_subdirs else output_dir / fig_name
                    emotion_out.mkdir(parents=True, exist_ok=True)
                    pretty_fig = _fix_title_acronyms(fig_name.replace("_", " ").title())
                    label = "Combined" if subdir.name == "combined" else subdir.name.title()
                    title_str = f"{pretty_fig} — {label}" if emotion_subdirs else pretty_fig
                    if fig_name == "length_agreement":
                        for _am in _agr_metrics:
                            _am_title = f"{title_str} ({_am})"
                            fig = plot_length_agreement_from_run(
                                subdir, ref_path, expert_paths, objective=obj, learning_mode=mode, title=_am_title,
                                label_min=_label_min, label_max=_label_max, metric=_am,
                            )
                            save_figure(fig, emotion_out / f"{safe_name}_{_am}")
                            _plt_len.close(fig)
                    elif fig_name == "length_confidence":
                        fig_tp, fig_ov = plot_length_confidence_from_run(
                            subdir, ref_path, objective=obj, learning_mode=mode, title=title_str,
                        )
                        save_figure(fig_tp, emotion_out / f"{safe_name}_top_prob")
                        save_figure(fig_ov, emotion_out / f"{safe_name}_ordinal_variance")
                        _plt_len.close(fig_tp)
                        _plt_len.close(fig_ov)
                    else:
                        fig = _len_plot_fns[fig_name](subdir, ref_path, objective=obj, learning_mode=mode, title=title_str)
                        save_figure(fig, emotion_out / safe_name)
                        _plt_len.close(fig)

    import matplotlib.pyplot as _plt
    _plt.close("all")
