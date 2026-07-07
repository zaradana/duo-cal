# src/reporting.py
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml


# Base agreement metrics: (config_key, display_name, value_key)
_AGR_METRICS = [
    ("kappa", "kappa", "kappa"),
    ("spearman", "spearman_rho", "spearman_rho"),
    ("alpha", "alpha", "alpha"),
]


def _filter_agr_metrics(
    metrics: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return (display, value_key) tuples filtered by config keys."""
    return [
        (disp, val)
        for cfg, disp, val in _AGR_METRICS
        if metrics is None or cfg in metrics
    ]

# Per-model agreement pairs: (prefix, agreement_key)
_AGR_MODEL_PAIRS = [
    ("expert", "expert_model"),
    ("crowd", "crowd_model"),
]

# Baseline agreement pairs: (label, agreement_key)
_AGR_BASELINE_PAIRS = [
    ("expert_expert", "expert_expert"),
    ("crowd_expert", "crowd_expert"),
]


def _prefixed_agr_columns(
    prefix: str,
    agr_metrics: list[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Generate prefixed (display, val_key) tuples."""
    base = agr_metrics if agr_metrics is not None else _filter_agr_metrics()
    return [
        (f"{prefix}_{disp}", f"{prefix}_{val}")
        for disp, val in base
    ]


def _extract_agreement_values(em: dict, prefix: str = "") -> dict[str, float | str]:
    """Flatten one agreement dict into column values, optionally prefixed."""
    if not em:
        return {}
    p = f"{prefix}_" if prefix else ""
    row: dict[str, float | str] = {}
    row[f"{p}kappa"] = em.get("kappa", "")
    row[f"{p}spearman_rho"] = em.get("spearman_rho", "")
    row[f"{p}alpha"] = em.get("alpha", "")
    return row


# ---------------------------------------------------------------------------
# Performance table (metrics only, no agreement)
# ---------------------------------------------------------------------------

def build_performance_rows(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    metric_names: list[str] | None = None,
) -> tuple[list[str], list[dict]]:
    """Build rows for model performance metrics.

    Returns (columns, rows) where each row has 'model' and 'objective'.
    When metric_names is provided, only include those keys (plus tau).
    CI suffix keys are expanded as {metric}_ci_lower / {metric}_ci_upper flat columns.
    Row dicts also retain the original {metric}_ci tuple for console formatting.
    """
    if not model_metrics:
        return [], []

    # Collect all available scalar keys from the data
    available_keys: list[str] = []
    for rows in model_metrics.values():
        for row_vals in rows.values():
            for k in row_vals:
                if k in available_keys or k.endswith("_ci") or k == "tau":
                    continue
                available_keys.append(k)

    # When metric_names is provided, use its order and filter; otherwise use data order
    if metric_names is not None:
        scalar_keys = [k for k in metric_names if k in available_keys]
    else:
        scalar_keys = available_keys

    # Which scalar metrics have CI data anywhere
    ci_metrics: set[str] = set()
    for rows in model_metrics.values():
        for row_vals in rows.values():
            for k in scalar_keys:
                if f"{k}_ci" in row_vals:
                    ci_metrics.add(k)

    # Flat column list: scalar, then ci_lower/ci_upper pair, then tau
    columns: list[str] = []
    for k in scalar_keys:
        columns.append(k)
        if k in ci_metrics:
            columns.append(f"{k}_ci_lower")
            columns.append(f"{k}_ci_upper")
    has_tau = any(
        "tau" in rv
        for rows in model_metrics.values()
        for rv in rows.values()
    )
    if has_tau:
        columns.append("tau")

    out_rows: list[dict] = []
    for model_name, rows in model_metrics.items():
        for row_label, row_vals in rows.items():
            row: dict = {"model": model_name, "objective": row_label}
            for k in scalar_keys:
                row[k] = row_vals.get(k, "")
                ci = row_vals.get(f"{k}_ci")
                if ci is not None:
                    row[f"{k}_ci"] = ci           # kept for console _fmt_val_ci
                    row[f"{k}_ci_lower"] = ci[0]
                    row[f"{k}_ci_upper"] = ci[1]
                else:
                    row[f"{k}_ci_lower"] = ""
                    row[f"{k}_ci_upper"] = ""
            if has_tau:
                row["tau"] = row_vals.get("tau", "")
            out_rows.append(row)

    return columns, out_rows


def format_performance_table(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    metric_names: list[str] | None = None,
) -> str:
    """Format model performance metrics as a terminal-friendly table."""
    columns, rows = build_performance_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return "No results."

    # Display columns: skip _ci_lower/_ci_upper (shown inline with scalar)
    display_cols = [c for c in columns if not c.endswith(("_ci_lower", "_ci_upper"))]

    name_width = max(len(r["model"]) for r in rows) + 2
    label_width = max(max(len(r["objective"]) for r in rows), 14) + 2
    col_width = max(max((len(c) for c in display_cols), default=8), 22) + 2

    header = "Model".ljust(name_width + label_width)
    for c in display_cols:
        header += c.ljust(col_width)
    sep = "-" * len(header)

    best_set = _find_best_per_model(rows, display_cols)

    lines = [header, sep]
    prev_model = None
    prev_method = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        method = _method_prefix(row["objective"])
        if prev_model is not None and model != prev_model:
            lines.append(sep)
        elif model == prev_model and method != prev_method:
            lines.append("")
        name_col = model.ljust(name_width) if model != prev_model else "".ljust(name_width)
        line = name_col + row["objective"].ljust(label_width)
        for c in display_cols:
            val = row.get(c)
            ci = row.get(f"{c}_ci")
            star = (row_idx, c) in best_set
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                line += _fmt_val_ci(val, ci, col_width, star=star)
            else:
                line += _fmt_val(val, col_width, star=star)
        lines.append(line)
        prev_model = model
        prev_method = method

    return "\n".join(lines)


def export_performance_csv(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    path: Path,
    metric_names: list[str] | None = None,
) -> None:
    """Export model performance metrics as CSV."""
    columns, rows = build_performance_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "objective"] + columns)
        for row in rows:
            writer.writerow([row.get("model", ""), row.get("objective", "")] +
                            [row.get(c, "") for c in columns])


# ---------------------------------------------------------------------------
# Confidence table (top_prob, within_1_prob, etc.)
# ---------------------------------------------------------------------------

def build_confidence_rows(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    metric_names: list[str] | None = None,
) -> tuple[list[str], list[dict]]:
    """Build rows for confidence metrics (top_prob, within_1_prob, etc.) + tau.

    CI suffix keys are expanded as {metric}_ci_lower / {metric}_ci_upper flat columns.
    Row dicts also retain the original {metric}_ci tuple for console formatting.
    """
    if not model_metrics:
        return [], []

    metric_keys: list[str] = []
    for rows in model_metrics.values():
        for row_vals in rows.values():
            for k in row_vals:
                if k in metric_keys or k.endswith("_ci") or k == "tau":
                    continue
                if metric_names is not None and k not in metric_names:
                    continue
                metric_keys.append(k)

    # Which metrics have CI data anywhere
    ci_metrics: set[str] = set()
    for rows in model_metrics.values():
        for row_vals in rows.values():
            for k in metric_keys:
                if f"{k}_ci" in row_vals:
                    ci_metrics.add(k)

    # Flat column list: scalar, then ci_lower/ci_upper pair, then tau
    columns: list[str] = []
    for k in metric_keys:
        columns.append(k)
        if k in ci_metrics:
            columns.append(f"{k}_ci_lower")
            columns.append(f"{k}_ci_upper")
    has_tau = any(
        "tau" in row_vals
        for rows in model_metrics.values()
        for row_vals in rows.values()
    )
    if has_tau:
        columns.append("tau")

    out_rows: list[dict] = []
    for model_name, rows in model_metrics.items():
        for row_label, row_vals in rows.items():
            if row_label == "greedy":
                continue
            row: dict = {"model": model_name, "objective": row_label}
            for k in metric_keys:
                row[k] = row_vals.get(k, "")
                ci = row_vals.get(f"{k}_ci")
                if ci is not None:
                    row[f"{k}_ci"] = ci
                    row[f"{k}_ci_lower"] = ci[0]
                    row[f"{k}_ci_upper"] = ci[1]
                else:
                    row[f"{k}_ci_lower"] = ""
                    row[f"{k}_ci_upper"] = ""
            if has_tau:
                row["tau"] = row_vals.get("tau", "")
            out_rows.append(row)

    return columns, out_rows


def format_confidence_table(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    metric_names: list[str] | None = None,
) -> str:
    """Format confidence metrics as a terminal-friendly table."""
    columns, rows = build_confidence_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return ""

    # Display columns: skip _ci_lower/_ci_upper (shown inline with scalar)
    display_cols = [c for c in columns if not c.endswith(("_ci_lower", "_ci_upper"))]

    name_width = max(len(r["model"]) for r in rows) + 2
    label_width = max(max(len(r["objective"]) for r in rows), 14) + 2
    col_width = max(max((len(c) for c in display_cols), default=8), 22) + 2

    header = "Model".ljust(name_width + label_width)
    for c in display_cols:
        header += c.ljust(col_width)
    sep = "-" * len(header)
    best_set = _find_best_per_model(rows, display_cols)
    lines = [header, sep]
    prev_model = None
    prev_method = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        method = _method_prefix(row["objective"])
        if prev_model is not None and model != prev_model:
            lines.append(sep)
        elif model == prev_model and method != prev_method:
            lines.append("")
        name_col = model.ljust(name_width) if model != prev_model else "".ljust(name_width)
        line = name_col + row["objective"].ljust(label_width)
        for c in display_cols:
            val = row.get(c)
            ci = row.get(f"{c}_ci")
            star = (row_idx, c) in best_set
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                line += _fmt_val_ci(val, ci, col_width, star=star)
            else:
                line += _fmt_val(val, col_width, star=star)
        lines.append(line)
        prev_model = model
        prev_method = method
    return "\n".join(lines)


def export_confidence_csv(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    path: Path,
    metric_names: list[str] | None = None,
) -> None:
    """Export confidence metrics as CSV."""
    columns, rows = build_confidence_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "objective"] + columns)
        for row in rows:
            writer.writerow([row.get("model", ""), row.get("objective", "")] +
                            [row.get(c, "") for c in columns])


# ---------------------------------------------------------------------------
# Model agreement table (expert-model, crowd-model per objective)
# ---------------------------------------------------------------------------

def build_model_agreement_rows(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    agreement: dict[str, dict] | None = None,
    metrics: list[str] | None = None,
) -> tuple[list[str], list[dict]]:
    """Build rows for per-model agreement (expert-model + crowd-model).

    Args:
        metrics: which agreement metrics to include (e.g. ["kappa", "spearman", "alpha"]).
            None means all.

    Returns (columns, rows) where each row has 'model' and 'objective'.
    """
    if not model_metrics or not agreement:
        return [], []

    filtered = _filter_agr_metrics(metrics)

    # Detect which per-model agreement pairs are present (skip baseline key)
    active_pairs: list[tuple[str, str]] = []
    for prefix, agr_key in _AGR_MODEL_PAIRS:
        for key, agr in agreement.items():
            if key != "baseline" and agr_key in agr:
                active_pairs.append((prefix, agr_key))
                break

    if not active_pairs:
        return [], []

    agr_columns: list[str] = []
    for prefix, _ in active_pairs:
        for _, val_key in _prefixed_agr_columns(prefix, filtered):
            agr_columns.append(val_key)

    out_rows: list[dict] = []
    for model_name, rows in model_metrics.items():
        for row_label in rows:
            row: dict = {"model": model_name, "objective": row_label}
            for prefix, agr_key in active_pairs:
                agr = agreement.get(row_label, {})
                pair_data = agr.get(agr_key, {}).get(model_name, {})
                row.update(_extract_agreement_values(pair_data, prefix=prefix))
            for col in agr_columns:
                row.setdefault(col, "")
            out_rows.append(row)

    return agr_columns, out_rows


def format_model_agreement_table(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    agreement: dict[str, dict] | None = None,
    metrics: list[str] | None = None,
) -> str:
    """Format per-model agreement as a terminal-friendly table."""
    columns, rows = build_model_agreement_rows(model_metrics, agreement, metrics=metrics)
    if not rows:
        return ""

    filtered = _filter_agr_metrics(metrics)

    # Build display groups from active columns
    agr_display_groups: list[tuple[str, str]] = []
    col_set = set(columns)
    for prefix, _ in _AGR_MODEL_PAIRS:
        for disp, val in _prefixed_agr_columns(prefix, filtered):
            if val in col_set:
                agr_display_groups.append((disp, val))

    name_width = max(len(r["model"]) for r in rows) + 2
    label_width = max(max(len(r["objective"]) for r in rows), 14) + 2
    col_width = 22

    header = "Model".ljust(name_width + label_width)
    for disp, _ in agr_display_groups:
        header += disp.ljust(col_width)
    sep = "-" * len(header)

    agr_val_keys = [val_key for _, val_key in agr_display_groups]
    best_set = _find_best_per_model(rows, agr_val_keys)

    lines = [header, sep]
    prev_model = None
    prev_method = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        method = _method_prefix(row["objective"])
        if prev_model is not None and model != prev_model:
            lines.append(sep)
        elif model == prev_model and method != prev_method:
            lines.append("")
        name_col = model.ljust(name_width) if model != prev_model else "".ljust(name_width)
        line = name_col + row["objective"].ljust(label_width)
        for _, val_key in agr_display_groups:
            val = row.get(val_key)
            star = (row_idx, val_key) in best_set
            line += _fmt_val(val, col_width, star=star)
        lines.append(line)
        prev_model = model
        prev_method = method

    return "\n".join(lines)


def export_model_agreement_csv(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    agreement: dict[str, dict],
    path: Path,
    metrics: list[str] | None = None,
) -> None:
    """Export per-model agreement as CSV."""
    columns, rows = build_model_agreement_rows(model_metrics, agreement, metrics=metrics)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "objective"] + columns)
        for row in rows:
            writer.writerow([row.get("model", ""), row.get("objective", "")] +
                            [row.get(c, "") for c in columns])


# ---------------------------------------------------------------------------
# Baseline agreement table (expert-expert, crowd-expert — not per-model)
# ---------------------------------------------------------------------------

def build_baseline_agreement_rows(
    agreement: dict[str, dict] | None,
    metrics: list[str] | None = None,
) -> tuple[list[str], list[dict]]:
    """Build rows for baseline (non-model) agreement: expert-expert, crowd-expert.

    These metrics are independent of calibration, so we take them from the first
    objective that has them (they're identical across objectives).

    Args:
        metrics: which agreement metrics to include (e.g. ["kappa", "spearman", "alpha"]).
            None means all.

    Returns (columns, rows) where each row has 'pair'.
    """
    if not agreement:
        return [], []

    filtered = _filter_agr_metrics(metrics)
    agr_cols: list[str] = []
    for _, val in filtered:
        agr_cols.append(val)

    baseline = agreement.get("baseline", {})
    out_rows: list[dict] = []
    for pair_label, agr_key in _AGR_BASELINE_PAIRS:
        pair_data = baseline.get(agr_key)
        if pair_data:
            row: dict = {"pair": pair_label}
            row.update(_extract_agreement_values(pair_data))
            out_rows.append(row)

    if not out_rows:
        return [], []
    return agr_cols, out_rows


def format_baseline_agreement_table(
    agreement: dict[str, dict] | None,
    metrics: list[str] | None = None,
) -> str:
    """Format expert-expert and crowd-expert agreement as terminal table."""
    columns, rows = build_baseline_agreement_rows(agreement, metrics=metrics)
    if not rows:
        return ""

    filtered = _filter_agr_metrics(metrics)
    pair_width = max(len(r["pair"]) for r in rows) + 2
    col_width = 22

    agr_groups = [(disp, val) for disp, val in filtered
                  if val in columns]

    header = "Pair".ljust(pair_width)
    for disp, _ in agr_groups:
        header += disp.ljust(col_width)
    sep = "-" * len(header)

    lines = [header, sep]
    for row in rows:
        line = row["pair"].ljust(pair_width)
        for _, val_key in agr_groups:
            val = row.get(val_key)
            line += _fmt_val(val, col_width)
        lines.append(line)

    return "\n".join(lines)


def export_baseline_agreement_csv(
    agreement: dict[str, dict],
    path: Path,
    metrics: list[str] | None = None,
) -> None:
    """Export expert-expert and crowd-expert agreement as CSV."""
    columns, rows = build_baseline_agreement_rows(agreement, metrics=metrics)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair"] + columns)
        for row in rows:
            writer.writerow([row.get("pair", "")] +
                            [row.get(c, "") for c in columns])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _method_prefix(objective: str) -> str:
    """Extract method prefix from objective label (e.g. 'temperature/rps' → 'temperature')."""
    return objective.split("/")[0] if "/" in objective else objective


# Metrics where higher values indicate better performance.
# All other numeric metrics are assumed lower-is-better.
_HIGHER_IS_BETTER: set[str] = {
    "accuracy", "within_1", "unimodality",
    "top_prob", "within_1_prob",
    "kappa", "spearman_rho", "alpha",
    # prefixed variants used in agreement tables
    "expert_kappa", "expert_spearman_rho", "expert_alpha",
    "crowd_kappa", "crowd_spearman_rho", "crowd_alpha",
}

# Metrics excluded from best-value comparison (parameters, not quality metrics).
_NO_STAR: set[str] = {"tau"}


def _find_best_per_model(
    rows: list[dict],
    metric_cols: list[str],
) -> set[tuple[int, str]]:
    """Return set of (row_index, metric) pairs that are the best value per model."""
    best: set[tuple[int, str]] = set()

    # Group row indices by model
    model_groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        model = row.get("model", "")
        model_groups.setdefault(model, []).append(i)

    for metric in metric_cols:
        if metric in _NO_STAR:
            continue
        higher = metric in _HIGHER_IS_BETTER
        for model, indices in model_groups.items():
            candidates = [
                i for i in indices
                if isinstance(rows[i].get(metric), (int, float))
            ]
            if len(candidates) < 2:
                continue
            vals = [rows[i][metric] for i in candidates]
            if higher:
                best_val = max(vals)
            else:
                best_val = min(vals)
            for i in candidates:
                if rows[i][metric] == best_val:
                    best.add((i, metric))

    return best


def _fmt_val(val, width: int, star: bool = False) -> str:
    if val is None or val == "":
        return "".ljust(width)
    elif isinstance(val, float):
        text = f"{val:.3f}{'*' if star else ''}"
        return text.ljust(width)
    else:
        return str(val).ljust(width)


def _fmt_val_ci(val, ci: tuple[float, float] | None, width: int, star: bool = False) -> str:
    """Format a value with optional inline CI like '0.850 [0.60,0.88]'."""
    if val is None or val == "":
        return "".ljust(width)
    star_str = "*" if star else ""
    if ci is not None:
        text = f"{val:.3f}{star_str} [{ci[0]:.2f},{ci[1]:.2f}]"
    else:
        text = f"{val:.3f}{star_str}"
    return text.ljust(width)


# ---------------------------------------------------------------------------
# LaTeX table exports (booktabs style)
# ---------------------------------------------------------------------------

def _latex_escape(s: str) -> str:
    """Escape special LaTeX characters in a string."""
    for char in ("_", "&", "%", "$", "#", "{", "}"):
        s = s.replace(char, f"\\{char}")
    s = s.replace("^", "\\textasciicircum{}")
    s = s.replace("~", "\\textasciitilde{}")
    return s


def _latex_fmt_val(val, star: bool = False) -> str:
    if val is None or val == "":
        return ""
    if isinstance(val, float):
        return f"{val:.3f}{'*' if star else ''}"
    return str(val)


def _latex_fmt_val_ci(val, ci: tuple | None, star: bool = False) -> str:
    if val is None or val == "":
        return ""
    star_str = "*" if star else ""
    if ci is not None and len(ci) == 2 and ci[0] is not None:
        return f"{val:.3f}{star_str} [{ci[0]:.2f},{ci[1]:.2f}]"
    return f"{val:.3f}{star_str}"


def export_performance_latex(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    path: Path,
    metric_names: list[str] | None = None,
) -> None:
    """Export performance table as LaTeX tabular with booktabs."""
    columns, rows = build_performance_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return

    display_cols = [c for c in columns if not c.endswith(("_ci_lower", "_ci_upper"))]
    best_set = _find_best_per_model(rows, display_cols)

    col_spec = "ll" + "r" * len(display_cols)
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Model & Objective & " + " & ".join(_latex_escape(c) for c in display_cols) + " \\\\",
        "\\midrule",
    ]

    prev_model = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        if prev_model is not None and model != prev_model:
            lines.append("\\midrule")
        model_cell = _latex_escape(model) if model != prev_model else ""
        cells = [model_cell, _latex_escape(row["objective"])]
        for c in display_cols:
            val = row.get(c)
            ci = row.get(f"{c}_ci")
            star = (row_idx, c) in best_set
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                cells.append(_latex_fmt_val_ci(val, ci, star=star))
            else:
                cells.append(_latex_fmt_val(val, star=star))
        lines.append(" & ".join(cells) + " \\\\")
        prev_model = model

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export_baseline_agreement_latex(
    agreement: dict[str, dict],
    path: Path,
    metrics: list[str] | None = None,
) -> None:
    """Export baseline agreement table as LaTeX tabular with booktabs."""
    columns, rows = build_baseline_agreement_rows(agreement, metrics=metrics)
    if not rows:
        return

    filtered = _filter_agr_metrics(metrics)
    agr_groups = [(disp, val) for disp, val in filtered if val in columns]

    col_spec = "l" + "r" * len(agr_groups)
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Pair & " + " & ".join(_latex_escape(disp) for disp, _ in agr_groups) + " \\\\",
        "\\midrule",
    ]

    for row in rows:
        cells = [_latex_escape(row["pair"])]
        for _, val_key in agr_groups:
            val = row.get(val_key)
            cells.append(_latex_fmt_val(val))
        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export_confidence_latex(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    path: Path,
    metric_names: list[str] | None = None,
) -> None:
    """Export confidence metrics table as LaTeX tabular with booktabs."""
    columns, rows = build_confidence_rows(model_metrics, metric_names=metric_names)
    if not rows:
        return

    best_set = _find_best_per_model(rows, columns)

    col_spec = "ll" + "r" * len(columns)
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Model & Objective & " + " & ".join(_latex_escape(c) for c in columns) + " \\\\",
        "\\midrule",
    ]

    prev_model = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        if prev_model is not None and model != prev_model:
            lines.append("\\midrule")
        model_cell = _latex_escape(model) if model != prev_model else ""
        cells = [model_cell, _latex_escape(row["objective"])]
        for c in columns:
            star = (row_idx, c) in best_set
            cells.append(_latex_fmt_val(row.get(c), star=star))
        lines.append(" & ".join(cells) + " \\\\")
        prev_model = model

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def export_model_agreement_latex(
    model_metrics: dict[str, dict[str, dict[str, float]]],
    agreement: dict[str, dict],
    path: Path,
    metrics: list[str] | None = None,
) -> None:
    """Export per-model agreement table as LaTeX tabular with booktabs."""
    columns, rows = build_model_agreement_rows(model_metrics, agreement, metrics=metrics)
    if not rows:
        return

    filtered = _filter_agr_metrics(metrics)
    col_set = set(columns)
    agr_groups: list[tuple[str, str]] = []
    for prefix, _ in _AGR_MODEL_PAIRS:
        for disp, val in _prefixed_agr_columns(prefix, filtered):
            if val in col_set:
                agr_groups.append((disp, val))

    agr_val_keys = [val_key for _, val_key in agr_groups]
    best_set = _find_best_per_model(rows, agr_val_keys)

    col_spec = "ll" + "r" * len(agr_groups)
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Model & Objective & " + " & ".join(_latex_escape(disp) for disp, _ in agr_groups) + " \\\\",
        "\\midrule",
    ]

    prev_model = None
    for row_idx, row in enumerate(rows):
        model = row["model"]
        if prev_model is not None and model != prev_model:
            lines.append("\\midrule")
        model_cell = _latex_escape(model) if model != prev_model else ""
        cells = [model_cell, _latex_escape(row["objective"])]
        for _, val_key in agr_groups:
            val = row.get(val_key)
            star = (row_idx, val_key) in best_set
            cells.append(_latex_fmt_val(val, star=star))
        lines.append(" & ".join(cells) + " \\\\")
        prev_model = model

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Other exports
# ---------------------------------------------------------------------------

def export_predictions_jsonl(predictions: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")


def save_calibration_artifact(
    path: Path,
    tau: float | None,
    objective: str,
    baseline_loss: float | None,
    loss_curve: list[tuple[float, float]] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "tau": tau,
        "objective": objective,
        "baseline_tau1_loss": baseline_loss,
        "val_loss_curve": [{"tau": t, "loss": l} for t, l in (loss_curve or [])],
    }
    path.write_text(json.dumps(artifact, indent=2))


def save_config_snapshot(config: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
