"""Cross-emotion metric and agreement combination."""
from __future__ import annotations


def combine_metrics(
    all_emotion_metrics: dict[str, dict[str, dict[str, dict[str, float]]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Average metrics across emotions per model and row_label.

    tau is excluded from averaging (it's per-emotion only).
    _ci suffix keys are skipped.
    """
    combined: dict[str, dict[str, dict[str, list[float]]]] = {}

    for _emotion, model_metrics in all_emotion_metrics.items():
        for model, rows in model_metrics.items():
            for row_label, metrics in rows.items():
                acc = combined.setdefault(model, {}).setdefault(row_label, {})
                for k, v in metrics.items():
                    if k == "tau" or k.endswith("_ci"):
                        continue
                    if isinstance(v, (int, float)):
                        acc.setdefault(k, []).append(v)

    result: dict[str, dict[str, dict[str, float]]] = {}
    for model, rows in combined.items():
        result[model] = {}
        for row_label, metric_acc in rows.items():
            row_out: dict[str, float] = {}
            for metric, vals in metric_acc.items():
                if not vals:
                    continue
                row_out[metric] = sum(vals) / len(vals)
            result[model][row_label] = row_out
    return result


def combine_agreement(
    all_emotion_agreements: dict[str, dict[str, dict]],
) -> dict[str, dict]:
    """Average agreement metrics across emotions per row_label.

    Scalar metrics are averaged. p-values are dropped. _ci suffix keys are skipped.
    Sections absent for an emotion are excluded from that emotion's contribution.
    """
    _SKIP_KEYS = {"spearman_p_value"}

    def _new_acc() -> dict:
        return {}

    def _acc_metrics(acc: dict, metrics: dict) -> None:
        """Accumulate scalar values from a metrics dict into acc."""
        for k, v in metrics.items():
            if k in _SKIP_KEYS or k.endswith("_ci"):
                continue
            if isinstance(v, (int, float)):
                acc.setdefault(k, []).append(v)

    def _resolve(acc: dict) -> dict:
        """Convert accumulator to output dict with averaged scalars."""
        out: dict = {}
        for k, vals in acc.items():
            if not vals:
                continue
            out[k] = sum(vals) / len(vals)
        return out

    baseline_acc: dict[str, dict] = {}
    label_acc: dict[str, dict] = {}

    for _emotion, agreement in all_emotion_agreements.items():
        baseline = agreement.get("baseline", {})
        for section in ("expert_expert", "crowd_expert"):
            if section in baseline:
                _acc_metrics(baseline_acc.setdefault(section, _new_acc()), baseline[section])

        for row_label, agr in agreement.items():
            if row_label == "baseline":
                continue
            acc_row = label_acc.setdefault(row_label, {})
            if "expert_model" in agr:
                acc_em = acc_row.setdefault("expert_model", {})
                for model_name, metrics in agr["expert_model"].items():
                    _acc_metrics(acc_em.setdefault(model_name, _new_acc()), metrics)
            if "crowd_model" in agr:
                acc_cm = acc_row.setdefault("crowd_model", {})
                for model_name, metrics in agr["crowd_model"].items():
                    _acc_metrics(acc_cm.setdefault(model_name, _new_acc()), metrics)

    result: dict[str, dict] = {}

    result_baseline: dict = {}
    for section, acc_s in baseline_acc.items():
        result_baseline[section] = _resolve(acc_s)
    if result_baseline:
        result["baseline"] = result_baseline

    for row_label, acc_row in label_acc.items():
        result_row: dict = {}
        if "expert_model" in acc_row:
            result_row["expert_model"] = {
                model_name: _resolve(model_acc)
                for model_name, model_acc in acc_row["expert_model"].items()
            }
        if "crowd_model" in acc_row:
            result_row["crowd_model"] = {
                model_name: _resolve(model_acc)
                for model_name, model_acc in acc_row["crowd_model"].items()
            }
        result[row_label] = result_row

    return result
