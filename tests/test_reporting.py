# tests/test_reporting.py
import json
import tempfile
from pathlib import Path


def test_format_performance_table():
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "rps": {"mae": 1.23, "accuracy": 0.34, "within_1": 0.71},
            "uncalibrated": {"mae": 1.45, "accuracy": 0.28, "within_1": 0.65},
        },
    }
    table = format_performance_table(model_metrics)
    assert "gpt_4o" in table
    assert "rps" in table
    assert "uncalibrated" in table
    assert "1.230" in table


def test_format_performance_table_per_objective_rows():
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.23, "accuracy": 0.34},
            "rps": {"mae": 1.30, "accuracy": 0.30},
            "uncalibrated": {"mae": 1.50, "accuracy": 0.28},
        },
    }
    table = format_performance_table(model_metrics)
    non_blank = [l for l in table.strip().split("\n") if l.strip()]
    assert len(non_blank) == 5  # header + sep + 3 rows
    assert "soft_nll" in non_blank[2]
    assert "rps" in non_blank[3]
    assert "uncalibrated" in non_blank[4]
    assert "1.230" in non_blank[2]
    assert "1.500" in non_blank[4]
    assert "gpt_4o" in non_blank[2]
    assert "gpt_4o" not in non_blank[3]


def test_format_performance_table_no_agreement_columns():
    """Performance table should NOT contain agreement columns."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {"rps": {"mae": 1.0, "accuracy": 0.5}},
    }
    table = format_performance_table(model_metrics)
    assert "kappa" not in table
    assert "spearman" not in table
    assert "alpha" not in table



def test_export_performance_csv(tmp_path):
    from src.reporting.reporting import export_performance_csv
    model_metrics = {
        "gpt_4o": {
            "rps": {"mae": 1.23, "accuracy": 0.34},
            "uncalibrated": {"mae": 1.50, "accuracy": 0.28},
        },
    }
    path = tmp_path / "performance.csv"
    export_performance_csv(model_metrics, path)
    import csv as csv_mod
    with open(path) as f:
        rows = list(csv_mod.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["objective"] == "rps"
    assert float(rows[0]["mae"]) == 1.23
    assert "kappa" not in rows[0]



def test_format_model_agreement_table():
    from src.reporting.reporting import format_model_agreement_table
    model_metrics = {
        "gpt_4o": {
            "rps": {"mae": 1.0},
            "uncalibrated": {"mae": 1.2},
        },
    }
    agreement = {
        "rps": {
            "expert_model": {
                "gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}
            },
            "crowd_model": {
                "gpt_4o": {"kappa": 0.65, "spearman_rho": 0.70, "alpha": 0.50}
            },
        },
        "uncalibrated": {
            "expert_model": {
                "gpt_4o": {"kappa": 0.70, "spearman_rho": 0.80, "alpha": 0.55}
            },
        },
    }
    table = format_model_agreement_table(model_metrics, agreement)
    assert "expert_kappa" in table
    assert "crowd_kappa" in table
    assert "0.750" in table
    assert "0.650" in table
    # No performance metrics in this table
    assert "mae" not in table


def test_format_model_agreement_table_with_values():
    from src.reporting.reporting import format_model_agreement_table
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {
                "gpt_4o": {
                    "kappa": 0.75,
                    "spearman_rho": 0.85,
                    "alpha": 0.60,
                }
            }
        },
    }
    table = format_model_agreement_table(model_metrics, agreement)
    assert "0.750" in table
    assert "0.850" in table
    assert "0.600" in table


def test_build_model_agreement_rows():
    from src.reporting.reporting import build_model_agreement_rows
    model_metrics = {
        "gpt_4o": {"rps": {"mae": 1.0}, "uncalibrated": {"mae": 1.5}},
    }
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
        },
    }
    columns, rows = build_model_agreement_rows(model_metrics, agreement)
    assert "expert_kappa" in columns
    assert len(rows) == 2
    assert rows[0]["expert_kappa"] == 0.75
    # uncalibrated row has no agreement data
    assert rows[1]["expert_kappa"] == ""


def test_build_model_agreement_rows_with_crowd():
    from src.reporting.reporting import build_model_agreement_rows
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
            "crowd_model": {"gpt_4o": {"kappa": 0.65, "spearman_rho": 0.70, "alpha": 0.50}},
        },
    }
    columns, rows = build_model_agreement_rows(model_metrics, agreement)
    assert "expert_kappa" in columns
    assert "crowd_kappa" in columns
    assert rows[0]["expert_kappa"] == 0.75
    assert rows[0]["crowd_kappa"] == 0.65


def test_export_model_agreement_csv(tmp_path):
    from src.reporting.reporting import export_model_agreement_csv
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {
                "gpt_4o": {
                    "kappa": 0.75,
                    "spearman_rho": 0.85,
                    "alpha": 0.60,
                }
            }
        },
    }
    path = tmp_path / "model_agreement.csv"
    export_model_agreement_csv(model_metrics, agreement, path)
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["expert_kappa"]) == 0.75
    assert "expert_kappa_ci_lower" not in rows[0]


def test_format_model_agreement_table_empty_without_agreement():
    from src.reporting.reporting import format_model_agreement_table
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    assert format_model_agreement_table(model_metrics) == ""
    assert format_model_agreement_table(model_metrics, agreement={}) == ""


def test_baseline_agreement_table():
    """Baseline agreement: one row per pair, not per objective."""
    from src.reporting.reporting import format_baseline_agreement_table, build_baseline_agreement_rows
    agreement = {
        "baseline": {
            "expert_expert": {"kappa": 0.80, "spearman_rho": 0.90, "alpha": 0.70},
            "crowd_expert": {"kappa": 0.60, "spearman_rho": 0.75, "alpha": 0.55},
        },
        "rps": {"expert_model": {"m": {"kappa": 0.5}}},
    }
    columns, rows = build_baseline_agreement_rows(agreement)
    assert len(rows) == 2
    assert rows[0]["pair"] == "expert_expert"
    assert rows[1]["pair"] == "crowd_expert"
    assert rows[0]["kappa"] == 0.80
    assert "objective" not in rows[0]

    table = format_baseline_agreement_table(agreement)
    assert "expert_expert" in table
    assert "crowd_expert" in table
    assert "0.800" in table
    assert "rps" not in table
    assert "wasserstein" not in table


def test_export_baseline_agreement_csv(tmp_path):
    from src.reporting.reporting import export_baseline_agreement_csv
    agreement = {
        "baseline": {
            "expert_expert": {"kappa": 0.80, "spearman_rho": 0.90, "alpha": 0.70},
            "crowd_expert": {"kappa": 0.60, "spearman_rho": 0.75, "alpha": 0.55},
        },
    }
    path = tmp_path / "baseline_agreement.csv"
    export_baseline_agreement_csv(agreement, path)
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["pair"] == "expert_expert"
    assert float(rows[0]["kappa"]) == 0.80
    assert "alpha_ci_lower" not in rows[0]
    assert rows[1]["pair"] == "crowd_expert"
    assert "objective" not in rows[0]


def test_export_predictions_jsonl():
    from src.reporting.reporting import export_predictions_jsonl
    predictions = [
        {"item_id": "abc", "model": "gpt_4o", "pred_median": 5},
        {"item_id": "def", "model": "gpt_4o", "pred_median": 7},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "predictions.jsonl"
        export_predictions_jsonl(predictions, path)
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["item_id"] == "abc"


def test_save_calibration_artifact(tmp_path):
    from src.reporting.reporting import save_calibration_artifact
    save_calibration_artifact(
        path=tmp_path / "calibration" / "gpt_4o_sadness_rps.json",
        tau=0.87, objective="rps", baseline_loss=1.23,
        loss_curve=[(0.5, 1.5), (1.0, 1.23), (2.0, 1.4)],
    )
    data = json.loads((tmp_path / "calibration" / "gpt_4o_sadness_rps.json").read_text())
    assert data["tau"] == 0.87
    assert data["objective"] == "rps"
    assert len(data["val_loss_curve"]) == 3


def test_save_config_snapshot():
    from src.reporting.reporting import save_config_snapshot
    config = {"experiment_name": "test", "models": []}
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "config_snapshot.yaml"
        save_config_snapshot(config, path)
        assert path.exists()


def test_model_agreement_table_metrics_filter():
    """Only requested agreement metrics appear in the table."""
    from src.reporting.reporting import format_model_agreement_table, build_model_agreement_rows
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
        },
    }
    # Only kappa
    columns, rows = build_model_agreement_rows(model_metrics, agreement, metrics=["kappa"])
    assert "expert_kappa" in columns
    assert "expert_spearman_rho" not in columns
    assert "expert_alpha" not in columns

    table = format_model_agreement_table(model_metrics, agreement, metrics=["kappa"])
    assert "expert_kappa" in table
    assert "spearman" not in table
    assert "alpha" not in table


def test_model_agreement_table_metrics_filter_spearman_alpha():
    from src.reporting.reporting import build_model_agreement_rows
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
        },
    }
    columns, rows = build_model_agreement_rows(model_metrics, agreement, metrics=["spearman", "alpha"])
    assert "expert_spearman_rho" in columns
    assert "expert_alpha" in columns
    assert "expert_kappa" not in columns


def test_baseline_agreement_metrics_filter():
    from src.reporting.reporting import build_baseline_agreement_rows, format_baseline_agreement_table
    agreement = {
        "baseline": {
            "expert_expert": {"kappa": 0.80, "spearman_rho": 0.90, "alpha": 0.70},
        },
    }
    columns, rows = build_baseline_agreement_rows(agreement, metrics=["kappa"])
    assert "kappa" in columns
    assert "spearman_rho" not in columns
    assert "alpha" not in columns
    assert rows[0]["kappa"] == 0.80

    table = format_baseline_agreement_table(agreement, metrics=["kappa"])
    assert "0.800" in table
    assert "spearman" not in table
    assert "alpha" not in table


def test_export_model_agreement_csv_metrics_filter(tmp_path):
    from src.reporting.reporting import export_model_agreement_csv
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
        },
    }
    path = tmp_path / "model_agreement.csv"
    export_model_agreement_csv(model_metrics, agreement, path, metrics=["kappa"])
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert "expert_kappa" in rows[0]
    assert "expert_spearman_rho" not in rows[0]
    assert "expert_alpha" not in rows[0]


def test_export_baseline_agreement_csv_metrics_filter(tmp_path):
    from src.reporting.reporting import export_baseline_agreement_csv
    agreement = {
        "baseline": {
            "expert_expert": {"kappa": 0.80, "spearman_rho": 0.90, "alpha": 0.70},
        },
    }
    path = tmp_path / "baseline.csv"
    export_baseline_agreement_csv(agreement, path, metrics=["spearman"])
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert "spearman_rho" in rows[0]
    assert "kappa" not in rows[0]
    assert "alpha" not in rows[0]


def test_performance_table_filters_to_requested_metrics():
    from src.reporting.reporting import build_performance_rows
    model_metrics = {
        "m": {"rps": {"mae": 1.0, "accuracy": 0.8, "top_prob": 0.7, "tau": 1.5}}
    }
    columns, rows = build_performance_rows(model_metrics, metric_names=["mae", "accuracy"])
    assert "mae" in columns
    assert "accuracy" in columns
    assert "top_prob" not in columns
    assert "tau" in columns


def test_performance_table_ci_columns_in_csv():
    import csv as csv_mod
    import tempfile
    from src.reporting.reporting import export_performance_csv
    model_metrics = {
        "m": {"rps": {"mae": 1.5, "mae_ci": (1.2, 1.8), "tau": 1.0}}
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "perf.csv"
        export_performance_csv(model_metrics, path)
        with open(path) as f:
            rows = list(csv_mod.DictReader(f))
    import pytest
    assert float(rows[0]["mae"]) == pytest.approx(1.5)
    assert float(rows[0]["mae_ci_lower"]) == pytest.approx(1.2)
    assert float(rows[0]["mae_ci_upper"]) == pytest.approx(1.8)


def test_performance_table_inline_ci_in_console():
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "m": {"rps": {"mae": 1.5, "mae_ci": (1.2, 1.8)}}
    }
    table = format_performance_table(model_metrics)
    assert "[1.20,1.80]" in table


def test_confidence_table_basic():
    from src.reporting.reporting import build_confidence_rows
    model_metrics = {
        "m": {"rps": {"top_prob": 0.7, "within_1_prob": 0.9, "mae": 1.0, "tau": 1.5}}
    }
    columns, rows = build_confidence_rows(
        model_metrics, metric_names=["top_prob", "within_1_prob"]
    )
    assert "top_prob" in columns
    assert "within_1_prob" in columns
    assert "mae" not in columns
    assert "tau" in columns
    assert rows[0]["top_prob"] == 0.7


def test_metrics_filter_none_means_all():
    """metrics=None should return all three metrics."""
    from src.reporting.reporting import build_model_agreement_rows
    model_metrics = {"gpt_4o": {"rps": {"mae": 1.0}}}
    agreement = {
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.75, "spearman_rho": 0.85, "alpha": 0.60}},
        },
    }
    columns, _ = build_model_agreement_rows(model_metrics, agreement, metrics=None)
    assert "expert_kappa" in columns
    assert "expert_spearman_rho" in columns
    assert "expert_alpha" in columns


# ---------------------------------------------------------------------------
# Best-value star marking
# ---------------------------------------------------------------------------

def test_performance_table_star_on_best_mae():
    """Only the exact best (lowest) mae gets a star."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.50},
            "rps": {"mae": 1.20},
            "uncalibrated": {"mae": 3.00},
        },
    }
    table = format_performance_table(model_metrics)
    lines = table.strip().split("\n")
    rps_line = [l for l in lines if "rps" in l][0]
    assert "1.200*" in rps_line
    soft_nll_line = [l for l in lines if "soft_nll" in l][0]
    assert "1.500*" not in soft_nll_line
    uncal_line = [l for l in lines if "uncalibrated" in l][0]
    assert "3.000*" not in uncal_line


def test_performance_table_star_on_best_accuracy():
    """Only the exact best (highest) accuracy gets a star."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"accuracy": 0.10},
            "rps": {"accuracy": 0.50},
            "wass": {"accuracy": 0.45},
        },
    }
    table = format_performance_table(model_metrics)
    lines = table.strip().split("\n")
    rps_line = [l for l in lines if "rps" in l][0]
    assert "0.500*" in rps_line
    wass_line = [l for l in lines if "wass" in l][0]
    assert "0.450*" not in wass_line
    soft_nll_line = [l for l in lines if "soft_nll" in l][0]
    assert "0.100*" not in soft_nll_line


def test_performance_table_star_per_model_independent():
    """Stars are computed per model — two models can have different best objectives."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.20},
            "rps": {"mae": 1.50},
        },
        "claude": {
            "soft_nll": {"mae": 2.00},
            "rps": {"mae": 1.80},
        },
    }
    table = format_performance_table(model_metrics)
    lines = table.strip().split("\n")
    # gpt_4o: soft_nll is best (1.20)
    gpt_soft = [l for l in lines if "soft_nll" in l][0]
    assert "1.200*" in gpt_soft
    # claude: rps is best (1.80)
    claude_rps = [l for l in lines if "rps" in l][1]
    assert "1.800*" in claude_rps


def test_performance_table_star_with_ci():
    """Star appears between value and CI bracket."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.50, "mae_ci": (1.30, 1.70)},
            "rps": {"mae": 1.20, "mae_ci": (1.00, 1.40)},
        },
    }
    table = format_performance_table(model_metrics)
    lines = table.strip().split("\n")
    rps_line = [l for l in lines if "rps" in l][0]
    assert "1.200*" in rps_line
    assert "[1.00,1.40]" in rps_line


def test_performance_table_no_star_on_tau():
    """tau is a parameter, not a quality metric — no star."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.50, "tau": 1.0},
            "rps": {"mae": 1.20, "tau": 2.0},
        },
    }
    table = format_performance_table(model_metrics)
    assert "1.000*" not in table
    assert "2.000*" not in table


def test_confidence_table_star_on_best():
    """Best confidence values get stars (higher is better for top_prob)."""
    from src.reporting.reporting import format_confidence_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"top_prob": 0.70, "ordinal_variance": 2.0, "tau": 1.0},
            "rps": {"top_prob": 0.85, "ordinal_variance": 1.5, "tau": 2.0},
        },
    }
    table = format_confidence_table(model_metrics)
    lines = table.strip().split("\n")
    rps_line = [l for l in lines if "rps" in l][0]
    # Higher top_prob is better → rps wins
    assert "0.850*" in rps_line
    # Lower ordinal_variance is better → rps wins
    assert "1.500*" in rps_line


def test_model_agreement_table_star_on_best():
    """Best agreement values get stars (higher is better for kappa)."""
    from src.reporting.reporting import format_model_agreement_table
    model_metrics = {
        "gpt_4o": {
            "soft_nll": {"mae": 1.0},
            "rps": {"mae": 1.0},
        },
    }
    agreement = {
        "soft_nll": {
            "expert_model": {"gpt_4o": {"kappa": 0.60, "spearman_rho": 0.70, "alpha": 0.50}},
        },
        "rps": {
            "expert_model": {"gpt_4o": {"kappa": 0.80, "spearman_rho": 0.85, "alpha": 0.65}},
        },
    }
    table = format_model_agreement_table(model_metrics, agreement)
    lines = table.strip().split("\n")
    rps_line = [l for l in lines if "rps" in l][0]
    assert "0.800*" in rps_line


def test_performance_table_greedy_competes_for_stars():
    """Greedy row competes for stars like any other method."""
    from src.reporting.reporting import format_performance_table
    model_metrics = {
        "gpt_4o": {
            "greedy": {"mae": 0.50},
            "soft_nll": {"mae": 1.50},
            "rps": {"mae": 1.20},
        },
    }
    table = format_performance_table(model_metrics)
    lines = table.strip().split("\n")
    # greedy has lowest mae — should get a star
    greedy_line = [l for l in lines if "greedy" in l][0]
    assert "0.500*" in greedy_line
