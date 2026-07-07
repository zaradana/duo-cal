# src/cli/main.py
"""CLI entry point for ordinal emotion evaluation framework."""
from __future__ import annotations

import argparse
import sys

from src.cli.run import cmd_run
from src.cli.evaluate import cmd_evaluate
from src.cli.figure import cmd_figure
from src.cli.data import cmd_reference, cmd_ingest, cmd_publish
from src.cli.reporting import cmd_report, cmd_export, cmd_config_schema
from src.cli.compare import cmd_compare
from src.cli.topics import cmd_topic_extract
from src.cli.emotion_correlation import cmd_emotion_correlation, GROUPS
from src.cli.screen import cmd_screen
from src.cli.sampling_robustness import cmd_sampling_robustness
from src.cli.compare_methods import cmd_compare_methods
from src.cli.val_test_gap import cmd_val_test_gap
from src.cli.sensitivity import cmd_sensitivity, T_VALUES, LAMBDA_VALUES, SIGMA_VALUES
from src.cli.bootstrap_ci import cmd_bootstrap_ci
from src.cli.per_model_improvement import cmd_per_model_improvement
from src.cli.annotator_spread import cmd_annotator_spread


def main():
    parser = argparse.ArgumentParser(description="Ordinal Emotion Evaluation Framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run
    run_parser = subparsers.add_parser("run", help="Run inference + evaluation pipeline")
    run_parser.add_argument("--config", required=True, help="Experiment config YAML")
    run_parser.add_argument("--dataset", required=True, help="Dataset name, group name (e.g. 'emotions'), or 'all'")
    run_parser.add_argument("--model", help="Single model name to run")
    run_parser.add_argument("--run-id", help="Custom run ID")

    # evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate from cached results")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--dataset", required=True)
    eval_parser.add_argument("--model", help="Single model name to evaluate")
    eval_parser.add_argument("--run-id", help="Custom run ID")

    # report
    report_parser = subparsers.add_parser("report", help="Print summary from run output")
    report_parser.add_argument("--run-dir", required=True)

    # export
    export_parser = subparsers.add_parser("export", help="Export publication tables")
    export_parser.add_argument("--run-dir", required=True)
    export_parser.add_argument("--format", default="csv", choices=["csv", "json", "latex"])

    # figure
    fig_parser = subparsers.add_parser("figure", help="Generate publication figures")
    fig_parser.add_argument("--run-dir", required=True, nargs="+", help="Path(s) to completed run(s)")
    fig_parser.add_argument("--output-dir", help="Where to save figures (default: <run-dir>/figures/)")
    fig_parser.add_argument(
        "--figure", default="all",
        choices=["all", "dataset_stats", "topic_distribution", "leaderboard", "reliability", "agreement", "crowd_agreement", "trajectory", "sharpness", "calibration_confidence", "score_distribution", "distribution_shift", "length_mae", "length_agreement", "length_confidence", "length_heatmap"],
    )
    fig_parser.add_argument("--data-dir", help="Root data directory for dataset_stats (default: data/)")
    fig_parser.add_argument("--conversation", help="Path to conversation CSV (for trajectory)")
    fig_parser.add_argument("--no-title", action="store_true", help="Suppress figure titles (for paper)")

    # config-schema
    subparsers.add_parser("config-schema", help="Show all config fields, valid options, and defaults")

    # reference
    ref_parser = subparsers.add_parser("reference", help="Create or apply reference.csv for stable item IDs")
    ref_parser.add_argument("--csv", required=True, help="Path to source CSV (sentences,score)")
    ref_parser.add_argument("--create", action="store_true", help="Force create reference.csv from this CSV")
    ref_parser.add_argument("--apply-all", action="store_true", help="Apply item IDs to all CSVs in the directory")

    # ingest
    ingest_parser = subparsers.add_parser("ingest", help="Download and convert external dataset")
    ingest_parser.add_argument("--dataset", required=True, help="Dataset name from datasets.yaml")
    ingest_parser.add_argument("--datasets-config", default="config/datasets.yaml", help="Path to datasets.yaml")
    ingest_parser.add_argument("--data-dir", default="data", help="Root data directory")
    ingest_parser.add_argument("--seed", type=int, default=42, help="RNG seed for sampling")
    ingest_parser.add_argument("--force", action="store_true", help="Overwrite existing CSVs")

    # publish
    pub_parser = subparsers.add_parser("publish", help="Publish emotions dataset to HuggingFace")
    pub_parser.add_argument("--config", default="config/submission.yaml", help="Path to submission.yaml")
    pub_parser.add_argument("--make-public", action="store_true", help="Make repo public after push (use on submission day)")

    # compare
    cmp_parser = subparsers.add_parser("compare", help="Statistical comparison of evaluation conditions")
    cmp_parser.add_argument("--run-dir", required=True, nargs="+", help="Path(s) to completed run directory(ies)")
    cmp_parser.add_argument("--comparison", default="all", choices=["zero-few", "soft-hard", "calibrated", "small-large", "ablation", "all"])
    cmp_parser.add_argument("--metric", default="all", choices=["mae", "rmse", "accuracy", "within_1", "rps", "wasserstein_1", "top_prob", "within_1_prob", "ordinal_variance", "interval_width_80", "kappa", "spearman", "alpha", "ece", "sce", "ace", "unimodality", "all"])
    cmp_parser.add_argument("--calibration", help="Filter: calibration method (e.g. temperature, vector_scaling)")
    cmp_parser.add_argument("--objective", help="Filter: loss objective (e.g. rps, soft_nll, wasserstein_1)")
    cmp_parser.add_argument("--target-type", help="Filter: target type (soft or hard)")
    cmp_parser.add_argument("--learning-mode", help="Filter: learning mode (zero or few)")
    cmp_parser.add_argument("--alpha", type=float, default=0.05, help="Holm-Bonferroni FWER")
    cmp_parser.add_argument("--baseline", help="Baseline calibration_objective to compare against (default: uncalibrated). E.g. dirichlet/ce/hard")
    cmp_parser.add_argument("--ablation-dimension", default="all", choices=["ce_vs_rps", "add_l2", "soft_vs_hard", "ce_vs_rps_ce", "all"],
                            help="Ablation dimension to test (default: all three)")
    cmp_parser.add_argument("--ablation-method-a", help="Custom DiCE-side calibration_objective for ablation")
    cmp_parser.add_argument("--ablation-method-b", help="Custom variant-side calibration_objective for ablation")

    # compare-methods (cross-dataset)
    cm_parser = subparsers.add_parser("compare-methods", help="Compare two calibration methods across datasets")
    cm_parser.add_argument("--method-a", required=True, help="First method key (e.g. dirichlet/ce/hard)")
    cm_parser.add_argument("--method-b", required=True, help="Second method key (e.g. dirichlet/rps_ce/hard)")
    cm_parser.add_argument("--run-dirs", required=True, nargs="+", help="Run directories to compare across")
    cm_parser.add_argument("--metric", default="all", help="Metric to compare (e.g. rps, kappa, mae, or 'all')")

    # val-test-gap
    vtg_parser = subparsers.add_parser("val-test-gap", help="Compute val vs test RPS gap for overfitting analysis")
    vtg_parser.add_argument("--config", required=True, help="Experiment config YAML")
    vtg_parser.add_argument("--dataset", required=True, help="Dataset name")
    vtg_parser.add_argument("--model", help="Single model name")
    vtg_parser.add_argument("--objective", default="ce", help="Calibration objective (default: ce)")
    vtg_parser.add_argument("--target-type", default="hard", choices=["soft", "hard"], help="Target type")

    # bootstrap-ci
    bci_parser = subparsers.add_parser("bootstrap-ci", help="Bootstrap 95%% CIs for metrics on one run directory")
    bci_parser.add_argument("--run-dir", required=True, help="Run directory containing predictions.jsonl")
    bci_parser.add_argument(
        "--objectives", nargs="+",
        default=["dirichlet/sce_orcu/hard/zero", "dirichlet/ce_odir/hard/zero"],
        help="Calibration objectives to bootstrap (in the form <obj>/<mode>, e.g. dirichlet/sce_orcu/hard/zero)",
    )
    bci_parser.add_argument(
        "--metrics", nargs="+",
        default=["rps", "mae", "within_1", "accuracy", "ece", "kappa", "unimodality"],
        help="Metrics to bootstrap",
    )
    bci_parser.add_argument("--n-bootstrap", type=int, default=1000, help="Number of bootstrap resamples")
    bci_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    bci_parser.add_argument("--output", help="Output CSV path (default: <run-dir>/bootstrap_ci.csv)")

    # per-model-improvement
    pmi_parser = subparsers.add_parser("per-model-improvement", help="Per-model calibration improvement analysis")
    pmi_parser.add_argument("--run-dirs", nargs="+", required=True, help="Run directories (one per dataset)")
    pmi_parser.add_argument(
        "--methods", nargs="+",
        default=["uncalibrated/zero", "dirichlet/ce_odir/hard/zero", "dirichlet/sce_orcu/hard/zero"],
        help="Methods to compare (first is baseline)",
    )
    pmi_parser.add_argument(
        "--labels", nargs="+",
        default=["Uncalibrated", "Kull (CE+ODIR)", "DUO-Cal"],
        help="Human-readable labels for each method",
    )
    pmi_parser.add_argument("--output", help="Output CSV path")

    # topic-extract
    topic_parser = subparsers.add_parser("topic-extract", help="Extract topics from dataset sentences")
    topic_parser.add_argument("--data-dir", default="data", help="Data directory (discovers emotions by reference.csv)")

    # emotion-correlation
    corr_parser = subparsers.add_parser("emotion-correlation", help="Inter-emotion correlation analysis per group")
    corr_parser.add_argument("--data-dir", default="data", help="Root data directory")
    corr_parser.add_argument("--group", default="all", choices=["all"] + list(GROUPS.keys()))

    # screen (inclusion screening)
    screen_parser = subparsers.add_parser(
        "screen",
        help="Screen BigQuery texts against inclusion criteria",
        epilog="Requires GCP auth: run 'gcloud auth application-default login' before first use.",
    )
    screen_parser.add_argument(
        "--construct", default="all",
        choices=["all", "universal", "depression", "helplessness", "anxiety", "hopelessness", "rumination", "self_worth", "social_withdrawal"],
        help="Construct to screen for (default: all)",
    )
    screen_parser.add_argument("--output-dir", default="data/screening", help="Output directory for CSVs")
    screen_parser.add_argument("--criteria-dir", default="prompts/inclusion", help="Path to inclusion criteria markdown files")
    screen_parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model ID")
    screen_parser.add_argument("--target", type=int, default=300, help="Number of qualifying rows to collect per construct")
    screen_parser.add_argument("--offset", type=int, default=0, help="BigQuery row offset (for resuming)")
    screen_parser.add_argument("--batch-size", type=int, default=2000, help="Rows per BigQuery fetch (auto-paginates)")
    screen_parser.add_argument("--concurrency", type=int, default=10, help="Total concurrent Gemini API calls (split across constructs)")
    screen_parser.add_argument("--include-universal", action="store_true", help="Also run universal screening after individual constructs (reuses cache)")
    screen_parser.add_argument("--min-construct-pct", type=float, default=0.5, help="Minimum fraction of constructs a text must qualify for in universal mode (default: 0.5 = 50%%)")

    # sampling-robustness
    sr_parser = subparsers.add_parser("sampling-robustness", help="Sampling robustness experiments")
    sr_sub = sr_parser.add_subparsers(dest="sr_command", required=True)

    sr_sim = sr_sub.add_parser("simulate", help="Experiment A: simulated convergence")
    sr_sim.add_argument("--config", required=True, help="Experiment config YAML")
    sr_sim.add_argument("--dataset", required=True, help="Dataset name")
    sr_sim.add_argument("--run-dir", required=True, help="Run directory with cached results")
    sr_sim.add_argument("--model", help="Single model name")

    sr_analyze = sr_sub.add_parser("analyze", help="Experiment D: minimum viable N analysis")
    sr_analyze.add_argument("--config", required=True, help="Experiment config YAML")
    sr_analyze.add_argument("--run-dir", required=True, help="Run directory with results")

    sr_figure = sr_sub.add_parser("figure", help="Render figures")
    sr_figure.add_argument("--config", required=True, help="Experiment config YAML")
    sr_figure.add_argument("--run-dir", required=True, help="Run directory with results")

    sr_alpha = sr_sub.add_parser("alpha-sweep", help="Sweep rps_ce alpha parameter")
    sr_alpha.add_argument("--config", required=True, help="Experiment config YAML")
    sr_alpha.add_argument("--dataset", required=True, help="Dataset name")
    sr_alpha.add_argument("--run-dir", required=True, help="Run directory with cached results")
    sr_alpha.add_argument("--model", help="Single model name")
    sr_alpha.add_argument("--output-dir", help="Output directory for results and figures")

    # sensitivity
    sens_parser = subparsers.add_parser("sensitivity", help="DUO-Cal (t, λ) sensitivity analysis")
    sens_parser.add_argument("--config", required=True, help="Experiment config YAML")
    sens_parser.add_argument("--datasets", nargs="+", required=True,
                             help="Dataset names (reads from cache; splits from config seed/ratio)")
    sens_parser.add_argument("--output", default="results/sensitivity.csv")
    sens_parser.add_argument("--t-values", nargs="+", type=float, default=T_VALUES)
    sens_parser.add_argument("--lambda-values", nargs="+", type=float, default=LAMBDA_VALUES)
    sens_parser.add_argument("--sigma-values", nargs="+", type=float, default=SIGMA_VALUES)

    # annotator-spread
    as_parser = subparsers.add_parser("annotator-spread", help="Annotator rating spread analysis for multi-rater datasets")
    as_parser.add_argument("--datasets-config", default="config/datasets.yaml", help="Path to datasets.yaml")
    as_parser.add_argument("--datasets", nargs="*", help="Dataset names (default: all multi-rater)")

    args = parser.parse_args()

    commands = {
        "run": cmd_run,
        "evaluate": cmd_evaluate,
        "report": cmd_report,
        "export": cmd_export,
        "figure": cmd_figure,
        "reference": cmd_reference,
        "config-schema": cmd_config_schema,
        "ingest": cmd_ingest,
        "publish": cmd_publish,
        "compare": cmd_compare,
        "compare-methods": cmd_compare_methods,
        "val-test-gap": cmd_val_test_gap,
        "topic-extract": cmd_topic_extract,
        "emotion-correlation": cmd_emotion_correlation,
        "screen": cmd_screen,
        "sampling-robustness": cmd_sampling_robustness,
        "sensitivity": cmd_sensitivity,
        "bootstrap-ci": cmd_bootstrap_ci,
        "per-model-improvement": cmd_per_model_improvement,
        "annotator-spread": cmd_annotator_spread,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
