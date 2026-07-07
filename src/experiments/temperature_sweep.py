"""Temperature sweep: Experiments B and E."""
from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from src.adapters.base import ModelAdapter
from src.core.logger import get_logger
from src.data.cache import InferenceCache
from src.data.dataset import EmotionItem
from src.data.schemas import CalibrationConfig, GenerationResult, InferenceConfig
from src.evaluation.agreement import weighted_cohen_kappa
from src.evaluation.decoding import decode_median
from src.evaluation.losses import ranked_probability_score, wasserstein_1
from src.experiments.convergence_runner import ConvergenceResult
from src.inference.inference import InferenceOrchestrator, RateLimiter

logger = get_logger(__name__)


def build_empirical_from_samples(
    samples: list[GenerationResult],
    label_min: int,
    label_max: int,
) -> list[float]:
    """Build empirical distribution from parsed labels.

    Returns list of length K = label_max - label_min + 1.
    """
    K = label_max - label_min + 1
    counts = [0] * K
    total = 0
    for s in samples:
        if s.parse_success and s.parsed_label is not None:
            idx = s.parsed_label - label_min
            if 0 <= idx < K:
                counts[idx] += 1
                total += 1
    if total == 0:
        return [0.0] * K
    return [c / total for c in counts]


def filter_temperatures_for_model(
    temperatures: list[float],
    max_temperature: float | None,
) -> list[float]:
    """Filter temperatures to those within model's max_temperature cap."""
    if max_temperature is None:
        return temperatures
    return [t for t in temperatures if t <= max_temperature]


def _prompt_version_from_path(prompt_template_path: Path) -> str:
    """Derive a short prompt version label from the template filename.

    ``prompts/ordinal_v1.txt`` → ``v1``
    Falls back to the full stem if the naming pattern doesn't match.
    """
    stem = prompt_template_path.stem  # e.g. "ordinal_v1"
    # Take the part after the last underscore: "v1"
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1]:
        return parts[1]
    return stem


async def collect_samples_at_temperature(
    adapter: ModelAdapter,
    items: list[EmotionItem],
    cache: InferenceCache,
    temperature: float,
    n_samples: int,
    config: InferenceConfig,
    prompt_template_path: Path = Path("prompts/ordinal_v1.txt"),
) -> list[list[float]]:
    """Collect n_samples stochastic draws at temperature T for each item.

    Uses temperature-parameterised cache keys. Safe to interrupt and resume.
    Returns list of empirical distributions (one per item).
    """
    orchestrator = InferenceOrchestrator(
        cache=cache,
        prompt_template_path=prompt_template_path,
    )
    # Use a short, human-readable version derived from the filename so that
    # temperature-sweep cache keys are stable and easy to inspect.
    prompt_version = _prompt_version_from_path(prompt_template_path)

    sample_config = config.model_copy(update={"greedy_temperature": temperature})
    rate_limiter = RateLimiter(adapter.rpm) if adapter.rpm else None
    semaphore = asyncio.Semaphore(config.max_concurrency)

    empirical_dists = []
    for item in items:
        # Check how many samples are already cached
        cached_count = cache.count_samples_at_temperature(
            adapter.name, item.emotion, prompt_version, item.item_id, temperature,
        )
        remaining = max(0, n_samples - cached_count)

        if remaining > 0:
            prompt = orchestrator._render_prompt(item)
            label_space = list(range(item.label_min, item.label_max + 1))

            if cached_count > 0:
                logger.info(
                    "Resuming %s/%s at T=%.2f: %d/%d cached",
                    adapter.name, item.item_id, temperature, cached_count, n_samples,
                )

            for _ in range(remaining):
                async with semaphore:
                    if rate_limiter:
                        await rate_limiter.acquire()
                    result = await orchestrator._api_call(adapter, prompt, label_space, sample_config)
                    cache.append_sample_at_temperature(
                        adapter.name, item.emotion, prompt_version,
                        item.item_id, temperature, result,
                    )

        # Build empirical distribution from all cached samples
        all_samples = cache.get_samples_at_temperature(
            adapter.name, item.emotion, prompt_version, item.item_id, temperature,
        )
        if all_samples:
            dist = build_empirical_from_samples(all_samples, item.label_min, item.label_max)
        else:
            dist = [0.0] * item.label_k
        empirical_dists.append(dist)

    return empirical_dists


def evaluate_temperature_sweep(
    items: list[EmotionItem],
    empirical_dists: list[list[float]],
    calibration_config: CalibrationConfig,
    model_name: str,
    emotion: str,
    temperature: float,
    n_samples: int,
) -> list[ConvergenceResult]:
    """Calibrate and evaluate empirical distributions from a temperature sweep.

    Returns ConvergenceResult objects compatible with convergence experiment output.
    """
    from src.pipeline.pipeline import calibrate_distributions

    # Create synthetic GenerationResult objects with label_logprobs from empirical dists
    eps = 1e-10
    synthetic_results = []
    for i, item in enumerate(items):
        dist = np.array(empirical_dists[i])
        label_logprobs = {}
        for k in range(item.label_k):
            if dist[k] > 0:
                label_logprobs[item.label_min + k] = float(np.log(dist[k] + eps))
        synthetic_results.append(GenerationResult(
            model_name=model_name,
            raw_text=str(int(np.argmax(dist)) + item.label_min) if dist.sum() > 0 else "0",
            parsed_label=int(np.argmax(dist)) + item.label_min if dist.sum() > 0 else None,
            parse_success=bool(dist.sum() > 0),
            label_logprobs=label_logprobs if label_logprobs else None,
            latency_ms=0.0,
            token_usage=None,
            raw_response=None,
        ))

    # Calibrate on val split, evaluate on test split
    per_objective, uncalibrated_dists = calibrate_distributions(
        items, synthetic_results, empirical_dists, calibration_config,
    )

    test_indices = [i for i, it in enumerate(items) if it.split == "test"]
    all_results: list[ConvergenceResult] = []

    # Evaluate uncalibrated
    metrics = _evaluate_on_test(items, uncalibrated_dists, test_indices)
    all_results.append(ConvergenceResult(
        model=model_name, emotion=emotion,
        n=n_samples, trial=0, method="uncalibrated",
        **metrics,
    ))

    # Evaluate each calibrated method
    for cal_key, (cal_dists, params, calibrator) in per_objective.items():
        metrics = _evaluate_on_test(items, cal_dists, test_indices)
        all_results.append(ConvergenceResult(
            model=model_name, emotion=emotion,
            n=n_samples, trial=0, method=cal_key,
            **metrics,
        ))

    return all_results


def _evaluate_on_test(
    items: list[EmotionItem],
    dists: list[list[float]],
    test_indices: list[int],
) -> dict[str, float]:
    """Compute all metrics on test items. Delegates to convergence_runner."""
    from src.experiments.convergence_runner import _evaluate_on_test as _eval
    return _eval(items, dists, test_indices)
