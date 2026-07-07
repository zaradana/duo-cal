from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from collections import Counter
from pathlib import Path

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, before_sleep_log

from src.adapters.base import ModelAdapter
from src.data.cache import InferenceCache
from src.core.logger import get_logger
from src.data.dataset import EmotionItem
from src.inference.prompts import render_strict_reprompt
from src.data.schemas import GenerationResult, InferenceConfig

logger = get_logger(__name__)

_TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _safe_int_status(status) -> int | None:
    """Try to convert a status to int; return None if it's not numeric."""
    try:
        return int(status)
    except (ValueError, TypeError):
        return None


def _is_transient(exc: BaseException) -> bool:
    """Check if an exception represents a transient HTTP error worth retrying."""
    # Check common status attributes: status_code (openai/httpx), status (aiohttp), code (google genai)
    for attr in ("status_code", "status", "code"):
        val = getattr(exc, attr, None)
        code = _safe_int_status(val)
        if code and code in _TRANSIENT_STATUS_CODES:
            return True
    if hasattr(exc, "response"):
        resp_status = getattr(exc.response, "status_code", None)
        code = _safe_int_status(resp_status)
        if code and code in _TRANSIENT_STATUS_CODES:
            return True
    return False


class RateLimiter:
    """Proactive rate limiter — spaces requests to stay under RPM limits."""

    def __init__(self, rpm: int):
        self._interval = 60.0 / rpm
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._last + self._interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


class InferenceOrchestrator:
    def __init__(
        self,
        cache: InferenceCache,
        prompt_template_path: Path = Path("prompts/ordinal_v1.txt"),
        few_shot_examples: list[dict] | None = None,
    ):
        self.cache = cache
        self.prompt_template_path = prompt_template_path
        self._template = prompt_template_path.read_text() if prompt_template_path.exists() else None
        self._few_shot_examples = few_shot_examples or []
        self.prompt_version = self._derive_prompt_version()

    def _derive_prompt_version(self) -> str:
        if self._template is None:
            return "no_template"
        content = self._template
        if self._few_shot_examples:
            content += "\n" + str(self._few_shot_examples)
        return hashlib.sha256(content.encode()).hexdigest()[:8]

    def _format_examples(self) -> str:
        if not self._few_shot_examples:
            return ""
        lines = ["\nExamples:"]
        for ex in self._few_shot_examples:
            lines.append(f"Text: \"{ex['sentence']}\"")
            lines.append(f"Score: {ex['score']}")
            lines.append("")
        lines.append("---")
        lines.append("Now rate this text:")
        lines.append("")
        return "\n".join(lines) + "\n"

    def _label_space_for(self, item: EmotionItem) -> list[int]:
        return list(range(item.label_min, item.label_max + 1))

    def _render_prompt(self, item: EmotionItem) -> str:
        if self._template is None:
            return item.sentence
        label_set = ", ".join(str(i) for i in range(item.label_min, item.label_max + 1))
        return (
            self._template
            .replace("{{sentence}}", item.sentence)
            .replace("{{emotion}}", item.emotion)
            .replace("{{label_min}}", str(item.label_min))
            .replace("{{label_max}}", str(item.label_max))
            .replace("{{label_set}}", label_set)
            .replace("{{examples}}", self._format_examples())
        )

    async def run_all(
        self,
        adapters: list[ModelAdapter],
        items: list[EmotionItem],
        config: InferenceConfig,
    ) -> list[list[GenerationResult]]:
        return await asyncio.gather(
            *[self.run_model(adapter, items, config) for adapter in adapters]
        )

    async def run_model(
        self,
        adapter: ModelAdapter,
        items: list[EmotionItem],
        config: InferenceConfig,
    ) -> list[GenerationResult]:
        semaphore = asyncio.Semaphore(config.max_concurrency)
        rate_limiter = RateLimiter(adapter.rpm) if adapter.rpm else None
        tasks = [
            self._infer_item(adapter, item, config, semaphore, rate_limiter)
            for item in items
        ]
        return await asyncio.gather(*tasks)

    async def _infer_item(
        self,
        adapter: ModelAdapter,
        item: EmotionItem,
        config: InferenceConfig,
        semaphore: asyncio.Semaphore,
        rate_limiter: RateLimiter | None = None,
    ) -> GenerationResult:
        label_space = self._label_space_for(item)
        prompt = self._render_prompt(item)

        try:
            if adapter.supports_logprobs:
                return await self._infer_logprobs(
                    adapter, item, prompt, label_space, config, semaphore, rate_limiter,
                )
            return await self._infer_sampling(
                adapter, item, prompt, label_space, config, semaphore, rate_limiter,
            )
        except Exception as e:
            logger.error(
                "Item %s failed for %s after retries: %s",
                item.item_id, adapter.name, e,
            )
            return GenerationResult(
                model_name=adapter.name,
                raw_text="",
                parsed_label=None,
                parse_success=False,
                label_logprobs=None,
                latency_ms=0,
                token_usage={},
                raw_response=str(e),
            )

    async def _infer_logprobs(
        self,
        adapter: ModelAdapter,
        item: EmotionItem,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
        semaphore: asyncio.Semaphore,
        rate_limiter: RateLimiter | None,
    ) -> GenerationResult:
        cached = self.cache.get(adapter.name, item.emotion, self.prompt_version, item.item_id)
        if cached is not None:
            return cached

        async with semaphore:
            if rate_limiter:
                await rate_limiter.acquire()
            result = await self._call_with_parse_retry(adapter, prompt, label_space, config)
        self.cache.put(adapter.name, item.emotion, self.prompt_version, item.item_id, result)
        return result

    async def _infer_sampling(
        self,
        adapter: ModelAdapter,
        item: EmotionItem,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
        semaphore: asyncio.Semaphore,
        rate_limiter: RateLimiter | None,
    ) -> GenerationResult:
        # Always cache a greedy result for the greedy baseline
        greedy_key = f"{item.item_id}__greedy"
        cached_greedy = self.cache.get(adapter.name, item.emotion, self.prompt_version, greedy_key)
        if cached_greedy is None:
            async with semaphore:
                if rate_limiter:
                    await rate_limiter.acquire()
                greedy_result = await self._call_with_parse_retry(adapter, prompt, label_space, config)
            self.cache.put(adapter.name, item.emotion, self.prompt_version, greedy_key, greedy_result)

        n = config.fallback_sampling.n_samples
        cached_count = self.cache.count_many(adapter.name, item.emotion, self.prompt_version, item.item_id)
        if cached_count >= n:
            cached_many = self.cache.get_many(adapter.name, item.emotion, self.prompt_version, item.item_id)
            return self._aggregate_samples(cached_many, adapter.name, label_space)

        remaining = n - cached_count
        if cached_count > 0:
            logger.info("Resuming %s/%s: %d/%d samples cached", adapter.name, item.item_id, cached_count, n)

        sample_config = config.model_copy(update={"greedy_temperature": config.fallback_sampling.temperature})

        for _ in range(remaining):
            async with semaphore:
                if rate_limiter:
                    await rate_limiter.acquire()
                r = await self._api_call(adapter, prompt, label_space, sample_config)
                self.cache.append_one(adapter.name, item.emotion, self.prompt_version, item.item_id, r)

        cached_many = self.cache.get_many(adapter.name, item.emotion, self.prompt_version, item.item_id)
        return self._aggregate_samples(cached_many, adapter.name, label_space)

    def get_greedy_results(
        self,
        adapter: ModelAdapter,
        items: list[EmotionItem],
    ) -> list[GenerationResult | None]:
        """Retrieve cached greedy results for all items.

        For logprobs models, the main cached result IS the greedy result.
        For sampling models, it's stored under the __greedy suffix.
        """
        results = []
        for item in items:
            if adapter.supports_logprobs:
                r = self.cache.get(adapter.name, item.emotion, self.prompt_version, item.item_id)
            else:
                r = self.cache.get(adapter.name, item.emotion, self.prompt_version, f"{item.item_id}__greedy")
            results.append(r)
        return results

    # -- API call layers --

    @retry(
        retry=retry_if_exception(_is_transient),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(4),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _api_call(
        self,
        adapter: ModelAdapter,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult:
        """Single API call with tenacity retry on transient errors (429, 5xx)."""
        return await adapter.generate(prompt, label_space, config)

    async def _call_with_parse_retry(
        self,
        adapter: ModelAdapter,
        prompt: str,
        label_space: list[int],
        config: InferenceConfig,
    ) -> GenerationResult:
        """API call + re-prompt on parse failures."""
        result = await self._api_call(adapter, prompt, label_space, config)
        if result.parse_success:
            return result

        for _ in range(config.max_retries - 1):
            strict = render_strict_reprompt(label_space)
            retry_result = await self._api_call(
                adapter, prompt + "\n\n" + strict, label_space, config,
            )
            if retry_result.parse_success:
                return retry_result

        logger.warning("Parse failure for model %s after %d retries: raw_text=%r",
                       adapter.name, config.max_retries, result.raw_text)
        return result

    # -- Aggregation --

    @staticmethod
    def _aggregate_samples(
        results: list[GenerationResult],
        model_name: str,
        label_space: list[int],
    ) -> GenerationResult:
        counts: Counter[int] = Counter()
        for r in results:
            if r.parse_success and r.parsed_label is not None:
                counts[r.parsed_label] += 1

        total = sum(counts.values())
        if total == 0:
            return GenerationResult(
                model_name=model_name,
                raw_text="",
                parsed_label=None,
                parse_success=False,
                label_logprobs=None,
                latency_ms=sum(r.latency_ms for r in results),
                token_usage=None,
                raw_response=None,
            )

        label_logprobs = {}
        for k in label_space:
            p = counts.get(k, 0) / total
            if p > 0:
                label_logprobs[k] = math.log(p)

        most_common = counts.most_common(1)[0][0]

        return GenerationResult(
            model_name=model_name,
            raw_text=f"sampled({total})",
            parsed_label=most_common,
            parse_success=True,
            label_logprobs=label_logprobs,
            latency_ms=sum(r.latency_ms for r in results),
            token_usage=None,
            raw_response=None,
        )
