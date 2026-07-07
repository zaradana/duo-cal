from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from src.data.schemas import GenerationResult


class InferenceCache:
    def __init__(self, cache_dir: Path = Path("cache")):
        self.cache_dir = cache_dir

    def _key_path(self, model: str, emotion: str, prompt_version: str, item_id: str) -> Path:
        return self.cache_dir / model / emotion / prompt_version / f"{item_id}.json"

    def get(self, model: str, emotion: str, prompt_version: str, item_id: str) -> GenerationResult | None:
        path = self._key_path(model, emotion, prompt_version, item_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return None  # use get_many for lists
        return self._from_dict(data)

    def put(self, model: str, emotion: str, prompt_version: str, item_id: str, result: GenerationResult) -> None:
        path = self._key_path(model, emotion, prompt_version, item_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._to_dict(result), ensure_ascii=False))

    def get_many(self, model: str, emotion: str, prompt_version: str, item_id: str) -> list[GenerationResult] | None:
        path = self._key_path(model, emotion, prompt_version, item_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            return None
        return [self._from_dict(d) for d in data]

    def put_many(self, model: str, emotion: str, prompt_version: str, item_id: str, results: list[GenerationResult]) -> None:
        path = self._key_path(model, emotion, prompt_version, item_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([self._to_dict(r) for r in results], ensure_ascii=False))

    def append_one(self, model: str, emotion: str, prompt_version: str, item_id: str, result: GenerationResult) -> None:
        """Append a single sample to the cache list. Creates the list if it doesn't exist."""
        path = self._key_path(model, emotion, prompt_version, item_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            data = json.loads(path.read_text())
            if not isinstance(data, list):
                data = []
        else:
            data = []
        data.append(self._to_dict(result))
        self._atomic_write(path, json.dumps(data, ensure_ascii=False))

    def count_many(self, model: str, emotion: str, prompt_version: str, item_id: str) -> int:
        """Return number of cached samples for an item."""
        path = self._key_path(model, emotion, prompt_version, item_id)
        if not path.exists():
            return 0
        data = json.loads(path.read_text())
        return len(data) if isinstance(data, list) else 0

    @staticmethod
    def _temp_key(item_id: str, temperature: float) -> str:
        """Encode temperature into item ID: item_id__temp_0.70"""
        return f"{item_id}__temp_{temperature:.2f}"

    def get_samples_at_temperature(
        self, model: str, emotion: str, prompt_version: str,
        item_id: str, temperature: float,
    ) -> list[GenerationResult] | None:
        temp_id = self._temp_key(item_id, temperature)
        return self.get_many(model, emotion, prompt_version, temp_id)

    def count_samples_at_temperature(
        self, model: str, emotion: str, prompt_version: str,
        item_id: str, temperature: float,
    ) -> int:
        temp_id = self._temp_key(item_id, temperature)
        return self.count_many(model, emotion, prompt_version, temp_id)

    def append_sample_at_temperature(
        self, model: str, emotion: str, prompt_version: str,
        item_id: str, temperature: float, result: GenerationResult,
    ) -> None:
        temp_id = self._temp_key(item_id, temperature)
        self.append_one(model, emotion, prompt_version, temp_id, result)

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        """Write content to path atomically via temp file + os.replace.

        Used by append_one (read-modify-write cycle) where a crash mid-write
        would corrupt existing data. put/put_many are simple overwrites where
        a crash just loses the single new write, so they use path.write_text.
        """
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            os.write(fd, content.encode())
            os.close(fd)
            fd = -1
            os.replace(tmp, path)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @staticmethod
    def _to_dict(result: GenerationResult) -> dict:
        import numpy as np  # local import to avoid hard dep at module level
        d = asdict(result)
        # Convert int keys in label_logprobs to strings for JSON
        if d["label_logprobs"] is not None:
            d["label_logprobs"] = {str(k): v for k, v in d["label_logprobs"].items()}
        # Coerce numpy scalar types to native Python types so json.dumps works
        if isinstance(d.get("parsed_label"), np.integer):
            d["parsed_label"] = int(d["parsed_label"])
        return d

    @staticmethod
    def _from_dict(d: dict) -> GenerationResult:
        # Convert string keys back to ints
        if d["label_logprobs"] is not None:
            d["label_logprobs"] = {int(k): v for k, v in d["label_logprobs"].items()}
        return GenerationResult(**d)
