from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# --- Emotion registry ---

class EmotionConfig(BaseModel):
    label_min: int
    label_max: int
    description: str = ""
    prompt_template: str = "prompts/ordinal_v1.txt"
    experts: list[str] = []
    crowd_raters: list[str] = []
    internal: bool = False  # if True, excluded from --emotion all (use for test fixtures)
    group: str | None = None  # group name for --dataset <group> (e.g. "emotions")
    sample_size: int | None = None
    source: str | None = None
    source_category: str | None = None
    source_path: str | None = None  # local path to raw file (e.g. Kaggle TSV)

    @model_validator(mode="after")
    def _validate_source_category(self) -> EmotionConfig:
        if self.source_category is not None and self.source != "amazon":
            raise ValueError(
                "source_category is only valid when source='amazon', "
                f"got source={self.source!r}"
            )
        return self


class EmotionRegistry(BaseModel):
    datasets: dict[str, EmotionConfig]

    @classmethod
    def from_yaml(cls, path: Path) -> EmotionRegistry:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)


# --- Experiment config ---

class ModelConfig(BaseModel):
    name: str
    adapter: Literal["openai", "openrouter", "gemini", "anthropic", "fireworks"]
    model_id: str
    supports_logprobs: bool = False
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    max_new_tokens: int | None = None
    rpm: int | None = None
    max_temperature: float | None = None


class FallbackSamplingConfig(BaseModel):
    temperature: float = 0.7
    n_samples: int = 30


VALID_LEARNING_MODES = {"zero_shot", "few_shot"}


class InferenceConfig(BaseModel):
    greedy_temperature: float = 0.0
    max_new_tokens: int = 1
    max_concurrency: int = 10
    max_retries: int = 3
    top_logprobs: int = 20
    missing_logit: float = -100.0  # sentinel for label tokens absent from top logprobs
    fallback_sampling: FallbackSamplingConfig = FallbackSamplingConfig()
    learning_modes: list[str] = ["zero_shot", "few_shot"]

    @field_validator("learning_modes", mode="before")
    @classmethod
    def validate_learning_modes(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("learning_modes must not be empty")
        invalid = [m for m in v if m not in VALID_LEARNING_MODES]
        if invalid:
            raise ValueError(
                f"Unknown learning mode(s): {invalid}. "
                f"Must be one of {sorted(VALID_LEARNING_MODES)}"
            )
        return v


class TauSearchConfig(BaseModel):
    method: Literal["grid", "grid+refine"] = "grid+refine"
    grid_values: list[float] = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
    refine_step: float = 0.1
    refine_max: float = 10.0


VALID_OBJECTIVES = {"rps", "wasserstein_1", "soft_nll", "ce", "rps_l2", "rps_ce", "ce_l2", "ce_l1", "rps_odir", "ce_odir", "rps_ce_odir", "rps_ce_l2", "w1_ce", "w1_ce_odir", "w1_ce_l2", "w1_odir", "sce", "sce_odir", "sce_orcu", "sce_odir_orcu", "ce_orcu"}
VALID_CALIBRATION_METHODS = {"temperature", "vector_scaling", "scalar_binning", "histogram_binning", "isotonic_regression", "dirichlet"}
VALID_TARGET_TYPES = {"soft", "hard"}


class CalibrationConfig(BaseModel):
    methods: list[str] = ["temperature"]
    objectives: list[str] = ["rps", "wasserstein_1"]
    target_types: list[str] = ["soft", "hard"]
    tau_search: TauSearchConfig = TauSearchConfig()
    soft_nll_sigma: float = 1.0
    scalar_binning_n_bins: int = 10
    histogram_binning_n_bins: int = 10
    l2_lambda: float = 0.1   # L2 regularization strength for rps_l2 and ce_l2 objectives
    l1_lambda: float = 0.1   # L1 regularization strength for ce_l1 objective
    rps_ce_alpha: float = 0.2    # CE blend weight for rps_ce objective (0=pure RPS, 1=pure CE)
    odir_lambda: float = 0.1  # ODIR regularization strength (off-diagonal + bias penalty)
    unimodal_t: float = 3.0      # ORCU log-barrier sharpness parameter
    unimodal_lambda: float = 1.0  # ORCU unimodality regularization weight
    sord_sigma: float = 1.0       # SORD bandwidth parameter (σ in exp(-(y-k)²/σ²))

    @field_validator("methods", mode="before")
    @classmethod
    def validate_methods(cls, v: list[str]) -> list[str]:
        invalid = [m for m in v if m not in VALID_CALIBRATION_METHODS]
        if invalid:
            raise ValueError(
                f"Unknown calibration method(s): {invalid}. "
                f"Must be one of {sorted(VALID_CALIBRATION_METHODS)}"
            )
        return v

    @field_validator("objectives", mode="before")
    @classmethod
    def validate_objectives(cls, v: list[str]) -> list[str]:
        invalid = [o for o in v if o not in VALID_OBJECTIVES]
        if invalid:
            raise ValueError(
                f"Unknown calibration objective(s): {invalid}. "
                f"Must be one of {sorted(VALID_OBJECTIVES)}"
            )
        return v

    @field_validator("target_types", mode="before")
    @classmethod
    def validate_target_types(cls, v: list[str]) -> list[str]:
        invalid = [t for t in v if t not in VALID_TARGET_TYPES]
        if invalid:
            raise ValueError(
                f"Unknown target type(s): {invalid}. "
                f"Must be one of {sorted(VALID_TARGET_TYPES)}"
            )
        return v


VALID_DECODERS = {"median", "mode", "expected"}


class EvaluationConfig(BaseModel):
    include_greedy: bool = False
    decoders: list[str] = ["median"]
    performance_metrics: list[str] = ["mae", "rmse", "accuracy", "within_1"]
    confidence_metrics: list[str] = ["top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"]
    distribution_metrics: list[str] = []
    agreement_metrics: list[str] = ["kappa", "spearman", "alpha"]
    seed: int = 42

    @field_validator("decoders", mode="before")
    @classmethod
    def validate_decoders(cls, v: list[str]) -> list[str]:
        invalid = [d for d in v if d not in VALID_DECODERS]
        if invalid:
            raise ValueError(
                f"Unknown decoder(s): {invalid}. "
                f"Must be one of {sorted(VALID_DECODERS)}"
            )
        return v

    @field_validator("confidence_metrics", mode="before")
    @classmethod
    def validate_confidence_metrics(cls, v: list[str]) -> list[str]:
        valid = {"top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"}
        invalid = [m for m in v if m not in valid]
        if invalid:
            raise ValueError(
                f"Unknown confidence metric(s): {invalid}. "
                f"Must be one of {sorted(valid)}"
            )
        return v


class DatasetConfig(BaseModel):
    emotions_config: str = "config/datasets.yaml"
    split_ratio: float = 0.5
    seed: int = 42


class SamplingRobustnessConfig(BaseModel):
    n_values: list[int] = [5, 10, 20, 50, 100, 200]
    n_trials: int = 50
    seed: int = 42
    metrics: list[str] = ["rps", "wasserstein_1", "mae", "rmse", "accuracy", "within_1", "kappa", "ece", "sce", "ace", "unimodality", "top_prob", "within_1_prob", "ordinal_variance", "interval_width_80"]
    simulate_methods: list[str] = ["dirichlet", "isotonic_regression"]
    simulate_objectives: list[str] = ["sce_orcu", "ce"]


class ExperimentConfig(BaseModel):
    experiment_name: str
    dataset: DatasetConfig = DatasetConfig()
    inference: InferenceConfig = InferenceConfig()
    models: list[ModelConfig] = []
    calibration: CalibrationConfig = CalibrationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    sampling_robustness: SamplingRobustnessConfig = SamplingRobustnessConfig()

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)


class SubmissionRAI(BaseModel):
    data_collection: str
    annotator_demographics: str
    known_biases: str
    intended_uses: str
    prohibited_uses: str
    maintenance: str


class SubmissionMetadata(BaseModel):
    name: str
    description: str
    language: str = "en"
    task_categories: list[str] = ["text-classification"]


class SubmissionConfig(BaseModel):
    repo: str
    private: bool = True
    license: str = "cc-by-4.0"
    datasets_config: str = "config/datasets.yaml"
    metadata: SubmissionMetadata
    rai: SubmissionRAI

    @classmethod
    def from_yaml(cls, path: Path) -> "SubmissionConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data["submission"])


# --- Data classes for pipeline results ---

@dataclass
class GenerationResult:
    model_name: str
    raw_text: str
    parsed_label: int | None
    parse_success: bool
    label_logprobs: dict[int, float] | None
    latency_ms: float
    token_usage: dict | None
    raw_response: dict | str | None
