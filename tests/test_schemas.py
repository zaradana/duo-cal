import pytest
from pathlib import Path
from pydantic import ValidationError

def test_load_emotion_config():
    from src.data.schemas import EmotionRegistry
    registry = EmotionRegistry.from_yaml(Path("config/datasets.yaml"))
    assert "amazon" in registry.datasets
    assert registry.datasets["amazon"].label_min == 1
    assert registry.datasets["amazon"].label_max == 5
    assert "expert1" in registry.datasets["amazon"].experts

def test_load_experiment_config():
    from src.data.schemas import ExperimentConfig
    config = ExperimentConfig.from_yaml(Path("config/experiment.yaml"))
    assert config.experiment_name == "ordinal_sentiments"
    assert len(config.models) >= 1
    assert "ce" in config.calibration.objectives

def test_generation_result_dataclass():
    from src.data.schemas import GenerationResult
    result = GenerationResult(
        model_name="test",
        raw_text="5",
        parsed_label=5,
        parse_success=True,
        label_logprobs=None,
        latency_ms=100.0,
        token_usage=None,
        raw_response=None,
    )
    assert result.parsed_label == 5
    assert result.parse_success is True

def test_model_config_rejects_unknown_adapter():
    from src.data.schemas import ModelConfig
    with pytest.raises(ValidationError):
        ModelConfig(name="x", model_id="y", adapter="unknown")


def test_evaluation_rejects_unknown_decoder():
    from src.data.schemas import EvaluationConfig
    with pytest.raises(ValidationError):
        EvaluationConfig(decoders=["median", "bogus"])


def test_evaluation_config_performance_metrics_field():
    from src.data.schemas import EvaluationConfig
    config = EvaluationConfig()
    assert hasattr(config, "performance_metrics")
    assert "mae" in config.performance_metrics
    assert not hasattr(config, "point_metrics")


def test_evaluation_config_seed_field():
    from src.data.schemas import EvaluationConfig
    config = EvaluationConfig()
    assert hasattr(config, "seed")
    assert config.seed == 42


# ---------------------------------------------------------------------------
# Calibration methods config
# ---------------------------------------------------------------------------

def test_calibration_config_methods_default():
    """Default calibration methods is just ['temperature']."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.methods == ["temperature"]


def test_calibration_config_methods_accepts_all_three():
    """All three calibration methods are valid."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(methods=["temperature", "vector_scaling", "scalar_binning"])
    assert len(config.methods) == 3


def test_calibration_config_methods_rejects_invalid():
    """Invalid calibration method raises validation error."""
    from src.data.schemas import CalibrationConfig
    with pytest.raises(ValidationError):
        CalibrationConfig(methods=["temperature", "bogus"])


def test_calibration_config_target_types_default():
    """Default target_types is ['soft', 'hard']."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.target_types == ["soft", "hard"]


def test_calibration_config_target_types_accepts_valid():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(target_types=["hard"])
    assert config.target_types == ["hard"]


def test_calibration_config_target_types_rejects_invalid():
    from src.data.schemas import CalibrationConfig
    with pytest.raises(ValidationError):
        CalibrationConfig(target_types=["soft", "bogus"])


def test_calibration_config_scalar_binning_n_bins():
    """scalar_binning_n_bins is configurable with a default."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.scalar_binning_n_bins == 10
    config2 = CalibrationConfig(scalar_binning_n_bins=5)
    assert config2.scalar_binning_n_bins == 5


def test_experiment_config_loads_methods_from_yaml(tmp_path):
    """methods field loads from YAML config."""
    from src.data.schemas import ExperimentConfig
    yaml_content = """
experiment_name: test
calibration:
  methods: [temperature, vector_scaling, scalar_binning]
  objectives: [rps]
  scalar_binning_n_bins: 5
"""
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml_content)
    config = ExperimentConfig.from_yaml(config_path)
    assert config.calibration.methods == ["temperature", "vector_scaling", "scalar_binning"]
    assert config.calibration.scalar_binning_n_bins == 5


# ---------------------------------------------------------------------------
# ModelConfig disable_thinking
# ---------------------------------------------------------------------------

def test_model_config_max_new_tokens_override():
    """ModelConfig can override max_new_tokens per model."""
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="gpt-oss", adapter="fireworks", model_id="gpt-oss-120b", max_new_tokens=16)
    assert mc.max_new_tokens == 16


def test_model_config_max_new_tokens_default_none():
    """max_new_tokens defaults to None (use global config)."""
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="test", adapter="openai", model_id="gpt-4o")
    assert mc.max_new_tokens is None


def test_model_config_reasoning_effort_default_none():
    """reasoning_effort defaults to None (don't send param)."""
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="test", adapter="openrouter", model_id="some/model")
    assert mc.reasoning_effort is None


def test_model_config_reasoning_effort_none_value():
    """reasoning_effort can be set to 'none' to disable thinking."""
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="qwen3", adapter="fireworks", model_id="qwen3-8b", reasoning_effort="none")
    assert mc.reasoning_effort == "none"


def test_model_config_reasoning_effort_low():
    """reasoning_effort can be set to 'low'."""
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="gpt-oss", adapter="fireworks", model_id="gpt-oss-120b", reasoning_effort="low")
    assert mc.reasoning_effort == "low"


def test_model_config_reasoning_effort_rejects_invalid():
    """reasoning_effort rejects invalid values."""
    from pydantic import ValidationError
    from src.data.schemas import ModelConfig
    with pytest.raises(ValidationError):
        ModelConfig(name="x", adapter="fireworks", model_id="y", reasoning_effort="turbo")


# ---------------------------------------------------------------------------
# InferenceConfig learning_modes
# ---------------------------------------------------------------------------

def test_inference_config_learning_modes_default():
    from src.data.schemas import InferenceConfig
    config = InferenceConfig()
    assert config.learning_modes == ["zero_shot", "few_shot"]

def test_inference_config_learning_modes_accepts_valid():
    from src.data.schemas import InferenceConfig
    config = InferenceConfig(learning_modes=["few_shot"])
    assert config.learning_modes == ["few_shot"]

def test_inference_config_learning_modes_rejects_invalid():
    from src.data.schemas import InferenceConfig
    with pytest.raises(ValidationError):
        InferenceConfig(learning_modes=["bogus"])

def test_inference_config_learning_modes_rejects_empty():
    from src.data.schemas import InferenceConfig
    with pytest.raises(ValidationError):
        InferenceConfig(learning_modes=[])


# ---------------------------------------------------------------------------
# New calibration methods and objectives
# ---------------------------------------------------------------------------

def test_calibration_config_accepts_all_methods():
    """All six calibration methods are valid."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(methods=[
        "temperature", "vector_scaling", "scalar_binning",
        "histogram_binning", "isotonic_regression", "dirichlet",
    ])
    assert len(config.methods) == 6


def test_calibration_config_accepts_ce_objective():
    """CE objective is valid."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(objectives=["rps", "ce"])
    assert "ce" in config.objectives


def test_calibration_config_rejects_invalid_method():
    """Invalid method name still raises."""
    from src.data.schemas import CalibrationConfig
    with pytest.raises(ValidationError):
        CalibrationConfig(methods=["histogram_binning", "bogus"])


def test_calibration_config_rejects_invalid_objective():
    """Invalid objective name still raises."""
    from src.data.schemas import CalibrationConfig
    with pytest.raises(ValidationError):
        CalibrationConfig(objectives=["ce", "bogus"])


def test_calibration_config_histogram_binning_n_bins():
    """histogram_binning_n_bins is configurable with default."""
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.histogram_binning_n_bins == 10
    config2 = CalibrationConfig(histogram_binning_n_bins=5)
    assert config2.histogram_binning_n_bins == 5


def test_experiment_config_loads_new_methods_from_yaml(tmp_path):
    """New methods and objectives load from YAML config."""
    from src.data.schemas import ExperimentConfig
    yaml_content = """
experiment_name: test
calibration:
  methods: [temperature, histogram_binning, isotonic_regression, dirichlet]
  objectives: [rps, ce]
  histogram_binning_n_bins: 7
"""
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml_content)
    config = ExperimentConfig.from_yaml(config_path)
    assert "histogram_binning" in config.calibration.methods
    assert "dirichlet" in config.calibration.methods
    assert "ce" in config.calibration.objectives
    assert config.calibration.histogram_binning_n_bins == 7


# ---------------------------------------------------------------------------
# Sampling robustness config
# ---------------------------------------------------------------------------

def test_sampling_robustness_config_defaults():
    from src.data.schemas import SamplingRobustnessConfig
    config = SamplingRobustnessConfig()
    assert config.n_values == [5, 10, 20, 50, 100, 200]
    assert config.n_trials == 50
    assert config.seed == 42
    assert "rps" in config.metrics
    assert "ece" in config.metrics
    assert "unimodality" in config.metrics
    assert len(config.metrics) == 15


def test_sampling_robustness_config_from_yaml(tmp_path):
    from src.data.schemas import SamplingRobustnessConfig
    yaml_content = """
n_values: [5, 10, 50]
n_trials: 10
seed: 123
metric: wasserstein_1
"""
    config_path = tmp_path / "sr.yaml"
    config_path.write_text(yaml_content)
    import yaml
    with open(config_path) as f:
        data = yaml.safe_load(f)
    config = SamplingRobustnessConfig.model_validate(data)
    assert config.n_values == [5, 10, 50]
    assert config.n_trials == 10


def test_model_config_max_temperature():
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="claude", adapter="anthropic", model_id="claude-sonnet-4-0", max_temperature=1.0)
    assert mc.max_temperature == 1.0


def test_model_config_max_temperature_default_none():
    from src.data.schemas import ModelConfig
    mc = ModelConfig(name="gpt", adapter="openai", model_id="gpt-4o")
    assert mc.max_temperature is None


def test_calibration_config_l2_lambda():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.l2_lambda == 0.1
    config2 = CalibrationConfig(l2_lambda=0.5)
    assert config2.l2_lambda == 0.5


def test_calibration_config_rps_ce_alpha():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.rps_ce_alpha == 0.2
    config2 = CalibrationConfig(rps_ce_alpha=0.5)
    assert config2.rps_ce_alpha == 0.5


def test_calibration_config_accepts_rps_l2_objective():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(objectives=["rps_l2", "rps_ce"])
    assert "rps_l2" in config.objectives
    assert "rps_ce" in config.objectives


def test_odir_objectives_are_valid():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(objectives=["rps_odir", "ce_odir", "rps_ce_odir", "rps_ce_l2"])
    assert config.objectives == ["rps_odir", "ce_odir", "rps_ce_odir", "rps_ce_l2"]


def test_odir_lambda_default():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.odir_lambda == 0.1


def test_sce_orcu_objectives_are_valid():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig(objectives=["sce", "sce_odir", "sce_orcu", "sce_odir_orcu"])
    assert config.objectives == ["sce", "sce_odir", "sce_orcu", "sce_odir_orcu"]


def test_unimodal_params_default():
    from src.data.schemas import CalibrationConfig
    config = CalibrationConfig()
    assert config.unimodal_t == 3.0
    assert config.unimodal_lambda == 1.0
