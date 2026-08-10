"""Typed settings. One class, validated at import of ``get_settings()``, fail fast."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every knob the pipeline reads."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Frontier models (data generation, judge, and the prompted baselines)
    anthropic_api_key: SecretStr
    generator_model: str = "claude-sonnet-5-5"
    judge_model: str = "claude-sonnet-5-5"
    baseline_small_model: str = "claude-haiku-5-5"
    baseline_large_model: str = "claude-sonnet-5-5"

    # Fine-tuned model served by vLLM (OpenAI-compatible)
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_model: str = "invoice-extract-qwen2.5-3b"

    # Data
    data_dir: Path = Path("data")
    n_synthetic: int = Field(default=3000, ge=10)
    judge_min_score: int = Field(default=4, ge=1, le=5)
    seed: int = 42

    # Pricing (USD per 1M tokens) used by the cost column; keep in sync with docs/evals.md
    price_in_small: float = 1.0
    price_out_small: float = 5.0
    price_in_large: float = 3.0
    price_out_large: float = 15.0
    gpu_usd_per_hour: float = 0.44  # RunPod A10 24 GB community cloud

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()  # type: ignore[call-arg]
