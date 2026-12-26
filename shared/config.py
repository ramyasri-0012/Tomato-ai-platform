"""Central configuration, provider catalog, and INR pricing for Tomato AI Platform."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    input_inr_per_1k: float
    output_inr_per_1k: float
    avg_latency_ms: float
    quality_score: float  # 0.0 to 1.0


# Catalog of supported models across 3 providers (OpenAI, Anthropic, Gemini)
MODEL_CATALOG: list[ModelSpec] = [
    ModelSpec("openai", "gpt-4o-mini", input_inr_per_1k=0.013, output_inr_per_1k=0.052, avg_latency_ms=320.0, quality_score=0.84),
    ModelSpec("openai", "gpt-4o", input_inr_per_1k=0.215, output_inr_per_1k=0.860, avg_latency_ms=650.0, quality_score=0.95),
    ModelSpec("anthropic", "claude-3-5-haiku", input_inr_per_1k=0.068, output_inr_per_1k=0.340, avg_latency_ms=280.0, quality_score=0.85),
    ModelSpec("anthropic", "claude-3-7-sonnet", input_inr_per_1k=0.258, output_inr_per_1k=1.290, avg_latency_ms=700.0, quality_score=0.96),
    ModelSpec("gemini", "gemini-2.5-flash", input_inr_per_1k=0.008, output_inr_per_1k=0.032, avg_latency_ms=220.0, quality_score=0.86),
    ModelSpec("gemini", "gemini-2.5-pro", input_inr_per_1k=0.108, output_inr_per_1k=0.430, avg_latency_ms=580.0, quality_score=0.94),
]

PROVIDERS: list[str] = ["openai", "anthropic", "gemini"]

MODEL_BY_NAME: dict[str, ModelSpec] = {m.model: m for m in MODEL_CATALOG}


class Settings:
    DATABASE_PATH: str = os.getenv("DATABASE_PATH", "./tomato_platform.db")
    ENABLE_EVAL_HOOKS: bool = os.getenv("ENABLE_EVAL_HOOKS", "true").lower() in ("1", "true", "yes")
    PROVIDER_MODE: str = os.getenv("PROVIDER_MODE", "auto").lower()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    CACHE_ENABLED: bool = os.getenv("CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
    CACHE_SIMILARITY_THRESHOLD: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.88"))
    CACHE_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

    CB_FAILURE_THRESHOLD: int = int(os.getenv("CB_FAILURE_THRESHOLD", "3"))
    CB_RECOVERY_TIMEOUT_SECONDS: float = float(os.getenv("CB_RECOVERY_TIMEOUT_SECONDS", "30"))

    SHADOW_SAMPLE_RATE: float = float(os.getenv("SHADOW_SAMPLE_RATE", "0.0"))
    SHADOW_CANDIDATE_MODEL: str = os.getenv("SHADOW_CANDIDATE_MODEL", "gemini-2.5-flash")

    GATEWAY_HOST: str = os.getenv("GATEWAY_HOST", "0.0.0.0")
    GATEWAY_PORT: int = int(os.getenv("GATEWAY_PORT", "8000"))
    CONTROL_PLANE_PORT: int = int(os.getenv("CONTROL_PLANE_PORT", "8001"))


settings = Settings()
