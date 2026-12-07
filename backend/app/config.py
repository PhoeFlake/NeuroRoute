"""Configuration and Groq model registry for NeuroRoute (strictly monotonic tier pricing)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Official pricing references verified against Groq Console / Pricing docs:
# https://console.groq.com/docs/models and https://groq.com/pricing
GROQ_PRICING_SOURCE = "https://console.groq.com/docs/models & https://groq.com/pricing"


@dataclass(frozen=True)
class ModelSpec:
    tier: str
    model_id: str
    display_name: str
    provider: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    avg_tps: int
    context_window: int
    capabilities: tuple[str, ...]
    fallback_ids: tuple[str, ...] = ()
    audio_cost_per_hour: float = 0.0
    pricing_note: str = "Groq published developer rate"
    supports_json_mode: bool = True


class Settings:
    def __init__(self) -> None:
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_base_url: str = os.getenv(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        ).rstrip("/")
        self.force_simulation: bool = (
            os.getenv("NEUROROUTE_FORCE_SIMULATION", "false").lower() == "true"
        )
        # Planner defaults to small tier (llama-3.1-8b-instant, supports Groq json_object mode)
        self.planner_tier: str = os.getenv("NEUROROUTE_PLANNER_TIER", "small").strip().lower()
        if self.planner_tier not in ("small", "medium", "large"):
            self.planner_tier = "small"
        if os.getenv("VERCEL"):
            self.db_path: Path = Path("/tmp/neuroroute.db")
        else:
            self.db_path = BASE_DIR / "data" / "neuroroute.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Strictly monotonic cost ordering across verified unrestricted Groq models:
        # small ($0.17/$0.36) < medium ($0.33/$0.71) < large ($0.80/$4.00)
        self.models: Dict[str, ModelSpec] = {
            "small": ModelSpec(
                tier="small",
                model_id=os.getenv("NEUROROUTE_MODEL_SMALL", "openai/gpt-oss-20b"),
                display_name="GPT-OSS 20B Fast",
                provider="Groq LPU",
                input_cost_per_1m=0.17,
                output_cost_per_1m=0.36,
                avg_tps=380,
                context_window=131072,
                capabilities=("fast_qa", "classification", "summarization"),
                fallback_ids=("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
                pricing_note="Groq published developer rate",
            ),
            "medium": ModelSpec(
                tier="medium",
                model_id=os.getenv("NEUROROUTE_MODEL_MEDIUM", "openai/gpt-oss-120b"),
                display_name="GPT-OSS 120B Balanced",
                provider="Groq LPU",
                input_cost_per_1m=0.33,
                output_cost_per_1m=0.71,
                avg_tps=210,
                context_window=131072,
                capabilities=("rag_synthesis", "reasoning", "code", "tool_synthesis"),
                fallback_ids=("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"),
                pricing_note="Groq published developer rate",
            ),
            "large": ModelSpec(
                tier="large",
                model_id=os.getenv("NEUROROUTE_MODEL_LARGE", "qwen/qwen3.8-27b"),
                display_name="Qwen3.8 27B Reasoning",
                provider="Groq LPU",
                input_cost_per_1m=0.80,
                output_cost_per_1m=4.00,
                avg_tps=260,
                context_window=131072,
                capabilities=("deep_reasoning", "high_risk", "complex_planning"),
                fallback_ids=("qwen/qwen3.8-27b", "openai/gpt-oss-120b"),
                pricing_note="Groq preview rate",
            ),
            "verifier": ModelSpec(
                tier="verifier",
                model_id=os.getenv("NEUROROUTE_MODEL_VERIFIER", "qwen/qwen3.8-27b"),
                display_name="Cross-Model Verifier (Qwen3.8 27B)",
                provider="Groq LPU",
                input_cost_per_1m=0.80,
                output_cost_per_1m=4.00,
                avg_tps=260,
                context_window=131072,
                capabilities=("verification", "critique", "hallucination_check"),
                fallback_ids=("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"),
                pricing_note="Groq preview rate (separate model family from GPT-OSS tiers)",
            ),
            "judge": ModelSpec(
                tier="judge",
                model_id=os.getenv("NEUROROUTE_MODEL_JUDGE", "openai/gpt-oss-120b"),
                display_name="Benchmark Rubric Judge (GPT-OSS 120B)",
                provider="Groq LPU",
                input_cost_per_1m=0.33,
                output_cost_per_1m=0.71,
                avg_tps=210,
                context_window=131072,
                capabilities=("rubric_grading", "evaluation"),
                fallback_ids=("openai/gpt-oss-120b", "qwen/qwen3.8-27b"),
                pricing_note="Groq published developer rate (separate TPM bucket from large/verifier)",
            ),
            "vision": ModelSpec(
                tier="vision",
                model_id=os.getenv(
                    "NEUROROUTE_MODEL_VISION",
                    "qwen/qwen3.8-27b",
                ),
                display_name="Qwen3.8 27B Vision",
                provider="Groq LPU",
                input_cost_per_1m=0.80,
                output_cost_per_1m=4.00,
                avg_tps=260,
                context_window=131072,
                capabilities=("vision", "ocr", "diagram_analysis"),
                fallback_ids=(
                    "qwen/qwen3.8-27b",
                    "openai/gpt-oss-20b",
                ),
                pricing_note="Groq preview rate",
            ),
            "audio": ModelSpec(
                tier="audio",
                model_id=os.getenv("NEUROROUTE_MODEL_AUDIO", "whisper-large-v3-turbo"),
                display_name="Whisper Large V3 Turbo",
                provider="Groq LPU",
                input_cost_per_1m=0.0,
                output_cost_per_1m=0.0,
                avg_tps=0,
                context_window=0,
                capabilities=("speech_to_text", "multilingual_audio"),
                fallback_ids=("whisper-large-v3",),
                audio_cost_per_hour=0.04,
                pricing_note="Groq published developer rate",
            ),
        }

    @property
    def is_live(self) -> bool:
        return bool(self.groq_api_key) and not self.force_simulation

    def set_runtime_key(self, api_key: str, force_simulation: Optional[bool] = None) -> None:
        self.groq_api_key = api_key.strip()
        if force_simulation is not None:
            self.force_simulation = force_simulation

    def estimate_cost_usd(
        self,
        tier: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        audio_seconds: float = 0.0,
        model_id: Optional[str] = None,
    ) -> float:
        spec = self.models[tier]
        if model_id and model_id != spec.model_id:
            for candidate in self.models.values():
                if candidate.model_id == model_id:
                    spec = candidate
                    break
        if tier == "audio":
            return round((audio_seconds / 3600.0) * spec.audio_cost_per_hour, 6)
        cost = (
            (prompt_tokens / 1_000_000.0) * spec.input_cost_per_1m
            + (completion_tokens / 1_000_000.0) * spec.output_cost_per_1m
        )
        return round(cost, 6)

    def model_registry_summary(self) -> List[Dict]:
        return [
            {
                "tier": spec.tier,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "provider": spec.provider,
                "input_cost_per_1m": spec.input_cost_per_1m,
                "output_cost_per_1m": spec.output_cost_per_1m,
                "audio_cost_per_hour": spec.audio_cost_per_hour,
                "avg_tps": spec.avg_tps,
                "context_window": spec.context_window,
                "capabilities": list(spec.capabilities),
                "pricing_note": spec.pricing_note,
            }
            for spec in self.models.values()
        ]


settings = Settings()
