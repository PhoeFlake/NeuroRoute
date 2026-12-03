"""Configuration and Groq model registry for NeuroRoute."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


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


class Settings:
    def __init__(self) -> None:
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_base_url: str = os.getenv(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        ).rstrip("/")
        self.force_simulation: bool = (
            os.getenv("NEUROROUTE_FORCE_SIMULATION", "false").lower() == "true"
        )
        self.db_path: Path = BASE_DIR / "data" / "neuroroute.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.models: Dict[str, ModelSpec] = {
            "small": ModelSpec(
                tier="small",
                model_id=os.getenv("NEUROROUTE_MODEL_SMALL", "llama-3.1-8b-instant"),
                display_name="Llama 3.1 8B Instant",
                provider="Groq LPU",
                input_cost_per_1m=0.05,
                output_cost_per_1m=0.08,
                avg_tps=560,
                context_window=131072,
                capabilities=("fast_qa", "classification", "summarization"),
                fallback_ids=("llama-3.1-8b-instant",),
            ),
            "medium": ModelSpec(
                tier="medium",
                model_id=os.getenv("NEUROROUTE_MODEL_MEDIUM", "llama-3.3-70b-versatile"),
                display_name="Llama 3.3 70B Versatile",
                provider="Groq LPU",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
                avg_tps=280,
                context_window=131072,
                capabilities=("rag_synthesis", "reasoning", "code", "tool_synthesis"),
                fallback_ids=("llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"),
            ),
            "large": ModelSpec(
                tier="large",
                model_id=os.getenv("NEUROROUTE_MODEL_LARGE", "openai/gpt-oss-120b"),
                display_name="GPT-OSS 120B Reasoning",
                provider="Groq LPU",
                input_cost_per_1m=0.33,
                output_cost_per_1m=0.71,
                avg_tps=210,
                context_window=131072,
                capabilities=("deep_reasoning", "high_risk", "complex_planning"),
                fallback_ids=("llama-3.3-70b-versatile", "qwen/qwen3-32b", "llama-3.1-8b-instant"),
            ),
            "verifier": ModelSpec(
                tier="verifier",
                model_id=os.getenv("NEUROROUTE_MODEL_VERIFIER", "llama-3.3-70b-versatile"),
                display_name="Cross-Model Verifier (70B)",
                provider="Groq LPU",
                input_cost_per_1m=0.59,
                output_cost_per_1m=0.79,
                avg_tps=280,
                context_window=131072,
                capabilities=("verification", "critique", "hallucination_check"),
                fallback_ids=("llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"),
            ),
            "vision": ModelSpec(
                tier="vision",
                model_id=os.getenv(
                    "NEUROROUTE_MODEL_VISION",
                    "meta-llama/llama-4-scout-17b-16e-instruct",
                ),
                display_name="Llama 4 Scout Vision",
                provider="Groq LPU",
                input_cost_per_1m=0.11,
                output_cost_per_1m=0.34,
                avg_tps=460,
                context_window=131072,
                capabilities=("vision", "ocr", "diagram_analysis"),
                fallback_ids=(
                    "meta-llama/llama-4-maverick-17b-128e-instruct",
                    "qwen/qwen3.8-27b",
                ),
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
    ) -> float:
        spec = self.models[tier]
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
            }
            for spec in self.models.values()
        ]


settings = Settings()
