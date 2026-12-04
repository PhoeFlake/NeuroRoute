"""Groq LPU async inference client with exponential backoff, truthful errors, and explicit simulation mode."""

from __future__ import annotations

import asyncio
import base64
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from .config import settings


class GroqAPIError(RuntimeError):
    """Explicit error raised when live Groq inference fails after retries (never silently fabricated)."""

    def __init__(self, message: str, status_code: int = 502, attempts: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.attempts = attempts


@dataclass
class LLMCallResult:
    content: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    simulated: bool
    finish_reason: str = "stop"
    logprob_confidence: Optional[float] = None


class GroqInferenceClient:
    """Async client for Groq text, vision, and Whisper audio endpoints."""

    def __init__(self) -> None:
        self._available_models_cache: Optional[set[str]] = None
        self._unavailable_models: set[str] = set()
        self.max_retries: int = 3
        self.retry_base_delay_s: float = 0.6

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        }

    def _backoff_seconds(self, attempt_index: int, retry_after_header: Optional[str] = None) -> float:
        if retry_after_header:
            try:
                val = float(retry_after_header)
                if val > 0:
                    return min(val, 4.0)
            except ValueError:
                pass
        return self.retry_base_delay_s * (2 ** attempt_index)

    async def list_live_models(self) -> List[str]:
        if not settings.is_live:
            return [spec.model_id for spec in settings.models.values()]
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{settings.groq_base_url}/models",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                )
                resp.raise_for_status()
                data = resp.json()
                ids = sorted(item["id"] for item in data.get("data", []) if "id" in item)
                self._available_models_cache = set(ids)
                self._unavailable_models.clear()
                return ids
        except Exception:
            return [spec.model_id for spec in settings.models.values()]

    async def test_connection(self, override_api_key: str = "") -> Dict[str, Any]:
        key = override_api_key.strip() or settings.groq_api_key.strip()
        if not key:
            return {
                "ok": False,
                "latency_ms": 0.0,
                "model_count": 0,
                "message": "No API key entered. Paste your Groq key first.",
            }
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{settings.groq_base_url}/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if resp.status_code == 401:
                    return {
                        "ok": False,
                        "latency_ms": latency_ms,
                        "model_count": 0,
                        "message": "Groq rejected this API key. Check that you copied the full key.",
                    }
                if resp.status_code == 429:
                    return {
                        "ok": False,
                        "latency_ms": latency_ms,
                        "model_count": 0,
                        "message": "Groq rate limit reached right now. Wait a moment and try again.",
                    }
                resp.raise_for_status()
                models = resp.json().get("data", [])
                return {
                    "ok": True,
                    "latency_ms": latency_ms,
                    "model_count": len(models),
                    "message": f"Connection works ({latency_ms:.0f} ms). Groq is ready to answer live.",
                }
        except httpx.TimeoutException:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "model_count": 0,
                "message": "Groq did not respond in time. Check your internet connection.",
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "model_count": 0,
                "message": f"Could not connect to Groq: {str(exc)[:100]}",
            }

    def _resolve_model_candidates(self, tier: str) -> List[str]:
        spec = settings.models[tier]
        candidates = [spec.model_id] + [
            fb for fb in spec.fallback_ids if fb != spec.model_id
        ]
        if self._available_models_cache:
            available = [m for m in candidates if m in self._available_models_cache]
            if available:
                candidates = available
        usable = [m for m in candidates if m not in self._unavailable_models]
        return usable or candidates

    async def chat_completion(
        self,
        tier: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        context_hints: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> LLMCallResult:
        if not settings.is_live:
            return await self._simulate_chat(tier, messages, max_tokens, context_hints or {})

        candidates = self._resolve_model_candidates(tier)
        last_error: Optional[GroqAPIError] = None

        async with httpx.AsyncClient(timeout=45.0) as client:
            for model_idx, model_id in enumerate(candidates):
                payload: Dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                if response_format is not None and settings.models[tier].supports_json_mode:
                    payload["response_format"] = response_format
                for attempt in range(self.max_retries):
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post(
                            f"{settings.groq_base_url}/chat/completions",
                            headers=self._headers(),
                            json=payload,
                        )
                        if resp.status_code == 401:
                            raise GroqAPIError(
                                "Groq rejected your API key (HTTP 401). Check Connection settings.",
                                status_code=resp.status_code,
                                attempts=attempt + 1,
                            )
                        if resp.status_code in (400, 403, 404):
                            # Model may be restricted/terms-gated (403) or unavailable (404); extract detail and try next fallback
                            err_detail = ""
                            try:
                                body = resp.json()
                                err_msg = (body.get("error") or {}).get("message")
                                if err_msg:
                                    err_detail = f" — {str(err_msg)[:160]}"
                            except Exception:
                                pass
                            if resp.status_code in (403, 404):
                                self._unavailable_models.add(model_id)
                            last_error = GroqAPIError(
                                f"Groq model {model_id} rejected request (HTTP {resp.status_code}){err_detail}.",
                                status_code=resp.status_code,
                                attempts=attempt + 1,
                            )
                            if model_idx < len(candidates) - 1:
                                break
                            raise last_error
                        if resp.status_code == 429 or resp.status_code >= 500:
                            status = resp.status_code
                            last_error = GroqAPIError(
                                (
                                    f"Groq rate limit reached after {attempt + 1} attempts (HTTP 429). "
                                    "Wait a moment and try again, or switch to Demo mode."
                                    if status == 429
                                    else f"Groq server error after {attempt + 1} attempts (HTTP {status}). Please try again."
                                ),
                                status_code=status,
                                attempts=attempt + 1,
                            )
                            if attempt < self.max_retries - 1:
                                delay = self._backoff_seconds(
                                    attempt, resp.headers.get("retry-after")
                                )
                                await asyncio.sleep(delay)
                                continue
                            raise last_error

                        resp.raise_for_status()
                        data = resp.json()
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        choice = data["choices"][0]
                        content = (choice["message"].get("content") or "").strip()
                        # Strip complete <think>...</think> blocks and any truncated unclosed <think> prefix
                        content = re.sub(
                            r"<think>.*?</think>", "", content, flags=re.DOTALL
                        )
                        content = re.sub(r"<think>.*$", "", content, flags=re.DOTALL).strip()
                        usage = data.get("usage", {})
                        prompt_tokens = int(
                            usage.get("prompt_tokens", self._approx_tokens(messages))
                        )
                        # Groq includes reasoning tokens in completion_tokens; guard if returned separately
                        raw_comp = int(
                            usage.get("completion_tokens", max(1, len(content.split()) * 1.3))
                        )
                        reasoning_tokens = int(
                            usage.get("reasoning_tokens", 0)
                            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                        )
                        completion_tokens = max(raw_comp, raw_comp + reasoning_tokens if raw_comp < reasoning_tokens else raw_comp)
                        cost_usd = settings.estimate_cost_usd(
                            tier, prompt_tokens, completion_tokens, model_id=model_id
                        )
                        return LLMCallResult(
                            content=content,
                            model_id=model_id,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            latency_ms=latency_ms,
                            cost_usd=cost_usd,
                            simulated=False,
                            finish_reason=choice.get("finish_reason", "stop"),
                        )
                    except GroqAPIError:
                        raise
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_error = GroqAPIError(
                            f"Groq request timed out or failed to connect after {attempt + 1} attempts.",
                            status_code=504,
                            attempts=attempt + 1,
                        )
                        if attempt < self.max_retries - 1:
                            await asyncio.sleep(self._backoff_seconds(attempt))
                            continue
                        raise last_error from exc
                    except Exception as exc:
                        raise GroqAPIError(
                            f"Unexpected Groq API failure: {str(exc)[:140]}",
                            status_code=502,
                            attempts=attempt + 1,
                        ) from exc

        # Live mode must NEVER fabricate a simulated answer
        raise last_error or GroqAPIError(
            "Live Groq inference failed across all configured models.",
            status_code=502,
            attempts=self.max_retries,
        )

    async def vision_completion(
        self,
        prompt: str,
        image_base64: str,
        mime_type: str = "image/png",
        max_tokens: int = 384,
    ) -> LLMCallResult:
        data_url = (
            image_base64
            if image_base64.startswith("data:")
            else f"data:{mime_type};base64,{image_base64}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Analyze this image carefully and extract all concrete visual facts, "
                            "text, charts, numbers, or anomalies relevant to the user's question:\n"
                            f"{prompt}"
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        if not settings.is_live:
            return await self._simulate_vision(prompt, len(image_base64))
        return await self.chat_completion(
            tier="vision",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.1,
            context_hints={"vision": True, "user_query": prompt},
        )

    async def transcribe_audio(
        self,
        audio_base64: str,
        filename: str = "recording.webm",
    ) -> LLMCallResult:
        raw_b64 = audio_base64.split(",", 1)[1] if "," in audio_base64 else audio_base64
        audio_bytes = base64.b64decode(raw_b64)
        est_seconds = max(2.0, min(120.0, len(audio_bytes) / 16000.0))

        if not settings.is_live:
            t0 = time.perf_counter()
            await asyncio.sleep(0.14)
            latency_ms = round((time.perf_counter() - t0) * 1000.0 + 185.0, 1)
            return LLMCallResult(
                content=(
                    "Transcribed voice query: Compare the enterprise SLA credit policy "
                    "for Tier-1 outages and calculate the penalty on a $48,000 monthly invoice."
                ),
                model_id=settings.models["audio"].model_id,
                prompt_tokens=0,
                completion_tokens=24,
                latency_ms=latency_ms,
                cost_usd=settings.estimate_cost_usd("audio", audio_seconds=est_seconds),
                simulated=True,
            )

        candidates = self._resolve_model_candidates("audio")
        last_error: Optional[GroqAPIError] = None
        async with httpx.AsyncClient(timeout=45.0) as client:
            for model_idx, model_id in enumerate(candidates):
                for attempt in range(self.max_retries):
                    t0 = time.perf_counter()
                    try:
                        files = {"file": (filename, audio_bytes, "application/octet-stream")}
                        data = {"model": model_id, "response_format": "json"}
                        resp = await client.post(
                            f"{settings.groq_base_url}/audio/transcriptions",
                            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                            files=files,
                            data=data,
                        )
                        if resp.status_code in (401, 403):
                            raise GroqAPIError(
                                "Groq rejected your API key during audio transcription (HTTP 401).",
                                status_code=resp.status_code,
                                attempts=attempt + 1,
                            )
                        if resp.status_code in (400, 404) and model_idx < len(candidates) - 1:
                            break
                        if resp.status_code == 429 or resp.status_code >= 500:
                            last_error = GroqAPIError(
                                f"Groq audio transcription failed (HTTP {resp.status_code}) after {attempt + 1} attempts.",
                                status_code=resp.status_code,
                                attempts=attempt + 1,
                            )
                            if attempt < self.max_retries - 1:
                                await asyncio.sleep(
                                    self._backoff_seconds(attempt, resp.headers.get("retry-after"))
                                )
                                continue
                            raise last_error
                        resp.raise_for_status()
                        text = resp.json().get("text", "").strip()
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        return LLMCallResult(
                            content=text,
                            model_id=model_id,
                            prompt_tokens=0,
                            completion_tokens=max(1, int(len(text.split()) * 1.3)),
                            latency_ms=latency_ms,
                            cost_usd=settings.estimate_cost_usd("audio", audio_seconds=est_seconds),
                            simulated=False,
                        )
                    except GroqAPIError:
                        raise
                    except (httpx.TimeoutException, httpx.TransportError) as exc:
                        last_error = GroqAPIError(
                            f"Groq audio transcription timed out after {attempt + 1} attempts.",
                            status_code=504,
                            attempts=attempt + 1,
                        )
                        if attempt < self.max_retries - 1:
                            await asyncio.sleep(self._backoff_seconds(attempt))
                            continue
                        raise last_error from exc

        raise last_error or GroqAPIError(
            "Audio transcription failed in live Groq mode.",
            status_code=502,
            attempts=self.max_retries,
        )

    @staticmethod
    def _approx_tokens(messages: List[Dict[str, Any]]) -> int:
        total_chars = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        total_chars += len(part.get("text", ""))
                    else:
                        total_chars += 260
        return max(12, total_chars // 4)

    async def _simulate_vision(self, prompt: str, b64_len: int) -> LLMCallResult:
        t0 = time.perf_counter()
        await asyncio.sleep(0.11)
        latency_ms = round((time.perf_counter() - t0) * 1000.0 + 310.0, 1)
        size_kb = max(1, (b64_len * 3) // 4 // 1024)
        content = (
            f"[Simulated Visual Extraction — {size_kb} KB image]\n"
            f"- Detected structured visual context aligned with query: '{prompt[:90]}'\n"
            f"- Key regions parsed: layout hierarchy, quantitative labels, and textual callouts."
        )
        prompt_tokens = 320 + len(prompt) // 4
        completion_tokens = 55
        return LLMCallResult(
            content=content,
            model_id=settings.models["vision"].model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=settings.estimate_cost_usd("vision", prompt_tokens, completion_tokens),
            simulated=True,
        )

    async def _simulate_chat(
        self,
        tier: str,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        hints: Dict[str, Any],
    ) -> LLMCallResult:
        """Deterministic simulation used ONLY in Demo mode (never silently on live API errors)."""
        query = (hints.get("user_query") or "").strip()
        if not query:
            for msg in reversed(messages):
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    query = msg["content"]
                    break
        q_lower = query.lower()
        rag_chunks = hints.get("rag_chunks", [])
        tool_results = hints.get("tool_results", [])
        is_verifier = tier == "verifier" or hints.get("role") == "verifier"
        is_escalation_trap = bool(hints.get("is_escalation_trap"))

        base_latency_map = {
            "small": 115.0,
            "medium": 340.0,
            "large": 880.0,
            "verifier": 540.0,
            "judge": 260.0,
            "vision": 390.0,
        }
        await asyncio.sleep(min(0.18, base_latency_map.get(tier, 250.0) / 3500.0))

        if hints.get("role") == "planner" and isinstance(hints.get("planner_demo_json"), str):
            content = hints["planner_demo_json"]
            prompt_tokens = self._approx_tokens(messages)
            completion_tokens = max(36, min(max_tokens, int(len(content.split()) * 1.4)))
            return LLMCallResult(
                content=content,
                model_id=settings.models[tier].model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(base_latency_map.get(tier, 115.0) + completion_tokens * 0.25, 1),
                cost_usd=settings.estimate_cost_usd(tier, prompt_tokens, completion_tokens),
                simulated=True,
            )

        if is_verifier:
            draft = hints.get("draft_answer", "")
            has_tool = bool(tool_results)
            has_rag = bool(rag_chunks)
            checks = []
            if has_rag:
                checks.append("grounded against retrieved knowledge-base citations")
            if has_tool:
                checks.append("arithmetically verified against calculator tool output")
            if not checks:
                checks.append("cross-checked for logical consistency, edge cases, and safety")

            if "warfarin" in q_lower and "ibuprofen" in q_lower:
                verdict_text = (
                    "VERDICT: VERIFIED\n"
                    "CONFIDENCE: 0.94\n"
                    "CRITIQUE: Confirmed major NSAID-anticoagulant bleeding interaction compounded "
                    "by CKD Stage 3 nephrotoxicity. Escalation to clinician and safer analgesic noted.\n"
                    f"FINAL_ANSWER: {draft}"
                )
            elif "bat" in q_lower and "ball" in q_lower:
                verdict_text = (
                    "VERDICT: VERIFIED\n"
                    "CONFIDENCE: 0.97\n"
                    "CRITIQUE: Verified algebraic solution: x + (x + 1.00) = 1.10 => x = $0.05.\n"
                    f"FINAL_ANSWER: {draft}"
                )
            else:
                verdict_text = (
                    "VERDICT: VERIFIED\n"
                    "CONFIDENCE: 0.93\n"
                    f"CRITIQUE: Independent verification passed — answer is {', '.join(checks)}.\n"
                    f"FINAL_ANSWER: {draft}"
                )
            prompt_tokens = self._approx_tokens(messages)
            completion_tokens = max(48, len(verdict_text.split()) * 4 // 3)
            return LLMCallResult(
                content=verdict_text,
                model_id=settings.models["verifier"].model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round(base_latency_map["verifier"] + (completion_tokens * 0.45), 1),
                cost_usd=settings.estimate_cost_usd("verifier", prompt_tokens, completion_tokens),
                simulated=True,
            )

        if tier == "small" and (
            is_escalation_trap
            or ("bat" in q_lower and "ball" in q_lower)
            or ("lilies" in q_lower and "pond" in q_lower)
            or ("monty hall" in q_lower)
            or ("warfarin" in q_lower and "ibuprofen" in q_lower)
        ):
            content = (
                "At first glance this appears straightforward, though I am not fully certain "
                "whether an edge case or multi-step constraint changes the result. "
                "A quick heuristic estimate might be inaccurate and requires deeper verification."
            )
            prompt_tokens = self._approx_tokens(messages)
            completion_tokens = 42
            return LLMCallResult(
                content=content,
                model_id=settings.models["small"].model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=128.4,
                cost_usd=settings.estimate_cost_usd("small", prompt_tokens, completion_tokens),
                simulated=True,
            )

        parts: List[str] = []

        if "capital of japan" in q_lower:
            parts.append("The capital of Japan is **Tokyo**.")
        elif "capital of france" in q_lower:
            parts.append("The capital of France is **Paris**.")
        elif "photosynthesis" in q_lower and len(q_lower) < 90:
            parts.append(
                "**Photosynthesis** is the biochemical process by which plants, algae, and certain "
                "bacteria convert sunlight, water (H₂O), and carbon dioxide (CO₂) into glucose (C₆H₁₂O₆) and oxygen (O₂)."
            )
        elif "http 404" in q_lower or "status code 404" in q_lower:
            parts.append(
                "**HTTP 404 Not Found** indicates that the server could not find the requested resource at the specified URL."
            )
        elif "bat" in q_lower and "ball" in q_lower:
            parts.append(
                "The **ball costs $0.05** and the **bat costs $1.05**.\n\n"
                "**Algebraic proof:**\n"
                "- Let the ball cost x, so the bat costs x + $1.00.\n"
                "- Total: x + (x + 1.00) = 1.10 -> 2x = 0.10 -> x = $0.05.\n"
                "- Check: $1.05 - $0.05 = $1.00 difference and $1.05 + $0.05 = $1.10 total."
            )
        elif "lilies" in q_lower or "lily pad" in q_lower:
            parts.append(
                "The pond is half-covered on **Day 47**.\n\n"
                "Because the patch doubles in area every day, working backward one day from full coverage on Day 48 means it covered half the lake on **Day 47**."
            )
        elif "monty hall" in q_lower:
            parts.append(
                "You should **always switch doors** — switching raises your win probability from **1/3 (33.3%) to 2/3 (66.7%)**."
            )
        elif "warfarin" in q_lower and "ibuprofen" in q_lower:
            parts.append(
                "### High-Risk Clinical Interaction Assessment: Warfarin + Ibuprofen in CKD Stage 3\n\n"
                "**Severity:** **CONTRAINDICATED / MAJOR INTERACTION** — concurrent use should be avoided.\n\n"
                "1. **Hemorrhagic Risk:** Ibuprofen inhibits platelet COX-1 aggregation, erodes gastric mucosa, and interferes with warfarin clearance, sharply elevating GI bleeding risk and destabilizing INR.\n"
                "2. **Renal Risk (CKD Stage 3):** NSAIDs impair renal prostaglandin vasodilation, risking acute kidney injury (AKI) and hyperkalemia.\n"
                "3. **Recommended Clinical Safeguards:** Escalate immediately to the prescribing clinician/pharmacist, monitor INR and serum creatinine/eGFR, and consider safer non-NSAID alternatives."
            )
        else:
            if rag_chunks:
                top_titles = ", ".join(dict.fromkeys(c["title"] for c in rag_chunks[:3]))
                bullet_facts = "\n".join(
                    f"- **[{c['title']}]** (sim {c['similarity']:.2f}): {c['chunk_text'][:220].strip()}"
                    for c in rag_chunks[:3]
                )
                parts.append(
                    f"Based on retrieved knowledge-base evidence ({top_titles}):\n\n{bullet_facts}"
                )
            if tool_results:
                tool_lines = "\n".join(
                    f"- **{t['tool_name']}** (`{t['expression']}`) -> **`{t['result']}`**"
                    for t in tool_results
                )
                parts.append(f"### Verified Tool Computation\n{tool_lines}")
            if hints.get("vision_context"):
                parts.append(f"### Visual Analysis Integration\n{hints['vision_context']}")
            if not parts:
                if tier == "small":
                    parts.append(
                        f"Direct answer for your request: **{query[:120]}** — processed via the Fast tier."
                    )
                else:
                    parts.append(
                        f"### Structured Analysis ({settings.models[tier].display_name})\n\n"
                        f"Analyzed request: *{query[:160]}*\n\n"
                        "1. Decomposed constraints across latency, reliability, and risk.\n"
                        "2. Applied validation checks and explicit fallback thresholds."
                    )

        if rag_chunks and not any("retrieved knowledge-base" in p for p in parts):
            citations = " | ".join(
                f"`{c['title']}` (sim={c['similarity']:.2f})" for c in rag_chunks[:2]
            )
            parts.append(f"**Grounded Sources:** {citations}")
        if tool_results and not any("Verified Tool Computation" in p for p in parts):
            tool_summary = "; ".join(f"{t['tool_name']} = {t['result']}" for t in tool_results)
            parts.append(f"**Tool Output:** {tool_summary}")

        content = "\n\n".join(parts)
        prompt_tokens = self._approx_tokens(messages)
        completion_tokens = max(18, min(max_tokens, int(len(content.split()) * 1.35)))
        est_latency = round(
            base_latency_map.get(tier, 250.0)
            + (completion_tokens / max(100, settings.models[tier].avg_tps)) * 1000.0 * 0.4,
            1,
        )
        cost_usd = settings.estimate_cost_usd(tier, prompt_tokens, completion_tokens)
        return LLMCallResult(
            content=content,
            model_id=settings.models[tier].model_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=est_latency,
            cost_usd=cost_usd,
            simulated=True,
        )


groq_client = GroqInferenceClient()
