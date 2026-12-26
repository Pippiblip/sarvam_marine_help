from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from sarvam_integrations.config import SarvamSettings

MARINE_SYSTEM_PROMPT = """You are Marine_bot, a calm, clear coastal safety assistant for Odisha fishermen, fishmongers, and Kadayars.
You will receive a user question and a GROUNDED_DATA JSON object pre-computed deterministically from INCOIS / Open-Meteo marine data and Odisha fisheries regulations.

Strict rules:
1. NEVER invent, alter, or downgrade any safety_status (SAFE, CAUTION, UNSAFE_SMALL_VESSELS, NO_VENTURE), wave height, wind speed, PFZ distance, or SOS ticket ID.
2. Reply in the requested response language: natural spoken Odia (in Odia script) for `od-IN`, Hindi (Devanagari) for `hi-IN`, or plain simple English for `en-IN`.
3. Keep the reply to 2 short spoken sentences (under 35 words) so Bulbul TTS finishes cleanly in a 15-second demo.
4. No markdown, no bullet points, no emojis—output pure spoken sentences only.
5. If an active turtle-nesting ban notice is present and relevant, mention it briefly.
"""


@dataclass(frozen=True)
class LlmReplyResult:
    reply_text: str
    model: str
    latency_ms: float


class SarvamLlmClient:
    """
    Async client for Sarvam-105B Conversations (`POST /v2/chat/completions`).
    Used strictly to narrate deterministic adapter JSON in natural Odia/Hindi/English.
    """

    def __init__(
        self,
        settings: SarvamSettings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._injected_client = http_client

    async def narrate_grounded_data(
        self,
        user_query: str,
        grounded_data: dict[str, Any],
        language_code: str = "od-IN",
    ) -> LlmReplyResult:
        if not self._settings.sarvam_api_key:
            raise ValueError("SARVAM_API_KEY is not configured in environment.")

        url = f"{self._settings.sarvam_base_url.rstrip('/')}/v2/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._settings.sarvam_api_key}",
            "api-subscription-key": self._settings.sarvam_api_key,
            "Content-Type": "application/json",
        }
        user_content = (
            f"Target spoken language_code: {language_code}\n"
            f"Caller question: {user_query}\n"
            f"GROUNDED_DATA:\n{json.dumps(grounded_data, ensure_ascii=False)}"
        )
        payload = {
            "model": self._settings.sarvam_llm_model,
            "messages": [
                {"role": "system", "content": MARINE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": self._settings.sarvam_llm_temperature,
            "max_tokens": self._settings.sarvam_llm_max_tokens,
            "n": 1,
        }

        t0 = time.perf_counter()
        if self._injected_client is not None:
            resp = await self._injected_client.post(url, headers=headers, json=payload)
        else:
            async with httpx.AsyncClient(timeout=self._settings.sarvam_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        data = resp.json()
        choices = data.get("choices") or []
        content = choices[0]["message"]["content"].strip() if choices else ""
        return LlmReplyResult(
            reply_text=content,
            model=self._settings.sarvam_llm_model,
            latency_ms=latency_ms,
        )
