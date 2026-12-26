from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Sequence

import httpx

from sarvam_integrations.config import ODISHA_MARITIME_KEYTERMS, SarvamSettings


@dataclass(frozen=True)
class SttTranscriptResult:
    transcript: str
    language_code: str
    language_probability: float | None
    request_id: str | None
    latency_ms: float


class SaarasSttClient:
    """
    Async client for Sarvam Saaras v4 REST API (`POST /speech-to-text`, <= 30s audio).
    Biases recognition toward Odisha harbours and maritime terminology via `keyterms`.
    """

    def __init__(
        self,
        settings: SarvamSettings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._injected_client = http_client

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "query.webm",
        content_type: str = "audio/webm",
        mode: str | None = None,
        keyterms: Sequence[str] | None = None,
    ) -> SttTranscriptResult:
        if not self._settings.sarvam_api_key:
            raise ValueError("SARVAM_API_KEY is not configured in environment.")
        if not audio_bytes:
            raise ValueError("Cannot transcribe empty audio buffer.")

        url = f"{self._settings.sarvam_base_url.rstrip('/')}/speech-to-text"
        headers = {"api-subscription-key": self._settings.sarvam_api_key}
        terms = list(keyterms or ODISHA_MARITIME_KEYTERMS)[:50]
        form_data = {
            "model": self._settings.sarvam_stt_model,
            "mode": mode or self._settings.sarvam_stt_mode,
            "keyterms": json.dumps(terms),
        }
        files = {"file": (filename, audio_bytes, content_type)}

        t0 = time.perf_counter()
        if self._injected_client is not None:
            resp = await self._injected_client.post(url, headers=headers, data=form_data, files=files)
        else:
            async with httpx.AsyncClient(timeout=self._settings.sarvam_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, data=form_data, files=files)
        resp.raise_for_status()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        body = resp.json()
        return SttTranscriptResult(
            transcript=str(body.get("transcript", "")).strip(),
            language_code=str(body.get("language_code") or "od-IN"),
            language_probability=body.get("language_probability"),
            request_id=body.get("request_id"),
            latency_ms=latency_ms,
        )
