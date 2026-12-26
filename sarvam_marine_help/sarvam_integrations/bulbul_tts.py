from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from sarvam_integrations.config import INCOIS_TO_SARVAM_LANG, SarvamSettings

logger = logging.getLogger(__name__)

CODEC_CONTENT_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "linear16": "audio/pcm",
    "mulaw": "audio/mulaw",
    "alaw": "audio/alaw",
}

OPUS_ALLOWED_SAMPLE_RATES = (8000, 16000, 24000, 48000)
STREAM_ALLOWED_SAMPLE_RATES = (8000, 16000, 22050, 24000)


@dataclass(frozen=True)
class TtsSynthesisResult:
    audio_bytes: bytes
    content_type: str
    codec: str
    sample_rate: int
    model: str
    language_code: str
    speaker: str | None
    latency_ms: float
    cache_hit: bool = False


def normalize_language_code(lang: str) -> str:
    cleaned = lang.strip()
    if cleaned in INCOIS_TO_SARVAM_LANG.values():
        return cleaned
    lower = cleaned.lower()
    if lower in INCOIS_TO_SARVAM_LANG:
        return INCOIS_TO_SARVAM_LANG[lower]
    if "-" in lower:
        prefix = lower.split("-", 1)[0]
        if prefix in INCOIS_TO_SARVAM_LANG:
            return INCOIS_TO_SARVAM_LANG[prefix]
    return "en-IN"


def validate_codec_and_sample_rate(
    codec: str,
    sample_rate: int,
    streaming: bool = False,
) -> tuple[str, int]:
    """Enforce Bulbul v4 Flash sample-rate rules (e.g. opus rejects 22050 Hz; stream caps at 24 kHz)."""
    c = codec.lower()
    sr = int(sample_rate)
    if streaming and sr not in STREAM_ALLOWED_SAMPLE_RATES:
        sr = 16000
    if c == "opus" and sr not in OPUS_ALLOWED_SAMPLE_RATES:
        sr = 16000
    if streaming and c == "opus" and sr > 24000:
        sr = 16000
    return c, sr


def build_deterministic_safety_script(
    compact_forecast: dict[str, Any],
    language_code: str = "od-IN",
) -> str:
    """
    Renders a short, 100% deterministic spoken sea-safety briefing straight from
    marine_engine.py outputs so life-safety numbers are never hallucinated.
    """
    harbour = compact_forecast["harbour_name"].split("(")[0].strip()
    status = compact_forecast["safety_status"]
    wave = compact_forecast["wave_height_m"]
    wind = compact_forecast["wind_speed_kmh"]
    ban = compact_forecast.get("active_ban_notice")

    if language_code == "od-IN":
        verdict_od = {
            "SAFE": "ସମୁଦ୍ର ବର୍ତ୍ତମାନ ନିରାପଦ ଅଛି।",
            "CAUTION": "ସତର୍କତା! ଛୋଟ ଡଙ୍ଗା ପାଇଁ ସମୁଦ୍ର ଟିକେ ଅଶାନ୍ତ ଅଛି।",
            "UNSAFE_SMALL_VESSELS": "ସତର୍କ ସୂଚନା! ଛୋଟ ଡଙ୍ଗା ସମୁଦ୍ରକୁ ନ ଯିବାକୁ ପରାମର୍ଶ ଦିଆଯାଉଛି।",
            "NO_VENTURE": "ବିପଦ ସୂଚନା! ଆଜି ସମୁଦ୍ରକୁ ଆଦୌ ଯାଆନ୍ତୁ ନାହିଁ।",
        }.get(status, "ସତର୍କତା ଅବଲମ୍ବନ କରନ୍ତୁ।")
        parts = [
            f"{harbour} ଉପକୂଳ ସୂଚନା। {verdict_od}",
            f"ବର୍ତ୍ତମାନ ଲହରୀ ଉଚ୍ଚତା {wave} ମିଟର ଏବଂ ପବନ ଘଣ୍ଟାକୁ {wind} କିଲୋମିଟର ବେଗରେ ବହୁଛି।",
        ]
        if ban:
            parts.append("ଗହିରମଥା ଓ ଦେବୀ ମୁହାଣ ନିକଟରେ କଇଁଛ ପ୍ରଜନନ କଟକଣା ଚାଲୁଅଛି।")
        return " ".join(parts)

    if language_code == "hi-IN":
        verdict_hi = {
            "SAFE": "समुद्र अभी सुरक्षित है।",
            "CAUTION": "सावधानी! छोटी नावों के लिए समुद्र थोड़ा अशांत है।",
            "UNSAFE_SMALL_VESSELS": "चेतावनी! छोटी नावों को समुद्र में न जाने की सलाह दी जाती है।",
            "NO_VENTURE": "खतरा! आज समुद्र में बिल्कुल न जाएं।",
        }.get(status, "सावधानी बरतें।")
        parts = [
            f"{harbour} तट की सूचना। {verdict_hi}",
            f"लहरों की ऊंचाई {wave} मीटर और हवा की रफ्तार {wind} किलोमीटर प्रति घंटा है।",
        ]
        if ban:
            parts.append("गहिरमाथा और देवी मुहाने के पास कछुआ संरक्षण प्रतिबंध लागू है।")
        return " ".join(parts)

    verdict_en = {
        "SAFE": "Sea conditions are currently safe.",
        "CAUTION": "Caution: moderate rough seas for small boats.",
        "UNSAFE_SMALL_VESSELS": "Alert: unsafe for small fishing boats to venture out.",
        "NO_VENTURE": "Danger: do not venture into the sea today.",
    }.get(status, "Exercise caution at sea.")
    parts = [
        f"{harbour} marine update. {verdict_en}",
        f"Waves are {wave} meters with winds at {wind} kilometers per hour.",
    ]
    if ban:
        parts.append("Note: the Olive Ridley turtle nesting ban is active near Gahirmatha and Devi mouth.")
    return " ".join(parts)


class BulbulTtsClient:
    """
    Async client for Sarvam Bulbul v4 Flash (`bulbul:v4-flash`) covering both:
      - REST API (`POST /text-to-speech`, <= 2,500 chars, cached by change_hash)
      - HTTP Streaming (`POST /text-to-speech/stream`, <= 3,500 chars, low time-to-first-byte)
    """

    def __init__(
        self,
        settings: SarvamSettings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._injected_client = http_client
        # In-memory audio cache keyed by (cache_key, language_code, codec, sample_rate)
        self._cache: dict[tuple[str, str, str, int], TtsSynthesisResult] = {}

    def _headers(self) -> dict[str, str]:
        if not self._settings.sarvam_api_key:
            raise ValueError("SARVAM_API_KEY is not configured in environment.")
        return {
            "api-subscription-key": self._settings.sarvam_api_key,
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        text: str,
        language_code: str,
        codec: str,
        sample_rate: int,
        speaker: str | None,
        streaming: bool,
    ) -> dict[str, Any]:
        max_chars = 3500 if streaming else 2500
        payload: dict[str, Any] = {
            "text": text.strip()[:max_chars],
            "language_code": language_code,
            "model": self._settings.sarvam_tts_model,
            "pace": self._settings.sarvam_tts_pace,
            "pitch": self._settings.sarvam_tts_pitch,
            "loudness": self._settings.sarvam_tts_loudness,
            "temperature": self._settings.sarvam_tts_temperature,
            "speech_sample_rate": sample_rate,
            "output_audio_codec": codec,
            "enable_preprocessing": True,
        }
        chosen_speaker = speaker if speaker is not None else self._settings.speaker_for_language(language_code)
        if chosen_speaker:
            payload["speaker"] = chosen_speaker
        if self._settings.sarvam_tts_dict_id:
            payload["dict_id"] = self._settings.sarvam_tts_dict_id
        return payload

    async def synthesize_rest(
        self,
        text: str,
        language_code: str = "od-IN",
        codec: str | None = None,
        sample_rate: int | None = None,
        speaker: str | None = None,
        cache_key: str | None = None,
    ) -> TtsSynthesisResult:
        lang = normalize_language_code(language_code)
        c, sr = validate_codec_and_sample_rate(
            codec or self._settings.sarvam_tts_codec,
            sample_rate or self._settings.sarvam_tts_sample_rate,
            streaming=False,
        )

        if cache_key:
            cached = self._cache.get((cache_key, lang, c, sr))
            if cached is not None:
                return TtsSynthesisResult(
                    audio_bytes=cached.audio_bytes,
                    content_type=cached.content_type,
                    codec=cached.codec,
                    sample_rate=cached.sample_rate,
                    model=cached.model,
                    language_code=cached.language_code,
                    speaker=cached.speaker,
                    latency_ms=0.0,
                    cache_hit=True,
                )

        payload = self._build_payload(text, lang, c, sr, speaker, streaming=False)
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/text-to-speech"

        t0 = time.perf_counter()
        if self._injected_client is not None:
            resp = await self._post_with_speaker_fallback(self._injected_client, url, payload)
        else:
            async with httpx.AsyncClient(timeout=self._settings.sarvam_timeout_seconds) as client:
                resp = await self._post_with_speaker_fallback(client, url, payload)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        data = resp.json()
        audios = data.get("audios") or []
        if not audios:
            raise RuntimeError(f"Sarvam Bulbul returned no audio payload: {data}")

        audio_bytes = base64.b64decode(audios[0])
        result = TtsSynthesisResult(
            audio_bytes=audio_bytes,
            content_type=CODEC_CONTENT_TYPES.get(c, "audio/mpeg"),
            codec=c,
            sample_rate=sr,
            model=self._settings.sarvam_tts_model,
            language_code=lang,
            speaker=payload.get("speaker"),
            latency_ms=latency_ms,
            cache_hit=False,
        )
        if cache_key:
            self._cache[(cache_key, lang, c, sr)] = result
        return result

    async def _post_with_speaker_fallback(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
    ) -> httpx.Response:
        resp = await client.post(url, headers=self._headers(), json=payload)
        # If a custom v4 persona speaker ID is rejected with 400, retry once with model default speaker
        if resp.status_code == 400 and "speaker" in payload:
            logger.warning(
                "Sarvam Bulbul rejected speaker=%s (400: %s); retrying with default v4 speaker.",
                payload["speaker"],
                resp.text[:200],
            )
            payload.pop("speaker", None)
            resp = await client.post(url, headers=self._headers(), json=payload)
        resp.raise_for_status()
        return resp

    async def stream_audio(
        self,
        text: str,
        language_code: str = "od-IN",
        codec: str | None = None,
        sample_rate: int | None = None,
        speaker: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Yields raw audio bytes from POST /text-to-speech/stream for immediate browser playback."""
        lang = normalize_language_code(language_code)
        c, sr = validate_codec_and_sample_rate(
            codec or self._settings.sarvam_tts_codec,
            sample_rate or self._settings.sarvam_tts_sample_rate,
            streaming=True,
        )
        payload = self._build_payload(text, lang, c, sr, speaker, streaming=True)
        url = f"{self._settings.sarvam_base_url.rstrip('/')}/text-to-speech/stream"

        if self._injected_client is not None:
            async with self._injected_client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk
            return

        async with httpx.AsyncClient(timeout=self._settings.sarvam_timeout_seconds) as client:
            async with client.stream("POST", url, headers=self._headers(), json=payload) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk
