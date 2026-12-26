from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from app.models.odisha_demo import EmergencyCategory, SosDistressRequestV1
from app.services.forecast_store import ForecastStoreProtocol
from app.services.odisha_store import OdishaDemoRepository
from sarvam_integrations.bulbul_tts import (
    BulbulTtsClient,
    build_deterministic_safety_script,
    normalize_language_code,
)
from sarvam_integrations.saaras_stt import SaarasSttClient
from sarvam_integrations.sarvam_llm import SarvamLlmClient

HARBOUR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "PARADIP": ("paradip", "paradeep", "nehru bangla", "ପାରାଦୀପ"),
    "PURI": ("puri", "pentakota", "ପୁରୀ"),
    "GOPALPUR": ("gopalpur", "aryapalli", "ଗୋପାଳପୁର"),
    "DHAMRA": ("dhamra", "ଧାମରା"),
    "BALASORE": ("balasore", "baleswar", "chandipur", "balramgadi", "ବାଲେଶ୍ୱର"),
}


def detect_intent_and_harbour(query_text: str, default_harbour: str = "PARADIP") -> tuple[str, str]:
    """Fast deterministic router (<1 ms) so voice turns don't waste an extra LLM round-trip."""
    q = query_text.lower()

    # Harbour extraction
    harbour = default_harbour
    for hid, terms in HARBOUR_KEYWORDS.items():
        if any(term in q for term in terms):
            harbour = hid
            break

    # Intent extraction
    if any(w in q for w in ("sos", "help", "emergency", "sinking", "engine", "rescue", "ବଞ୍ଚାଅ", "ବିପଦ", "ଇଞ୍ଜିନ")):
        return "SOS", harbour
    if any(w in q for w in ("pfz", "fish", "fishing zone", "where to fish", "ମାଛ", "କେଉଁଠି")):
        return "PFZ", harbour
    if any(w in q for w in ("hazard", "alert", "warning", "ban", "kallakkadal", "cyclone", "ସତର୍କ", "କଟକଣା")):
        return "HAZARDS", harbour
    return "MARINE_SAFETY", harbour


@dataclass(frozen=True)
class VoiceTurnResult:
    transcript: str
    detected_language: str
    intent: str
    harbour: str
    grounded_data: dict[str, Any]
    reply_text: str
    audio_base64: str
    audio_content_type: str
    latencies_ms: dict[str, float]


class MarineSarvamVoicePipeline:
    """
    End-to-end Sarvam integration orchestrator for the Odisha 15-second demo:
      1. Saaras v4 transcribes spoken Odia/Hindi/English audio (or accepts text directly)
      2. Deterministic router queries pre-fetched Odisha adapter data (OSF / PFZ / Hazards / SOS)
      3. Sarvam-105B Conversations narrates ONLY the grounded numbers in natural spoken language
      4. Bulbul v4 Flash synthesizes the spoken reply (with deterministic fallback if LLM fails)
    """

    def __init__(
        self,
        store: ForecastStoreProtocol,
        odisha_repo: OdishaDemoRepository,
        tts: BulbulTtsClient,
        stt: SaarasSttClient,
        llm: SarvamLlmClient,
    ) -> None:
        self._store = store
        self._repo = odisha_repo
        self._tts = tts
        self._stt = stt
        self._llm = llm

    async def get_grounded_payload(self, intent: str, harbour: str, lang: str) -> tuple[dict[str, Any], str]:
        h_info = self._repo.resolve_harbour(harbour=harbour)
        hit = await self._store.find_nearest_wet_snapshot(
            lat=h_info["harbour_lat"],
            lon=h_info["harbour_lon"],
            max_radius_km=25.0,
        )
        snap = hit[0] if hit else None

        if intent == "SOS":
            sos = self._repo.log_sos_distress(
                SosDistressRequestV1(
                    emergency_type=EmergencyCategory.ENGINE_FAILURE,
                    harbour=h_info["harbour_id"],
                )
            )
            return sos.model_dump(mode="json"), f"sos:{sos.ticket_id}"

        if intent == "PFZ":
            pfz = self._repo.get_pfz_advisory(harbour=h_info["harbour_id"], lang=lang)
            return pfz.model_dump(mode="json"), f"pfz:{h_info['harbour_id']}:{pfz.issued_at_ist[:10]}"

        if intent == "HAZARDS":
            haz = self._repo.get_hazard_alerts(snapshot=snap, harbour=h_info["harbour_id"])
            return haz.model_dump(mode="json"), f"haz:{h_info['harbour_id']}:{haz.active_count}"

        if snap is None:
            raise RuntimeError(f"No forecast snapshot loaded for {h_info['harbour_id']}")

        compact = self._repo.build_compact_voice_forecast(
            snapshot=snap,
            harbour_info=h_info,
            requested_lat=h_info["harbour_lat"],
            requested_lon=h_info["harbour_lon"],
        )
        return compact.model_dump(mode="json"), f"osf:{h_info['harbour_id']}:{snap.meta.change_hash}"

    async def handle_voice_turn(
        self,
        audio_bytes: bytes | None = None,
        audio_filename: str = "query.webm",
        audio_content_type: str = "audio/webm",
        text_query: str | None = None,
        language_override: str | None = None,
        harbour_override: str | None = None,
        use_llm: bool = True,
    ) -> VoiceTurnResult:
        latencies: dict[str, float] = {}

        if audio_bytes is not None:
            stt_res = await self._stt.transcribe(
                audio_bytes=audio_bytes,
                filename=audio_filename,
                content_type=audio_content_type,
            )
            transcript = stt_res.transcript
            lang = normalize_language_code(language_override or stt_res.language_code)
            latencies["saaras_stt_ms"] = stt_res.latency_ms
        elif text_query:
            transcript = text_query.strip()
            lang = normalize_language_code(language_override or self._repo.demo_user.preferred_language)
            latencies["saaras_stt_ms"] = 0.0
        else:
            raise ValueError("Provide either audio_bytes or text_query.")

        intent, detected_harbour = detect_intent_and_harbour(
            transcript,
            default_harbour=harbour_override or self._repo.demo_user.default_harbour,
        )
        harbour = harbour_override or detected_harbour
        grounded, cache_key = await self.get_grounded_payload(intent, harbour, lang)

        # Generate spoken reply (Sarvam-105B Conversations, or deterministic template if disabled)
        if use_llm:
            llm_res = await self._llm.narrate_grounded_data(
                user_query=transcript,
                grounded_data=grounded,
                language_code=lang,
            )
            reply_text = llm_res.reply_text
            latencies["sarvam_llm_ms"] = llm_res.latency_ms
        else:
            reply_text = (
                build_deterministic_safety_script(grounded, lang)
                if intent == "MARINE_SAFETY"
                else str(grounded.get("spoken_confirmation_hint") or grounded)
            )
            latencies["sarvam_llm_ms"] = 0.0

        # Synthesize spoken reply via Bulbul v4 Flash
        tts_res = await self._tts.synthesize_rest(
            text=reply_text,
            language_code=lang,
            cache_key=None if use_llm else cache_key,
        )
        latencies["bulbul_tts_ms"] = tts_res.latency_ms

        return VoiceTurnResult(
            transcript=transcript,
            detected_language=lang,
            intent=intent,
            harbour=harbour,
            grounded_data=grounded,
            reply_text=reply_text,
            audio_base64=base64.b64encode(tts_res.audio_bytes).decode("ascii"),
            audio_content_type=tts_res.content_type,
            latencies_ms=latencies,
        )
