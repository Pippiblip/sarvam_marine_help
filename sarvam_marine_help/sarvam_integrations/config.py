from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# All 10 INCOIS coastal advisory languages mapped to Sarvam Bulbul BCP-47 language codes
INCOIS_TO_SARVAM_LANG: dict[str, str] = {
    "en": "en-IN",
    "hi": "hi-IN",
    "od": "od-IN",
    "or": "od-IN",
    "bn": "bn-IN",
    "te": "te-IN",
    "ta": "ta-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "gu": "gu-IN",
    "mr": "mr-IN",
}

# Domain keyterms for Saaras v4 keyterm prompting (up to 50 terms)
ODISHA_MARITIME_KEYTERMS: tuple[str, ...] = (
    "Paradip",
    "Paradeep",
    "Nehru Bangla",
    "Atharbanki",
    "Puri",
    "Pentakota",
    "Gopalpur",
    "Aryapalli",
    "Dhamra",
    "Balasore",
    "Balramgadi",
    "Chandipur",
    "Gahirmatha",
    "Devi River",
    "Rushikulya",
    "Kallakkadal",
    "INCOIS",
    "Kadayar",
    "Hilsa",
    "Pomfret",
    "SOS",
    "1554",
)


class SarvamSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sarvam_api_key: str = Field(
        default="",
        description="Sarvam AI subscription key from dashboard.sarvam.ai / indus.sarvam.ai.",
    )
    sarvam_base_url: str = "https://api.sarvam.ai"
    sarvam_timeout_seconds: float = 30.0

    # Bulbul TTS settings (model MUST be set explicitly; API defaults to bulbul:v3 if omitted)
    sarvam_tts_model: str = "bulbul:v4-flash"
    # Odia persona IDs use `or` tags, while the API language code is `od-IN`.
    sarvam_tts_speaker_en: str = "simran_en_customer"
    sarvam_tts_speaker_od: str = "ashis_or_customer"
    sarvam_tts_speaker_hi: str = "aparna_hi_customer"
    sarvam_tts_codec: Literal["opus", "mp3", "wav", "aac", "flac", "linear16", "mulaw", "alaw"] = "mp3"
    sarvam_tts_sample_rate: int = 16000
    sarvam_tts_pace: float = 0.95
    sarvam_tts_pitch: float = 0.0
    sarvam_tts_loudness: float = 1.6
    sarvam_tts_temperature: float = 0.15
    sarvam_tts_dict_id: str | None = None

    # Saaras STT settings (latest model: saaras:v4)
    sarvam_stt_model: str = "saaras:v4"
    sarvam_stt_mode: Literal["transcribe", "translate", "verbatim", "translit", "codemix"] = "transcribe"

    # Sarvam LLM settings (V2 chat completions, conversational variant for low-latency voice)
    sarvam_llm_model: str = "sarvam-105b-conversations"
    sarvam_llm_max_tokens: int = 240
    sarvam_llm_temperature: float = 0.25

    def speaker_for_language(self, language_code: str) -> str | None:
        mapping = {
            "en-IN": self.sarvam_tts_speaker_en,
            "od-IN": self.sarvam_tts_speaker_od,
            "hi-IN": self.sarvam_tts_speaker_hi,
        }
        chosen = mapping.get(language_code, "").strip()
        if language_code == "od-IN" and not chosen:
            return "ashis_or_customer"
        return chosen or None


@lru_cache(maxsize=1)
def get_sarvam_settings() -> SarvamSettings:
    return SarvamSettings()
