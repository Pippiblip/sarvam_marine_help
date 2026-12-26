from sarvam_integrations.bulbul_tts import (
    build_deterministic_safety_script,
    normalize_language_code,
    validate_codec_and_sample_rate,
)
from sarvam_integrations.config import SarvamSettings
from sarvam_integrations.pipeline import detect_intent_and_harbour


def test_odia_uses_a_supported_bulbul_v4_speaker_when_unconfigured():
    settings = SarvamSettings(sarvam_tts_speaker_od="")
    speaker = settings.speaker_for_language("od-IN")

    assert speaker == "ashis_or_customer"


def test_bulbul_language_and_sample_rate_guards():
    assert normalize_language_code("od") == "od-IN"
    assert normalize_language_code("or-IN") == "od-IN"
    assert normalize_language_code("en-IN") == "en-IN"

    # Opus rejects 22050 Hz -> auto-snaps to 16000 Hz
    assert validate_codec_and_sample_rate("opus", 22050, streaming=False) == ("opus", 16000)
    # Streaming caps at 24000 Hz -> 48000 Hz snaps to 16000 Hz
    assert validate_codec_and_sample_rate("opus", 48000, streaming=True) == ("opus", 16000)
    assert validate_codec_and_sample_rate("mp3", 16000, streaming=True) == ("mp3", 16000)


def test_deterministic_odia_script_and_intent_router():
    script = build_deterministic_safety_script(
        {
            "harbour_name": "Paradip (Nehru Bangla Fishing Harbour)",
            "safety_status": "NO_VENTURE",
            "wave_height_m": 3.6,
            "wind_speed_kmh": 48,
            "active_ban_notice": "Olive Ridley ban active",
        },
        language_code="od-IN",
    )
    assert "3.6" in script
    assert "48" in script
    assert "ସମୁଦ୍ରକୁ ଆଦୌ ଯାଆନ୍ତୁ ନାହିଁ" in script

    assert detect_intent_and_harbour("Aaji Gopalpur re samudra kemiti achi?") == ("MARINE_SAFETY", "GOPALPUR")
    assert detect_intent_and_harbour("Paradip re machha PFZ keunthi achi?") == ("PFZ", "PARADIP")
    assert detect_intent_and_harbour("Emergency engine failure SOS near Puri") == ("SOS", "PURI")
