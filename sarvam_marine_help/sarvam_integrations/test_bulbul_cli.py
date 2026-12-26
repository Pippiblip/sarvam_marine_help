"""
Standalone Bulbul v4 Flash Beta Test & Benchmark CLI.
Tests REST (`POST /text-to-speech`) and HTTP Streaming (`POST /text-to-speech/stream`)
using real Odisha Paradip sea-safety scripts in Odia (`od-IN`) and English (`en-IN`),
prints latency + byte size (comparing MP3 vs low-bandwidth Opus), and saves audio files.

Usage:
    export SARVAM_API_KEY="your-key"
    python -m sarvam_integrations.test_bulbul_cli
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

from sarvam_integrations.bulbul_tts import BulbulTtsClient, build_deterministic_safety_script
from sarvam_integrations.config import get_sarvam_settings


async def main() -> None:
    settings = get_sarvam_settings()
    if not settings.sarvam_api_key:
        raise SystemExit("ERROR: Set SARVAM_API_KEY in .env or shell before running Bulbul tests.")

    client = BulbulTtsClient(settings=settings)
    out_dir = Path("sarvam_test_outputs")
    out_dir.mkdir(exist_ok=True)

    sample_forecast = {
        "harbour_name": "Paradip (Nehru Bangla Fishing Harbour)",
        "safety_status": "UNSAFE_SMALL_VESSELS",
        "wave_height_m": 2.1,
        "wind_speed_kmh": 28,
        "active_ban_notice": "Olive Ridley turtle nesting ban active near Gahirmatha and Devi mouth.",
    }

    test_matrix = [
        ("od-IN", "mp3", 16000, "paradip_alert_odia_16k.mp3"),
        ("od-IN", "opus", 16000, "paradip_alert_odia_16k.opus"),
        ("en-IN", "mp3", 16000, "paradip_alert_en_16k.mp3"),
    ]

    print(f"Testing Sarvam model={settings.sarvam_tts_model}\n" + "-" * 65)
    for lang, codec, sr, filename in test_matrix:
        script = build_deterministic_safety_script(sample_forecast, language_code=lang)
        res = await client.synthesize_rest(
            text=script,
            language_code=lang,
            codec=codec,
            sample_rate=sr,
        )
        out_path = out_dir / filename
        out_path.write_bytes(res.audio_bytes)
        print(
            f"[REST]   lang={lang} codec={codec:<4} sr={sr}Hz | "
            f"{res.latency_ms:>7.1f} ms | {len(res.audio_bytes)/1024:>5.1f} KB -> {out_path}"
        )

    # HTTP Streaming TTFA (Time-To-First-Audio-Chunk) test in Odia
    odia_script = build_deterministic_safety_script(sample_forecast, language_code="od-IN")
    stream_path = out_dir / "paradip_alert_odia_stream.mp3"
    t0 = time.perf_counter()
    first_chunk_ms = None
    total_bytes = 0
    with stream_path.open("wb") as fh:
        async for chunk in client.stream_audio(
            text=odia_script,
            language_code="od-IN",
            codec="mp3",
            sample_rate=16000,
        ):
            if first_chunk_ms is None:
                first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            fh.write(chunk)
            total_bytes += len(chunk)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print(
        f"[STREAM] lang=od-IN codec=mp3  sr=16000Hz | "
        f"TTFA={first_chunk_ms} ms | total={total_ms} ms | {total_bytes/1024:>5.1f} KB -> {stream_path}"
    )


if __name__ == "__main__":
    asyncio.run(main())
