# `sarvam_integrations/` — Bulbul v4 Flash, Saaras v4 & Sarvam-105B

Dedicated, isolated directory containing all direct Sarvam AI API integrations for the Pan-India Marine Fisheries Adapter and the 15-second Odisha demo.

## Structure

- `config.py` — Environment settings (`SARVAM_API_KEY`, models, codecs, speaker IDs, Odisha maritime keyterms).
- `bulbul_tts.py` — Async **Bulbul v4 Flash (`bulbul:v4-flash`)** client supporting REST (`POST /text-to-speech`, cached by `change_hash`) and HTTP streaming (`POST /text-to-speech/stream`), sample-rate guards (`opus` uses 16 kHz / 8 kHz), and deterministic Odia/Hindi/English safety scripts.
- `saaras_stt.py` — Async **Saaras v4 (`saaras:v4`)** client (`POST /speech-to-text`) with Odisha maritime keyterm prompting (`Paradip`, `Kallakkadal`, `Gahirmatha`, `Kadayar`, `1554`).
- `sarvam_llm.py` — Async **Sarvam-105B Conversations (`sarvam-105b-conversations`)** client (`POST /v2/chat/completions`) constrained strictly to narrate deterministic adapter numbers.
- `pipeline.py` — Orchestrates `Audio -> Saaras v4 -> Odisha Adapter -> Sarvam-105B -> Bulbul v4 Flash`.
- `router.py` — Mountable FastAPI router (`/v1/sarvam/demo`, `/v1/sarvam/tts/briefing`, `/v1/sarvam/tts/stream`, `/v1/sarvam/voice/ask`).
- `static/demo.html` — Single-screen mobile web UI built specifically for recording the 15-second working demo.
- `test_bulbul_cli.py` — Standalone CLI benchmark & smoke test for Bulbul v4 Flash (Odia MP3, Odia Opus, English MP3, and HTTP streaming TTFA).

## Quick Setup

1. Add your Sarvam API key to `.env`:
   ```env
   SARVAM_API_KEY=your_sarvam_api_key_here
   SARVAM_TTS_MODEL=bulbul:v4-flash
   ```
2. Mount the router inside `app/main.py` (already wired if you use the updated repo):
   ```python
   from sarvam_integrations.router import router as sarvam_router
   app.include_router(sarvam_router)
   ```
3. Run the standalone Bulbul v4 Flash CLI test (generates `.mp3` and `.opus` files + latency metrics):
   ```bash
   python -m sarvam_integrations.test_bulbul_cli
   ```
4. Launch the 15-second live demo UI:
   ```bash
   STORE_BACKEND=memory uvicorn app.main:app --reload
   # Open http://localhost:8000/v1/sarvam/demo in your browser
   ```
