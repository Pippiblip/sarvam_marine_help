from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app.services.forecast_store import ForecastStoreProtocol
from app.services.odisha_store import OdishaDemoRepository
from sarvam_integrations.bulbul_tts import (
    CODEC_CONTENT_TYPES,
    BulbulTtsClient,
    build_deterministic_safety_script,
    normalize_language_code,
    validate_codec_and_sample_rate,
)
from sarvam_integrations.config import get_sarvam_settings
from sarvam_integrations.pipeline import MarineSarvamVoicePipeline
from sarvam_integrations.saaras_stt import SaarasSttClient
from sarvam_integrations.sarvam_llm import SarvamLlmClient

router = APIRouter(prefix="/v1/sarvam", tags=["Sarvam AI Integrations (Bulbul + Saaras + 105B)"])

DEMO_HTML_PATH = Path(__file__).parent / "static" / "demo.html"


def _get_components(request: Request) -> tuple[BulbulTtsClient, MarineSarvamVoicePipeline]:
    """Lazily initialize & reuse Sarvam clients (keeping Bulbul cache warm across requests)."""
    if not hasattr(request.app.state, "sarvam_tts"):
        settings = get_sarvam_settings()
        request.app.state.sarvam_tts = BulbulTtsClient(settings=settings)
        request.app.state.sarvam_stt = SaarasSttClient(settings=settings)
        request.app.state.sarvam_llm = SarvamLlmClient(settings=settings)

    store: ForecastStoreProtocol = request.app.state.forecast_store
    repo: OdishaDemoRepository = request.app.state.odisha_repo
    pipeline = MarineSarvamVoicePipeline(
        store=store,
        odisha_repo=repo,
        tts=request.app.state.sarvam_tts,
        stt=request.app.state.sarvam_stt,
        llm=request.app.state.sarvam_llm,
    )
    return request.app.state.sarvam_tts, pipeline


class TtsStreamRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3500)
    language_code: str = "od-IN"
    codec: Literal["mp3", "opus", "wav"] = "mp3"
    sample_rate: int = 16000
    speaker: str | None = None


@router.get("/demo", response_class=HTMLResponse)
async def serve_demo_ui() -> HTMLResponse:
    """Single-screen mobile web demo UI tuned for recording the 15-second Sarvam Beta Testers clip."""
    return HTMLResponse(content=DEMO_HTML_PATH.read_text(encoding="utf-8"))


@router.get("/tts/briefing")
async def get_cached_bulbul_briefing(
    request: Request,
    harbour: str | None = Query(default=None, description="Defaults to Paradip coastal demo address."),
    lang: str = Query(default="od-IN", description="od-IN, en-IN, hi-IN, etc."),
    codec: Literal["mp3", "opus", "wav"] = Query(default="mp3"),
    sample_rate: int = Query(default=16000),
    speaker: str | None = Query(default=None),
) -> Response:
    """
    Synthesizes & caches a deterministic spoken sea-safety briefing using Sarvam Bulbul v4 Flash.
    Keyed by (harbour_id, change_hash, lang, codec) so unchanged sea states cost zero extra TTS calls.
    """
    tts, _ = _get_components(request)
    store: ForecastStoreProtocol = request.app.state.forecast_store
    repo: OdishaDemoRepository = request.app.state.odisha_repo

    h_info = repo.resolve_harbour(harbour=harbour)
    hit = await store.find_nearest_wet_snapshot(
        lat=h_info["harbour_lat"],
        lon=h_info["harbour_lon"],
        max_radius_km=25.0,
    )
    if hit is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"No forecast snapshot loaded for {h_info['harbour_id']}.",
        )

    snap = hit[0]
    compact = repo.build_compact_voice_forecast(
        snapshot=snap,
        harbour_info=h_info,
        requested_lat=h_info["harbour_lat"],
        requested_lon=h_info["harbour_lon"],
    )
    lang_code = normalize_language_code(lang)
    script = build_deterministic_safety_script(compact.model_dump(mode="json"), language_code=lang_code)

    try:
        res = await tts.synthesize_rest(
            text=script,
            language_code=lang_code,
            codec=codec,
            sample_rate=sample_rate,
            speaker=speaker,
            cache_key=f"{h_info['harbour_id']}:{snap.meta.change_hash}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Sarvam Bulbul TTS error: {exc}")

    return Response(
        content=res.audio_bytes,
        media_type=res.content_type,
        headers={
            "Cache-Control": "public, max-age=10800",
            "ETag": f'"{snap.meta.change_hash}"',
            "X-Sarvam-Model": res.model,
            "X-Sarvam-Latency-Ms": str(res.latency_ms),
            "X-Audio-Cache-Hit": str(res.cache_hit).lower(),
        },
    )


@router.post("/tts/stream")
async def stream_bulbul_tts(
    payload: TtsStreamRequest,
    request: Request,
) -> StreamingResponse:
    """Direct HTTP streaming passthrough to Sarvam Bulbul v4 Flash (`POST /text-to-speech/stream`)."""
    tts, _ = _get_components(request)
    c, sr = validate_codec_and_sample_rate(payload.codec, payload.sample_rate, streaming=True)
    return StreamingResponse(
        tts.stream_audio(
            text=payload.text,
            language_code=payload.language_code,
            codec=c,
            sample_rate=sr,
            speaker=payload.speaker,
        ),
        media_type=CODEC_CONTENT_TYPES.get(c, "audio/mpeg"),
    )


@router.post("/voice/ask")
async def voice_ask_turn(
    request: Request,
    audio: UploadFile | None = File(default=None),
    text_query: str | None = Form(default=None),
    lang: str | None = Form(default=None),
    harbour: str | None = Form(default=None),
    use_llm: bool = Form(default=True),
) -> dict:
    """
    Full live voice turn:
      Audio -> Saaras v4 (STT) -> Odisha Adapter Data -> Sarvam-105B Conversations -> Bulbul v4 Flash (TTS)
    """
    _, pipeline = _get_components(request)
    audio_bytes = await audio.read() if audio is not None else None
    try:
        result = await pipeline.handle_voice_turn(
            audio_bytes=audio_bytes,
            audio_filename=audio.filename if (audio and audio.filename) else "query.webm",
            audio_content_type=audio.content_type if (audio and audio.content_type) else "audio/webm",
            text_query=text_query,
            language_override=lang,
            harbour_override=harbour,
            use_llm=use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Sarvam voice pipeline failed: {exc}")

    return {
        "transcript": result.transcript,
        "detected_language": result.detected_language,
        "intent": result.intent,
        "harbour": result.harbour,
        "reply_text": result.reply_text,
        "grounded_data": result.grounded_data,
        "audio_base64": result.audio_base64,
        "audio_content_type": result.audio_content_type,
        "latencies_ms": result.latencies_ms,
    }
