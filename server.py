"""FastAPI server for programmatic Qwen3-TTS access."""

import argparse
import hmac
import os
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from gateway import list_gateway_voices, synthesize_speech

TTS_API_TOKEN = os.getenv("TTS_API_TOKEN", "").strip()
MAX_TTS_CHARS = int(os.getenv("MAX_TTS_CHARS", "5000"))
ALLOWED_LOCAL_ORIGINS = {"127.0.0.1", "localhost", "::1"}

from tts import (
    VOICES,
    ALL_MODELS,
    PRESET_MODELS,
    DESIGN_MODELS,
    CLONE_MODELS,
    LANGUAGES,
    get_model_status,
    load_saved_voices,
    generate_preset_audio,
    generate_design_audio,
    generate_clone_audio,
    stream_preset_pcm,
    is_model_downloaded,
)

app = FastAPI(title="Qwen3-TTS API", version="1.0.0")


@app.middleware("http")
async def _security_guard(request: Request, call_next):
    # 1. Block cross-origin browser requests on all mutating endpoints
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin", "").strip()
        if origin:
            host = (urlparse(origin).hostname or "").lower()
            if host not in ALLOWED_LOCAL_ORIGINS:
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Blocked cross-origin request from {origin}"},
                )

    # 2. Optional Bearer token enforcement (for kindred-vault / multi-service auth)
    if TTS_API_TOKEN and request.url.path != "/v1/health":
        provided = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not provided or not hmac.compare_digest(provided, TTS_API_TOKEN):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

    return await call_next(request)


# --- Request models ---

class PresetRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_CHARS)
    voice: str = VOICES[0]
    instruct: str = ""
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    model: str = list(PRESET_MODELS.keys())[0]
    speed: float = Field(default=1.0, ge=0.4, le=2.5)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    gain_db: float = Field(default=0.0, ge=-24.0, le=24.0)
    tone: str = "Natural (Flat)"


class DesignRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_CHARS)
    instruct: str
    language: str = "Auto"
    temperature: float = Field(default=0.9, ge=0.0, le=2.0)
    speed: float = Field(default=1.0, ge=0.4, le=2.5)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    gain_db: float = Field(default=0.0, ge=-24.0, le=24.0)
    tone: str = "Natural (Flat)"


def get_default_clone_model() -> str:
    for name, repo_id in CLONE_MODELS.items():
        if is_model_downloaded(repo_id):
            return name
    return list(CLONE_MODELS.keys())[0]


class CloneRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TTS_CHARS)
    voice: str
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    model: str = Field(default_factory=get_default_clone_model)
    speed: float = Field(default=1.0, ge=0.4, le=2.5)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    gain_db: float = Field(default=0.0, ge=-24.0, le=24.0)
    tone: str = "Natural (Flat)"



# --- Endpoints ---

@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.get("/v1/voices")
def list_voices():
    preset = [v.split(" (")[0] for v in VOICES]
    saved = list(load_saved_voices().keys())
    gw = list_gateway_voices()
    return {
        "preset": preset,
        "saved": saved,
        "kokoro": gw["kokoro"],
        "default_voice": gw["default_voice"],
        "registry": gw["registry"],
    }


class OpenAISpeechRequest(BaseModel):
    model: str = "tts-1"
    input: str = Field(..., min_length=1, max_length=MAX_TTS_CHARS)
    voice: str = "kokoro_george"
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.4, le=2.5)
    instruct: str = ""


@app.post("/v1/audio/speech")
def openai_audio_speech(req: OpenAISpeechRequest):
    """OpenAI-compatible unified local TTS gateway (Kokoro-82M + Qwen3-TTS via voices.toml)."""
    try:
        audio_bytes, media_type = synthesize_speech(
            text=req.input,
            voice=req.voice,
            speed=req.speed,
            response_format=req.response_format,
            model=req.model,
            instruct=req.instruct,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return Response(content=audio_bytes, media_type=media_type)


@app.get("/v1/models")
def list_models():
    return {"models": get_model_status()}


class StreamPresetRequest(BaseModel):
    text: str
    voice: str = "Aiden"
    language: str = "Auto"
    instruct: str = ""
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    model: str = "0.6B-CustomVoice-8bit"
    streaming_interval: float = Field(default=1.0, ge=0.2, le=4.0)


@app.post("/v1/tts/stream")
def stream_preset(req: StreamPresetRequest):
    """Stream raw 24kHz 16-bit mono PCM bytes in real time."""
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty")
    return StreamingResponse(
        stream_preset_pcm(
            text=req.text,
            voice=req.voice,
            language=req.language,
            instruct=req.instruct,
            temperature=req.temperature,
            model_name=req.model,
            streaming_interval=req.streaming_interval,
        ),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": "24000",
            "X-Channels": "1",
            "X-Sample-Width": "2",
        },
    )


@app.post("/v1/tts/generate")
def generate_preset(req: PresetRequest):
    try:
        _audio, metadata = generate_preset_audio(
            text=req.text,
            voice=req.voice,
            instruct=req.instruct,
            temperature=req.temperature,
            model_name=req.model,
            speed=req.speed,
            pitch=req.pitch,
            gain_db=req.gain_db,
            tone=req.tone,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return FileResponse(
        metadata["path"],
        media_type="audio/wav",
        filename=metadata["filename"],
    )


@app.post("/v1/tts/design")
def generate_design(req: DesignRequest):
    try:
        _audio, metadata = generate_design_audio(
            text=req.text,
            instruct=req.instruct,
            language=req.language,
            temperature=req.temperature,
            speed=req.speed,
            pitch=req.pitch,
            gain_db=req.gain_db,
            tone=req.tone,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return FileResponse(
        metadata["path"],
        media_type="audio/wav",
        filename=metadata["filename"],
    )


@app.post("/v1/tts/clone")
def generate_clone(req: CloneRequest):
    try:
        _audio, metadata = generate_clone_audio(
            text=req.text,
            saved_voice=req.voice,
            temperature=req.temperature,
            model_name=req.model,
            speed=req.speed,
            pitch=req.pitch,
            gain_db=req.gain_db,
            tone=req.tone,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return FileResponse(
        metadata["path"],
        media_type="audio/wav",
        filename=metadata["filename"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen3-TTS API server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)
