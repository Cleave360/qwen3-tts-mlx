# Date: 2026-12-06 | Author: Antigravity (Gemini 4 Neon)
"""Unified Local Voice Gateway: voices.toml registry + Kokoro-82M & Qwen3-TTS dispatch."""

from __future__ import annotations

import io
import os
import threading
import tomllib
import wave
from pathlib import Path
from typing import Any

import numpy as np

from tts import (
    VOICES as QWEN_PRESET_VOICES,
    generate_clone_audio,
    generate_preset_audio,
    load_saved_voices,
)

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_VOICES_TOML = REPO_DIR / "voices.toml"
USER_VOICES_TOML = Path(
    os.getenv("KINDRED_VOICES_TOML", str(Path.home() / ".config" / "kindred" / "voices.toml"))
).expanduser()

_KOKORO_CACHE: dict[str, Any] = {}
_GPU_LOCK = threading.Lock()


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def load_voice_config() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load default + user override voices.toml (hot-reloaded per request, zero restarts)."""
    base = _read_toml(DEFAULT_VOICES_TOML)
    override = _read_toml(USER_VOICES_TOML)

    defaults = {**base.get("defaults", {}), **override.get("defaults", {})}
    voices: dict[str, dict[str, Any]] = {}
    for src in (base.get("voices", {}), override.get("voices", {})):
        if isinstance(src, dict):
            for name, cfg in src.items():
                if isinstance(cfg, dict):
                    voices[name] = dict(cfg)
    return defaults, voices


def list_gateway_voices() -> dict[str, Any]:
    defaults, voices = load_voice_config()
    kokoro_names = sorted(k for k, v in voices.items() if v.get("backend") == "kokoro")
    return {
        "default_voice": defaults.get("voice", "kokoro_george"),
        "kokoro": kokoro_names,
        "registry": {
            k: {
                "backend": v.get("backend"),
                "description": v.get("description", ""),
            }
            for k, v in sorted(voices.items())
        },
        "user_override_path": str(USER_VOICES_TOML),
        "user_override_loaded": USER_VOICES_TOML.is_file(),
    }


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _get_kokoro_model(model_id: str):
    if model_id not in _KOKORO_CACHE:
        from mlx_audio.tts.utils import load_model

        _KOKORO_CACHE[model_id] = load_model(model_id)
    return _KOKORO_CACHE[model_id]


def _synthesize_kokoro(
    text: str,
    *,
    model_id: str,
    kokoro_voice: str,
    lang_code: str = "b",
    speed: float = 1.0,
    response_format: str = "wav",
) -> tuple[bytes, str]:
    with _GPU_LOCK:
        model = _get_kokoro_model(model_id)
        chunks: list[np.ndarray] = []
        sample_rate = 24000
        for result in model.generate(
            text=text,
            voice=kokoro_voice,
            speed=float(speed),
            lang_code=lang_code,
        ):
            audio = np.asarray(result.audio, dtype=np.float32)
            if audio.ndim > 1:
                audio = audio.squeeze()
            if audio.size > 0:
                chunks.append(audio)
            if getattr(result, "sample_rate", None):
                sample_rate = int(result.sample_rate)

    if not chunks:
        raise RuntimeError("Kokoro produced empty audio")
    full = np.concatenate(chunks)
    pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    if response_format == "pcm":
        return pcm16, "application/octet-stream"
    return _pcm16_to_wav(pcm16, sample_rate=sample_rate), "audio/wav"


def _resolve_voice_entry(voice_name: str, defaults: dict[str, Any], voices: dict[str, dict[str, Any]]) -> dict[str, Any]:
    requested = (voice_name or defaults.get("voice") or "kokoro_george").strip()
    # 1. Exact or case-insensitive match in voices.toml
    if requested in voices:
        return voices[requested]
    lowered = requested.lower()
    for key, cfg in voices.items():
        if key.lower() == lowered:
            return cfg

    # 2. Direct match in saved_voices/ directory
    saved = load_saved_voices()
    for sname in saved:
        if sname == requested or sname.lower() == lowered:
            return {"backend": "qwen3_clone", "saved_voice": sname}

    # 3. Direct match in built-in Qwen3-TTS preset voices
    preset_short = [v.split(" (")[0] for v in QWEN_PRESET_VOICES]
    for pname in preset_short:
        if pname == requested or pname.lower() == lowered:
            return {"backend": "qwen3_preset", "preset_voice": pname}

    raise ValueError(
        f"Unknown voice '{requested}'. Check GET /v1/voices or add it to {USER_VOICES_TOML}."
    )


def synthesize_speech(
    *,
    text: str,
    voice: str = "",
    speed: float = 1.0,
    response_format: str = "wav",
    model: str | None = None,
    instruct: str = "",
) -> tuple[bytes, str]:
    """OpenAI-compatible unified speech synthesis across Kokoro-82M and Qwen3-TTS."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text must not be empty")

    fmt = (response_format or "wav").lower().strip()
    if fmt not in ("wav", "pcm"):
        raise ValueError(f"Unsupported response_format '{fmt}'. Supported: wav, pcm")

    defaults, voices = load_voice_config()
    entry = _resolve_voice_entry(voice, defaults, voices)
    backend = entry.get("backend", "kokoro")

    if backend == "kokoro":
        model_id = str(entry.get("model_path") or defaults.get("kokoro_model") or "mlx-community/Kokoro-82M-bf16")
        return _synthesize_kokoro(
            cleaned,
            model_id=model_id,
            kokoro_voice=str(entry.get("kokoro_voice", "bm_george")),
            lang_code=str(entry.get("lang_code", "b")),
            speed=speed,
            response_format=fmt,
        )

    if backend == "qwen3_clone":
        saved_voice = str(entry.get("saved_voice") or voice)
        clone_model = str(entry.get("model") or defaults.get("qwen3_clone_model") or "1.7B-Base")
        temp = float(entry.get("temperature", 0.9))
        with _GPU_LOCK:
            _audio, meta = generate_clone_audio(
                text=cleaned,
                saved_voice=saved_voice,
                temperature=temp,
                model_name=clone_model,
                speed=float(speed),
            )
        wav_bytes = Path(meta["path"]).read_bytes()
        if fmt == "pcm":
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                return wf.readframes(wf.getnframes()), "application/octet-stream"
        return wav_bytes, "audio/wav"

    if backend == "qwen3_preset":
        preset_voice = str(entry.get("preset_voice") or voice)
        preset_model = str(entry.get("model") or defaults.get("qwen3_preset_model") or "0.6B-CustomVoice-8bit")
        temp = float(entry.get("temperature", 0.9))
        with _GPU_LOCK:
            _audio, meta = generate_preset_audio(
                text=cleaned,
                voice=preset_voice,
                instruct=instruct,
                temperature=temp,
                model_name=preset_model,
                speed=float(speed),
            )
        wav_bytes = Path(meta["path"]).read_bytes()
        if fmt == "pcm":
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                return wf.readframes(wf.getnframes()), "application/octet-stream"
        return wav_bytes, "audio/wav"

    raise ValueError(f"Unsupported backend '{backend}' in voices.toml")
