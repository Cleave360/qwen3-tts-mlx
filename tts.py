"""Shared TTS generation logic for Qwen3-TTS."""

import threading
from datetime import datetime
from pathlib import Path

import librosa
import mlx.core as mx
import numpy as np
import scipy.signal
import soundfile as sf
from huggingface_hub import scan_cache_dir
from mlx_audio.tts.utils import load_model

TONE_PRESETS = [
    "Natural (Flat)",
    "Studio Warmth",
    "Crisp Clarity",
    "Radio / Broadcast",
    "Telephone",
]


VOICES = [
    "Ryan (dynamic, strong rhythm)",
    "Aiden (sunny, clear midrange)",
    "Vivian (bright, slightly edgy)",
    "Serena (warm, gentle)",
    "Dylan (youthful Beijing)",
    "Eric (lively Chengdu, husky)",
    "Uncle_Fu (seasoned, low mellow)",
    "Ono_Anna (playful Japanese)",
    "Sohee (warm Korean)",
]

ALL_MODELS = {
    "1.7B-CustomVoice": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
    "0.6B-CustomVoice-8bit": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
    "1.7B-VoiceDesign": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
    "1.7B-Base": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "0.6B-Base": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16",
}

PRESET_MODELS = {
    "1.7B-CustomVoice": ALL_MODELS["1.7B-CustomVoice"],
    "0.6B-CustomVoice-8bit": ALL_MODELS["0.6B-CustomVoice-8bit"],
}
DESIGN_MODELS = {"1.7B-VoiceDesign": ALL_MODELS["1.7B-VoiceDesign"]}
CLONE_MODELS = {k: v for k, v in ALL_MODELS.items() if "Base" in k}

LANGUAGES = [
    "Auto", "Chinese", "English", "Japanese", "Korean",
    "German", "French", "Russian", "Portuguese", "Spanish", "Italian",
]

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
SAVED_VOICES_DIR = BASE_DIR / "saved_voices"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
SAVED_VOICES_DIR.mkdir(parents=True, exist_ok=True)


_models: dict = {}
_model_lock = threading.Lock()


def get_model(model_path: str):
    """Lazy load models with thread safety."""
    with _model_lock:
        if model_path not in _models:
            _models[model_path] = load_model(model_path)
        return _models[model_path]


def get_cached_models() -> dict[str, tuple[bool, int]]:
    """Return dict of {repo_id: (is_cached, size_bytes)}."""
    cache_info = scan_cache_dir()
    cached = {}
    for repo in cache_info.repos:
        cached[repo.repo_id] = (True, repo.size_on_disk)
    return cached


def is_model_downloaded(repo_id: str) -> bool:
    """Check if a specific model is in cache."""
    cached = get_cached_models()
    return repo_id in cached


def get_model_status() -> list[dict]:
    """Get status of all models."""
    cached = get_cached_models()
    statuses = []
    for name, repo_id in ALL_MODELS.items():
        is_cached = repo_id in cached
        size = cached.get(repo_id, (False, 0))[1] if is_cached else 0
        statuses.append({
            "name": name,
            "repo_id": repo_id,
            "downloaded": is_cached,
            "size": size,
        })
    return statuses


def load_saved_voices() -> dict:
    """Scan saved_voices/ and return dict of saved voices."""
    voices = {}
    for voice_dir in SAVED_VOICES_DIR.iterdir():
        if voice_dir.is_dir():
            transcript_path = voice_dir / "transcript.txt"
            metadata_path = voice_dir / "metadata.json"
            audio_files = list(voice_dir.glob("audio.*"))
            if audio_files and transcript_path.exists():
                import json
                voices[voice_dir.name] = {
                    "audio": str(audio_files[0]),
                    "transcript": transcript_path.read_text().strip(),
                    "metadata": json.loads(metadata_path.read_text()) if metadata_path.exists() else {},
                }
    return voices


def validate_temperature(temperature: float) -> float:
    """Validate temperature and return float."""
    if not isinstance(temperature, (int, float)):
        raise ValueError("Temperature must be a number")
    if temperature < 0.0 or temperature > 2.0:
        raise ValueError("Temperature must be between 0.0 and 2.0")
    return float(temperature)


def apply_audio_dsp(
    audio: np.ndarray,
    sr: int = 24000,
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
) -> np.ndarray:
    """Apply time-stretch, pitch-shift, tone EQ, and gain control."""
    if audio.size == 0:
        return audio

    # 1. Speed / Tempo (time stretch)
    if speed is not None and abs(speed - 1.0) > 0.01 and 0.4 <= speed <= 2.5:
        audio = librosa.effects.time_stretch(audio, rate=float(speed))

    # 2. Pitch shifting
    if pitch is not None and abs(pitch) > 0.05 and -12.0 <= pitch <= 12.0:
        audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=float(pitch))

    # 3. Tone equalization filters
    if tone == "Studio Warmth":
        b, a = scipy.signal.butter(2, 450 / (sr / 2), btype="low")
        low = scipy.signal.lfilter(b, a, audio)
        audio = audio + 0.25 * low
    elif tone == "Crisp Clarity":
        b, a = scipy.signal.butter(2, 2800 / (sr / 2), btype="high")
        high = scipy.signal.lfilter(b, a, audio)
        audio = audio + 0.35 * high
    elif tone == "Radio / Broadcast":
        sos = scipy.signal.butter(2, [80 / (sr / 2), 7500 / (sr / 2)], btype="bandpass", output="sos")
        audio = scipy.signal.sosfilt(sos, audio)
    elif tone == "Telephone":
        sos = scipy.signal.butter(4, [300 / (sr / 2), 3400 / (sr / 2)], btype="bandpass", output="sos")
        audio = scipy.signal.sosfilt(sos, audio)

    # 4. Gain adjustment
    if gain_db is not None and abs(gain_db) > 0.05:
        audio = audio * (10.0 ** (gain_db / 20.0))

    # 5. Soft peak limiter to prevent clipping
    peak = np.max(np.abs(audio)) if audio.size > 0 else 0
    if peak > 0.98:
        audio = (audio / peak) * 0.98

    return audio


def save_generation(
    audio: np.ndarray,
    voice: str,
    temp: float,
    instruct: str,
    is_clone: bool = False,
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
) -> dict:
    """Save generated audio to outputs/ and return metadata."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "clone" if is_clone else voice
    filename = f"{prefix}_{timestamp}.wav"
    filepath = OUTPUTS_DIR / filename

    sf.write(filepath, audio, 24000)

    return {
        "path": str(filepath),
        "filename": filename,
        "voice": voice,
        "temperature": temp,
        "instruct": instruct,
        "timestamp": timestamp,
        "is_clone": is_clone,
        "speed": speed,
        "pitch": pitch,
        "gain_db": gain_db,
        "tone": tone,
    }


def generate_preset_audio(
    text: str,
    voice: str,
    instruct: str,
    temperature: float,
    model_name: str = "1.7B-CustomVoice",
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
) -> tuple[np.ndarray, dict]:
    """Generate audio using a preset voice with DSP nuances.

    Returns (audio_array, metadata_dict).
    Raises ValueError for bad input, RuntimeError for generation failures.
    """
    if not text.strip():
        raise ValueError("Please enter text to synthesize")

    model_path = PRESET_MODELS.get(model_name)
    if not model_path:
        raise ValueError(f"Unknown preset model: {model_name}")
    if not is_model_downloaded(model_path):
        raise RuntimeError(f"Model not downloaded: '{model_name}'")

    temp = validate_temperature(temperature)
    model = get_model(model_path)

    voice_name = voice.split(" (")[0]

    results = list(model.generate(
        text=text,
        voice=voice_name,
        instruct=instruct.strip() or None,
        temperature=temp,
    ))

    if not results:
        raise RuntimeError("Generation failed - no audio produced")

    audio = np.array(results[0].audio)
    audio = apply_audio_dsp(audio, sr=24000, speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    metadata = save_generation(audio, voice_name, temp, instruct.strip(), speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    return audio, metadata


_infer_lock = threading.Lock()


def stream_preset_pcm(
    text: str,
    voice: str = "Aiden",
    language: str = "Auto",
    instruct: str = "",
    temperature: float = 0.8,
    model_name: str = "1.7B-CustomVoice",
    streaming_interval: float = 0.5,
):
    """Stream raw 24kHz 16-bit mono PCM chunks while Qwen3-TTS generates."""
    if not text.strip():
        raise ValueError("Please enter text to synthesize")

    model_path = PRESET_MODELS.get(model_name)
    if not model_path:
        raise ValueError(f"Unknown preset model: {model_name}")
    if not is_model_downloaded(model_path):
        raise RuntimeError(f"Model not downloaded: '{model_name}'")

    temp = validate_temperature(temperature)
    model = get_model(model_path)
    voice_name = voice.split(" (")[0]
    lang_code = language.lower() if language else "auto"

    with _infer_lock:
        for result in model.generate(
            text=text,
            voice=voice_name,
            lang_code=lang_code,
            instruct=instruct.strip() or None,
            temperature=temp,
            stream=True,
            streaming_interval=float(streaming_interval),
        ):
            audio_f32 = np.array(result.audio, dtype=np.float32).flatten()
            if audio_f32.size == 0:
                continue
            audio_i16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
            yield audio_i16.tobytes()


def generate_design_audio(
    text: str,
    instruct: str,
    language: str = "Auto",
    temperature: float = 0.9,
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
) -> tuple[np.ndarray, dict]:
    """Generate audio using the VoiceDesign model with DSP nuances.

    Returns (audio_array, metadata_dict).
    Raises ValueError for bad input, RuntimeError for generation failures.
    """
    if not text.strip():
        raise ValueError("Please enter text to synthesize")
    if not instruct.strip():
        raise ValueError("Please enter a voice description")

    model_path = DESIGN_MODELS["1.7B-VoiceDesign"]
    if not is_model_downloaded(model_path):
        raise RuntimeError("Model not downloaded: '1.7B-VoiceDesign'")

    temp = validate_temperature(temperature)
    model = get_model(model_path)

    results = list(model.generate(
        text=text,
        instruct=instruct.strip(),
        lang_code=language.lower(),
        temperature=temp,
    ))

    if not results:
        raise RuntimeError("Generation failed - no audio produced")

    audio = np.array(results[0].audio)
    audio = apply_audio_dsp(audio, sr=24000, speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    metadata = save_generation(audio, "designed", temp, instruct.strip(), speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    return audio, metadata


def generate_clone_audio(
    text: str,
    saved_voice: str,
    temperature: float = 1.0,
    model_name: str = "1.7B-Base",
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
) -> tuple[np.ndarray, dict]:
    """Generate audio using voice cloning with a saved voice and DSP nuances.

    Returns (audio_array, metadata_dict).
    Raises ValueError for bad input, RuntimeError for generation failures.
    """
    if not text.strip():
        raise ValueError("Please enter text to synthesize")
    if not saved_voice:
        raise ValueError("Please select a voice")

    model_path = CLONE_MODELS.get(model_name)
    if not model_path:
        raise ValueError(f"Unknown clone model: {model_name}")
    if not is_model_downloaded(model_path):
        raise RuntimeError(f"Model not downloaded: '{model_name}'")

    saved_voices = load_saved_voices()
    if saved_voice not in saved_voices:
        raise ValueError(f"Voice '{saved_voice}' not found. Create a voice first.")

    voice_data = saved_voices[saved_voice]
    actual_audio = voice_data["audio"]
    actual_text = voice_data["transcript"]

    temp = validate_temperature(temperature)
    model = get_model(model_path)

    audio_np, _ = librosa.load(actual_audio, sr=24000, mono=True)
    audio_mx = mx.array(audio_np)

    results = list(model.generate(
        text=text,
        ref_audio=audio_mx,
        ref_text=actual_text,
        temperature=temp,
    ))

    if not results:
        raise RuntimeError("Generation failed - no audio produced")

    audio = np.array(results[0].audio)
    audio = apply_audio_dsp(audio, sr=24000, speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    metadata = save_generation(audio, saved_voice, temp, "", is_clone=True, speed=speed, pitch=pitch, gain_db=gain_db, tone=tone)
    return audio, metadata

