#!/usr/bin/env python3
"""Client for Qwen3-TTS MLX Service on Port 2000.

Connects to http://127.0.0.1:2000 (FastAPI daemon) and provides:
1. Python API for synthesis, voice design, and cloning.
2. CLI utility to quickly synthesize audio files or test solicitor text.
"""

import argparse
import json
import sys
from pathlib import Path
import urllib.request
import urllib.error

DEFAULT_HOST = "http://127.0.0.1:2000"


def check_health(base_url: str = DEFAULT_HOST) -> bool:
    try:
        req = urllib.request.Request(f"{base_url}/v1/health")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            return data.get("status") == "ok"
    except Exception:
        return False


def get_voices(base_url: str = DEFAULT_HOST) -> dict:
    req = urllib.request.Request(f"{base_url}/v1/voices")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode())


def get_models(base_url: str = DEFAULT_HOST) -> list:
    req = urllib.request.Request(f"{base_url}/v1/models")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode()).get("models", [])


def generate_tts(
    text: str,
    voice: str = "Ryan",
    instruct: str = "",
    temperature: float = 1.0,
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
    out_path: str = "out.wav",
    base_url: str = DEFAULT_HOST,
) -> Path:
    payload = json.dumps({
        "text": text,
        "voice": voice,
        "instruct": instruct,
        "temperature": temperature,
        "speed": speed,
        "pitch": pitch,
        "gain_db": gain_db,
        "tone": tone,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/v1/tts/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = Path(out_path)
        out.write_bytes(resp.read())
        return out


def design_voice_tts(
    text: str,
    instruct: str,
    language: str = "Auto",
    temperature: float = 0.9,
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
    out_path: str = "designed.wav",
    base_url: str = DEFAULT_HOST,
) -> Path:
    payload = json.dumps({
        "text": text,
        "instruct": instruct,
        "language": language,
        "temperature": temperature,
        "speed": speed,
        "pitch": pitch,
        "gain_db": gain_db,
        "tone": tone,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/v1/tts/design",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = Path(out_path)
        out.write_bytes(resp.read())
        return out


def clone_voice_tts(
    text: str,
    voice: str = "Antigravity",
    temperature: float = 1.0,
    model: str = "0.6B-Base",
    speed: float = 1.0,
    pitch: float = 0.0,
    gain_db: float = 0.0,
    tone: str = "Natural (Flat)",
    out_path: str = "cloned.wav",
    base_url: str = DEFAULT_HOST,
) -> Path:
    payload = json.dumps({
        "text": text,
        "voice": voice,
        "model": model,
        "temperature": temperature,
        "speed": speed,
        "pitch": pitch,
        "gain_db": gain_db,
        "tone": tone,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/v1/tts/clone",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        out = Path(out_path)
        out.write_bytes(resp.read())
        return out


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS client for port 2000")
    parser.add_argument("--url", default=DEFAULT_HOST, help="Server base URL")
    parser.add_argument("--health", action="store_true", help="Check server health")
    parser.add_argument("--voices", action="store_true", help="List available voices")
    parser.add_argument("--models", action="store_true", help="List models status")
    parser.add_argument("--text", type=str, help="Text to synthesize")
    parser.add_argument("--voice", default="Ryan", help="Voice preset or saved voice name")
    parser.add_argument("--instruct", default="", help="Style or design instruction")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech rate factor (0.5x to 2.0x)")
    parser.add_argument("--pitch", type=float, default=0.0, help="Pitch shift semitones (-12 to +12)")
    parser.add_argument("--gain", type=float, default=0.0, help="Gain adjustment dB (-12 to +12)")
    parser.add_argument("--tone", default="Natural (Flat)", help="Tone EQ preset")
    parser.add_argument("--design", action="store_true", help="Use VoiceDesign model")
    parser.add_argument("--clone", action="store_true", help="Use VoiceCloning model with saved voice")
    parser.add_argument("--out", default="output.wav", help="Output WAV file path")
    parser.add_argument("--solicitor-sample", action="store_true", help="Synthesize solicitor test text")
    args = parser.parse_args()

    if args.health:
        ok = check_health(args.url)
        print("Server health:", "ONLINE" if ok else "OFFLINE")
        sys.exit(0 if ok else 1)

    if args.voices:
        print(json.dumps(get_voices(args.url), indent=2))
        return

    if args.models:
        print(json.dumps(get_models(args.url), indent=2))
        return

    text = args.text
    if args.solicitor_sample:
        solicitor_file = Path(__file__).parent / "solicitor_text_2_speech.md"
        if solicitor_file.exists():
            text = solicitor_file.read_text().strip().strip('"')
            print(f"Loaded solicitor sample text: {text[:60]}...")
        else:
            text = "This mutual agreement is entered into on the Effective Date under the Companies Act 2006."

    if not text:
        parser.print_help()
        sys.exit(1)

    if not check_health(args.url):
        print(f"Error: Qwen3-TTS server at {args.url} is not responding.")
        print("Make sure the launchd service is loaded or run:")
        print("  cd qwen3-tts-mlx && uv run python server.py --host 0.0.0.0 --port 2000")
        sys.exit(2)

    available_voices = get_voices(args.url)
    is_saved_voice = args.clone or (args.voice in available_voices.get("saved", []))

    print(f"Synthesizing to {args.out} (Voice: {args.voice}, Speed: {args.speed}x, Pitch: {args.pitch:+0.1f}st, Tone: {args.tone})...")
    if args.design:
        instruct = args.instruct or "articulate legal professional with clear tone"
        out = design_voice_tts(
            text,
            instruct=instruct,
            speed=args.speed,
            pitch=args.pitch,
            gain_db=args.gain,
            tone=args.tone,
            out_path=args.out,
            base_url=args.url,
        )
    elif is_saved_voice:
        out = clone_voice_tts(
            text,
            voice=args.voice,
            speed=args.speed,
            pitch=args.pitch,
            gain_db=args.gain,
            tone=args.tone,
            out_path=args.out,
            base_url=args.url,
        )
    else:
        out = generate_tts(
            text,
            voice=args.voice,
            instruct=args.instruct,
            speed=args.speed,
            pitch=args.pitch,
            gain_db=args.gain,
            tone=args.tone,
            out_path=args.out,
            base_url=args.url,
        )

    print(f"Successfully generated: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
