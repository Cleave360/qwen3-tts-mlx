"""Gradio web app for Qwen3-TTS Master Studio on Apple Silicon."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import gradio as gr
from huggingface_hub import scan_cache_dir, snapshot_download
import numpy as np

from tts import (
    VOICES,
    ALL_MODELS,
    PRESET_MODELS,
    DESIGN_MODELS,
    CLONE_MODELS,
    LANGUAGES,
    TONE_PRESETS,
    BASE_DIR,
    OUTPUTS_DIR,
    SAVED_VOICES_DIR,
    get_model_status,
    is_model_downloaded,
    load_saved_voices,
    generate_preset_audio,
    generate_design_audio,
    generate_clone_audio,
    apply_audio_dsp,
    save_generation,
)
from studio_tools import (
    SAMPLE_DOCUMENTS,
    transcribe_audio_clip,
    extract_golden_reference_slice,
    render_paced_script,
    export_audio_master,
)

STYLE_PRESETS = [
    ("⚖️ Legal Solicitor", "slow deliberate pace, measured articulation, authoritative legal cadence"),
    ("🎙️ Broadcast Anchor", "calm professional news anchor, clear diction, neutral objective tone"),
    ("⚡ Rapid Briefing", "fast upbeat tempo, crisp delivery, enthusiastic tone"),
    ("🤫 Intimate Whisper", "soft whispered voice, close to microphone, calm and secretive"),
    ("🎭 Dramatic Story", "expressive dramatic pauses, rich modulation, emotive tone"),
    ("💼 Executive Briefing", "confident, articulate, professional boardroom presentation tone"),
]

VOICE_DESIGN_PRESETS = [
    ("🤖 Antigravity AI", "A calm, articulate artificial intelligence with a refined British-transatlantic accent. The voice has a velvety, resonant baritone with subtle warmth, sharp intellectual clarity, and confident, measured articulation."),
    ("⚖️ Senior UK Solicitor", "seasoned British solicitor in late 50s, measured articulate baritone, formal and deliberate legal cadence"),
    ("🎙️ News Anchor", "calm professional news anchor, clear and authoritative, neutral tone"),
    ("🧠 Wise Mentor", "wise elderly mentor, warm and reassuring, measured storytelling pace"),
    ("⚡ Tech Narrator", "energetic young narrator, bright and enthusiastic, modern cadence"),
]


def download_model(repo_id: str, progress=gr.Progress()) -> str:
    """Download model with Gradio progress tracking."""
    progress(0, desc="Starting download...")
    snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.tiktoken"])
    return f"Downloaded {repo_id}"


def delete_model(repo_id: str) -> str:
    """Delete model from cache."""
    cache_info = scan_cache_dir()
    for repo in cache_info.repos:
        if repo.repo_id == repo_id:
            revision_hashes = [rev.commit_hash for rev in repo.revisions]
            strategy = cache_info.delete_revisions(*revision_hashes)
            strategy.execute()
            return f"Deleted {repo_id}"
    return f"Model {repo_id} not found in cache"


def save_cloned_voice(audio_path: str, transcript: str, name: str) -> str:
    """Persist a cloned voice to saved_voices/."""
    if not name.strip():
        raise gr.Error("Please enter a name for the voice")
    if not audio_path:
        raise gr.Error("Please upload reference audio first")
    if not transcript.strip():
        raise gr.Error("Please enter the transcript first")

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    voice_dir = SAVED_VOICES_DIR / safe_name

    if voice_dir.exists():
        # Overwrite/update if re-enrolling
        pass

    voice_dir.mkdir(parents=True, exist_ok=True)

    original_ext = Path(audio_path).suffix or ".wav"
    shutil.copy(audio_path, voice_dir / f"audio{original_ext}")

    (voice_dir / "transcript.txt").write_text(transcript.strip())
    (voice_dir / "metadata.json").write_text(json.dumps({
        "name": name.strip(),
        "created": datetime.now().isoformat(),
        "type": "cloned",
    }, indent=2))

    return safe_name


def save_designed_voice(audio_path: str, transcript: str, instruct: str, name: str) -> str:
    """Save a designed voice for reuse in voice cloning."""
    if not name.strip():
        raise gr.Error("Please enter a name for the voice")
    if not audio_path:
        raise gr.Error("Please generate audio first")
    if not transcript.strip():
        raise gr.Error("No transcript available")

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    voice_dir = SAVED_VOICES_DIR / safe_name
    voice_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(audio_path, voice_dir / "audio.wav")

    (voice_dir / "transcript.txt").write_text(transcript.strip())
    (voice_dir / "metadata.json").write_text(json.dumps({
        "name": name.strip(),
        "created": datetime.now().isoformat(),
        "voice_description": instruct.strip() if instruct else "",
        "type": "designed",
    }, indent=2))

    return safe_name


def rename_generation(history: list, index: int, new_name: str) -> list:
    """Rename a file on disk and update history."""
    if index < 0 or index >= len(history):
        return history

    entry = history[index]
    old_path = Path(entry["path"])
    new_name = Path(new_name).name

    if not new_name.endswith(".wav"):
        new_name = new_name + ".wav"

    if not new_name or new_name == ".wav":
        raise gr.Error("Invalid filename")

    new_path = old_path.parent / new_name

    if new_path.exists() and new_path != old_path:
        raise gr.Error(f"File '{new_name}' already exists")

    if old_path.exists():
        old_path.rename(new_path)

    history[index]["path"] = str(new_path)
    history[index]["filename"] = new_name
    return history


def delete_generation(history: list, index: int, delete_file: bool) -> list:
    """Remove entry from history and optionally delete file from disk."""
    if index < 0 or index >= len(history):
        return history

    entry = history[index]
    if delete_file:
        filepath = Path(entry["path"])
        if filepath.exists():
            filepath.unlink()

    return history[:index] + history[index + 1:]


def get_saved_voice_choices() -> list[str]:
    """Get list of saved voice names from disk."""
    voices = load_saved_voices()
    return sorted(list(voices.keys()))


def get_all_voice_choices() -> list[str]:
    """Unified voice choices: Saved custom voices first, then built-in presets."""
    saved = get_saved_voice_choices()
    choices = []
    if saved:
        for v in saved:
            choices.append(f"⭐ Saved: {v}")
    choices.extend(VOICES)
    return choices


def generate_preset(
    text: str,
    voice: str,
    instruct: str,
    temp: float,
    model_name: str,
    speed: float,
    pitch: float,
    gain_db: float,
    tone: str,
    history: list,
) -> tuple:
    """Generate audio using preset or saved voice with DSP nuances and smart pause support."""
    try:
        # Seamless routing: if a Saved voice was chosen in the main tab, use cloning model
        if voice.startswith("⭐ Saved: "):
            saved_voice_name = voice.replace("⭐ Saved: ", "").strip()
            clone_model_choice = "1.7B-Base" if is_model_downloaded(CLONE_MODELS.get("1.7B-Base", "")) else "0.6B-Base"
            return generate_clone(text, saved_voice_name, temp, clone_model_choice, speed, pitch, gain_db, tone, history)

        if "[pause=" in text.lower():
            def chunk_fn(subtext):
                arr, _ = generate_preset_audio(
                    subtext,
                    voice,
                    instruct,
                    float(temp),
                    model_name,
                    speed=1.0,
                    pitch=0.0,
                    gain_db=0.0,
                    tone="Natural (Flat)",
                )
                return arr

            audio = render_paced_script(text, chunk_fn, sr=24000)
            audio = apply_audio_dsp(audio, sr=24000, speed=float(speed), pitch=float(pitch), gain_db=float(gain_db), tone=tone)
            metadata = save_generation(
                audio,
                voice.split(" (")[0],
                float(temp),
                instruct.strip(),
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
        else:
            _audio, metadata = generate_preset_audio(
                text=text,
                voice=voice,
                instruct=instruct,
                temperature=float(temp),
                model_name=model_name,
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
    except (ValueError, RuntimeError) as e:
        raise gr.Error(str(e))

    new_history = [metadata] + history
    return metadata["path"], new_history


def generate_design(
    text: str,
    instruct: str,
    language: str,
    temp: float,
    speed: float,
    pitch: float,
    gain_db: float,
    tone: str,
    history: list,
) -> tuple:
    """Generate audio using VoiceDesign model with DSP nuances."""
    try:
        if "[pause=" in text.lower():
            def chunk_fn(subtext):
                arr, _ = generate_design_audio(
                    subtext,
                    instruct,
                    language,
                    float(temp),
                    speed=1.0,
                    pitch=0.0,
                    gain_db=0.0,
                    tone="Natural (Flat)",
                )
                return arr

            audio = render_paced_script(text, chunk_fn, sr=24000)
            audio = apply_audio_dsp(audio, sr=24000, speed=float(speed), pitch=float(pitch), gain_db=float(gain_db), tone=tone)
            metadata = save_generation(
                audio,
                "designed",
                float(temp),
                instruct.strip(),
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
        else:
            _audio, metadata = generate_design_audio(
                text=text,
                instruct=instruct,
                language=language,
                temperature=float(temp),
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
    except (ValueError, RuntimeError) as e:
        raise gr.Error(str(e))

    new_history = [metadata] + history
    return metadata["path"], new_history


def generate_clone(
    text: str,
    saved_voice: str,
    temp: float,
    model_name: str,
    speed: float,
    pitch: float,
    gain_db: float,
    tone: str,
    history: list,
) -> tuple:
    """Generate audio using voice cloning with DSP nuances."""
    try:
        # Fallback to whichever Base model is downloaded
        if not is_model_downloaded(CLONE_MODELS.get(model_name, "")):
            for name, repo_id in CLONE_MODELS.items():
                if is_model_downloaded(repo_id):
                    model_name = name
                    break

        if "[pause=" in text.lower():
            def chunk_fn(subtext):
                arr, _ = generate_clone_audio(
                    subtext,
                    saved_voice,
                    float(temp),
                    model_name,
                    speed=1.0,
                    pitch=0.0,
                    gain_db=0.0,
                    tone="Natural (Flat)",
                )
                return arr

            audio = render_paced_script(text, chunk_fn, sr=24000)
            audio = apply_audio_dsp(audio, sr=24000, speed=float(speed), pitch=float(pitch), gain_db=float(gain_db), tone=tone)
            metadata = save_generation(
                audio,
                saved_voice,
                float(temp),
                "",
                is_clone=True,
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
        else:
            _audio, metadata = generate_clone_audio(
                text=text,
                saved_voice=saved_voice,
                temperature=float(temp),
                model_name=model_name,
                speed=float(speed),
                pitch=float(pitch),
                gain_db=float(gain_db),
                tone=tone,
            )
    except (ValueError, RuntimeError) as e:
        raise gr.Error(str(e))

    new_history = [metadata] + history
    return metadata["path"], new_history


def build_metadata_str(entry: dict) -> str:
    """Build informative metadata pill string for display."""
    voice_label = f"Clone: {entry['voice']}" if entry.get("is_clone") else entry["voice"]
    parts = [f"🎙️ {voice_label}"]
    if entry.get("speed") and abs(entry["speed"] - 1.0) > 0.01:
        parts.append(f"⚡ {entry['speed']}x")
    if entry.get("pitch") and abs(entry["pitch"]) > 0.05:
        parts.append(f"🎵 {entry['pitch']:+0.1f}st")
    if entry.get("tone") and entry["tone"] != "Natural (Flat)":
        parts.append(f"🎚️ {entry['tone']}")
    if entry.get("gain_db") and abs(entry["gain_db"]) > 0.05:
        parts.append(f"🔊 {entry['gain_db']:+0.1f}dB")
    parts.append(f"T={entry.get('temperature', 1.0)}")
    if entry.get("instruct"):
        instruct_short = entry["instruct"][:26] + "..." if len(entry["instruct"]) > 26 else entry["instruct"]
        parts.append(f'"{instruct_short}"')
    return " | ".join(parts)


def refresh_all_slots(history: list):
    """Refresh all 5 output slots based on history state."""
    updates = []
    for i in range(5):
        if i < len(history):
            entry = history[i]
            updates.append(gr.update(visible=True))
            updates.append(gr.update(value=entry["filename"]))
            updates.append(gr.update(value=entry["path"], label=build_metadata_str(entry)))
        else:
            updates.append(gr.update(visible=(i == 0)))
            updates.append(gr.update(value=""))
            updates.append(gr.update(value=None, label=""))
    return updates


def refresh_slots_for_shift(history: list):
    """Prepare slots for shift before generation."""
    updates = []
    updates.append(gr.update(visible=True))
    updates.append(gr.update(value=""))
    updates.append(gr.update(value=None, label="⚡ Synthesizing on Apple Silicon MLX..."))

    for i in range(4):
        if i < len(history):
            entry = history[i]
            updates.append(gr.update(visible=True))
            updates.append(gr.update(value=entry["filename"]))
            updates.append(gr.update(value=entry["path"], label=build_metadata_str(entry)))
        else:
            updates.append(gr.update(visible=False))
            updates.append(gr.update(value=""))
            updates.append(gr.update(value=None, label=""))
    return updates


CSS = """
/* Futuristic Studio Dark Theme */
:root {
    --primary-glow: #6366f1;
    --accent-cyan: #06b6d4;
    --accent-emerald: #10b981;
    --card-bg: rgba(15, 23, 42, 0.75);
    --border-glow: rgba(99, 102, 241, 0.25);
}

body, .gradio-container {
    background: radial-gradient(ellipse at 50% 0%, #151d30 0%, #090d16 100%) !important;
    color: #f1f5f9 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

/* Header */
.studio-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(17, 24, 39, 0.85);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 16px 24px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}
.studio-title {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin: 0;
    color: #ffffff;
    display: flex;
    align-items: center;
    gap: 10px;
}
.studio-title .gradient-text {
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.studio-subtitle {
    font-size: 13px;
    color: #94a3b8;
    margin: 4px 0 0 0;
}
.badges-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.studio-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-mlx {
    background: rgba(16, 185, 129, 0.15);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.4);
}
.badge-port {
    background: rgba(6, 182, 212, 0.15);
    color: #22d3ee;
    border: 1px solid rgba(6, 182, 212, 0.4);
}
.badge-model {
    background: rgba(168, 85, 247, 0.15);
    color: #c084fc;
    border: 1px solid rgba(168, 85, 247, 0.4);
}

/* Control Panels & Accordions */
.dsp-rack {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    margin: 12px 0 !important;
    box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.05) !important;
}
.compact-input textarea, .compact-input input {
    background: rgba(15, 23, 42, 0.9) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}
.compact-input textarea:focus, .compact-input input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 12px rgba(99, 102, 241, 0.3) !important;
}

/* Chips & Quick Presets */
.preset-chips-row {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin: 6px 0 12px 0;
}
.chip-btn {
    min-width: 0 !important;
    padding: 5px 10px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    background: rgba(30, 41, 59, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #cbd5e1 !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}
.chip-btn:hover {
    background: rgba(99, 102, 241, 0.3) !important;
    border-color: #818cf8 !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}
.chip-clear {
    background: rgba(239, 68, 68, 0.15) !important;
    border-color: rgba(239, 68, 68, 0.4) !important;
    color: #f87171 !important;
}

/* Generate Buttons */
.generate-btn {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    letter-spacing: 0.5px !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px !important;
    margin-top: 10px !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4) !important;
    transition: all 0.2s ease !important;
}
.generate-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 25px rgba(99, 102, 241, 0.6) !important;
}

/* History Column */
.history-section {
    background: rgba(15, 23, 42, 0.5);
    border-left: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 12px;
    padding: 16px;
}
.history-section h3 {
    font-size: 18px;
    font-weight: 700;
    margin-top: 0;
    color: #e2e8f0;
}
.filename-row { align-items: stretch !important; margin-bottom: 6px; }
.filename-row > div { display: flex !important; align-items: stretch !important; }
.icon-btn {
    min-width: 38px !important;
    max-width: 38px !important;
    min-height: 40px !important;
    padding: 4px !important;
    font-size: 18px !important;
    background: rgba(30, 41, 59, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #94a3b8 !important;
    border-radius: 6px !important;
}
.icon-btn:hover {
    color: #ffffff !important;
    background: rgba(51, 65, 85, 0.9) !important;
}
"""

with gr.Blocks(title="Qwen3-TTS Master Studio") as app:
    history_state = gr.State([])

    # TOP STUDIO BANNER
    gr.HTML("""
    <div class="studio-header">
        <div>
            <h1 class="studio-title">
                <span>🎙️</span> QWEN3-TTS <span class="gradient-text">MASTER STUDIO</span>
            </h1>
            <p class="studio-subtitle">
                Apple Silicon MLX Metal Architecture • Zero-Copy UMA Substrate • Port 2000 REST Daemon Active
            </p>
        </div>
        <div class="badges-row">
            <span class="studio-badge badge-mlx">⚡ MLX METAL ACTIVE</span>
            <span class="studio-badge badge-port">PORT :2000 LIVE</span>
            <span class="studio-badge badge-model">1.7B + 0.6B LOADED</span>
        </div>
    </div>
    """)

    with gr.Row():
        # LEFT COLUMN - CONTROLS
        with gr.Column(scale=6):
            with gr.Tabs():

                # TAB 1: PRESET & SAVED VOICES
                with gr.Tab("🎙️ Speech Studio"):
                    with gr.Row():
                        preset_sample_picker = gr.Dropdown(
                            choices=["-- 📜 Load Legal / Script Template --"] + list(SAMPLE_DOCUMENTS.keys()),
                            value="-- 📜 Load Legal / Script Template --",
                            label="Document Template",
                            scale=4,
                        )

                    preset_text = gr.Textbox(
                        label="Speech Script (supports [pause=500ms] tags)",
                        placeholder="Enter speech text or load a template above...",
                        lines=3,
                        elem_classes=["compact-input"],
                    )

                    preset_sample_picker.change(
                        fn=lambda name: SAMPLE_DOCUMENTS.get(name, ""),
                        inputs=[preset_sample_picker],
                        outputs=[preset_text],
                    )

                    with gr.Row():
                        preset_voice = gr.Dropdown(
                            choices=get_all_voice_choices(),
                            value=get_all_voice_choices()[0] if get_all_voice_choices() else VOICES[0],
                            label="Voice (Saved Custom Voices & Built-in Presets)",
                            scale=3,
                            interactive=True,
                        )
                        preset_refresh_btn = gr.Button("🔄", scale=0, size="sm", elem_classes=["icon-btn"])
                        preset_model = gr.Dropdown(
                            choices=list(PRESET_MODELS.keys()),
                            value=list(PRESET_MODELS.keys())[0],
                            label="Preset Weights",
                            scale=2,
                        )

                    gr.Markdown("#### 🎭 Expressive Style & Persona Presets")
                    with gr.Row(elem_classes=["preset-chips-row"]):
                        preset_chips = []
                        for label, instruction in STYLE_PRESETS:
                            btn = gr.Button(label, size="sm", elem_classes=["chip-btn"])
                            preset_chips.append((btn, instruction))
                        clear_style_btn = gr.Button("🧹 Clear", size="sm", elem_classes=["chip-btn", "chip-clear"])

                    preset_instruct = gr.Textbox(
                        label="Style & Emotion Instruction",
                        placeholder="e.g. slow deliberate pace, measured legal articulation...",
                        lines=1,
                        elem_classes=["compact-input"],
                    )

                    for btn, inst in preset_chips:
                        btn.click(fn=lambda text=inst: text, outputs=preset_instruct)
                    clear_style_btn.click(fn=lambda: "", outputs=preset_instruct)

                    # NUANCES & DSP RACK FOR PRESETS
                    with gr.Accordion("🎛️ Voice Nuances & DSP Rack (Speed, Pitch, Tone, EQ)", open=True, elem_classes=["dsp-rack"]):
                        with gr.Row():
                            preset_speed = gr.Slider(
                                minimum=0.5,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                label="⚡ Speech Rate / Speed",
                                info="0.85x Deliberate • 1.0x Normal • 1.25x Dynamic • 1.5x Rapid",
                            )
                            preset_pitch = gr.Slider(
                                minimum=-6.0,
                                maximum=6.0,
                                value=0.0,
                                step=0.5,
                                label="🎵 Pitch Shift (Semitones)",
                                info="-3.0 Deep Baritone • 0.0 Natural • +3.0 Bright Soprano",
                            )

                        with gr.Row(elem_classes=["preset-chips-row"]):
                            p_spd_delib = gr.Button("0.85x Deliberate", size="sm", elem_classes=["chip-btn"])
                            p_spd_norm = gr.Button("1.0x Standard", size="sm", elem_classes=["chip-btn"])
                            p_spd_fast = gr.Button("1.25x Dynamic", size="sm", elem_classes=["chip-btn"])
                            p_ptch_deep = gr.Button("Deep Voice (-3st)", size="sm", elem_classes=["chip-btn"])
                            p_ptch_norm = gr.Button("Natural Pitch (0st)", size="sm", elem_classes=["chip-btn"])
                            p_ptch_high = gr.Button("Bright Pitch (+3st)", size="sm", elem_classes=["chip-btn"])

                        p_spd_delib.click(fn=lambda: 0.85, outputs=preset_speed)
                        p_spd_norm.click(fn=lambda: 1.0, outputs=preset_speed)
                        p_spd_fast.click(fn=lambda: 1.25, outputs=preset_speed)
                        p_ptch_deep.click(fn=lambda: -3.0, outputs=preset_pitch)
                        p_ptch_norm.click(fn=lambda: 0.0, outputs=preset_pitch)
                        p_ptch_high.click(fn=lambda: 3.0, outputs=preset_pitch)

                        with gr.Row():
                            preset_tone = gr.Dropdown(
                                choices=TONE_PRESETS,
                                value=TONE_PRESETS[0],
                                label="🎚️ Studio Tone EQ Filter",
                                scale=3,
                            )
                            preset_gain = gr.Slider(
                                minimum=-12.0,
                                maximum=12.0,
                                value=0.0,
                                step=0.5,
                                label="🔊 Master Gain (dB)",
                                scale=2,
                            )
                            preset_temp = gr.Slider(
                                minimum=0.1,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                label="🌡️ Temperature",
                                scale=2,
                            )

                    preset_btn = gr.Button("⚡ Synthesize Speech", variant="primary", elem_classes=["generate-btn"])

                # TAB 2: VOICE DESIGN
                with gr.Tab("🎨 Voice Design"):
                    with gr.Row():
                        design_sample_picker = gr.Dropdown(
                            choices=["-- 📜 Load Script Template --"] + list(SAMPLE_DOCUMENTS.keys()),
                            value="-- 📜 Load Script Template --",
                            label="Document Template",
                            scale=4,
                        )

                    design_text = gr.Textbox(
                        label="Speech Script (supports [pause=500ms] tags)",
                        placeholder="Enter text to synthesize...",
                        lines=3,
                        elem_classes=["compact-input"],
                    )

                    design_sample_picker.change(
                        fn=lambda name: SAMPLE_DOCUMENTS.get(name, ""),
                        inputs=[design_sample_picker],
                        outputs=[design_text],
                    )

                    gr.Markdown("#### 👥 Persona Templates (Click to apply)")
                    with gr.Row(elem_classes=["preset-chips-row"]):
                        design_chips = []
                        for label, desc in VOICE_DESIGN_PRESETS:
                            btn = gr.Button(label, size="sm", elem_classes=["chip-btn"])
                            design_chips.append((btn, desc))

                    design_instruct = gr.Textbox(
                        label="Voice Description Prompt",
                        placeholder="e.g. seasoned British solicitor in late 50s, measured articulate baritone...",
                        lines=2,
                        elem_classes=["compact-input"],
                    )

                    for btn, desc in design_chips:
                        btn.click(fn=lambda text=desc: text, outputs=design_instruct)

                    with gr.Row():
                        design_language = gr.Dropdown(
                            choices=LANGUAGES,
                            value="Auto",
                            label="Language",
                            scale=3,
                        )
                        design_temp = gr.Slider(
                            minimum=0.1,
                            maximum=2.0,
                            value=0.9,
                            step=0.05,
                            label="🌡️ Creativity / Temperature",
                            scale=2,
                        )

                    # NUANCES & DSP RACK FOR VOICE DESIGN
                    with gr.Accordion("🎛️ Voice Nuances & DSP Rack (Speed, Pitch, Tone, EQ)", open=True, elem_classes=["dsp-rack"]):
                        with gr.Row():
                            design_speed = gr.Slider(
                                minimum=0.5,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                label="⚡ Speech Rate / Speed",
                            )
                            design_pitch = gr.Slider(
                                minimum=-6.0,
                                maximum=6.0,
                                value=0.0,
                                step=0.5,
                                label="🎵 Pitch Shift (Semitones)",
                            )
                        with gr.Row():
                            design_tone = gr.Dropdown(
                                choices=TONE_PRESETS,
                                value=TONE_PRESETS[0],
                                label="🎚️ Studio Tone EQ Filter",
                                scale=3,
                            )
                            design_gain = gr.Slider(
                                minimum=-12.0,
                                maximum=12.0,
                                value=0.0,
                                step=0.5,
                                label="🔊 Master Gain (dB)",
                                scale=2,
                            )

                    design_btn = gr.Button("🎨 Synthesize Designed Persona", variant="primary", elem_classes=["generate-btn"])

                    with gr.Accordion("💾 Save Persona to Library", open=False):
                        with gr.Row():
                            design_save_name = gr.Textbox(
                                label="Voice Name",
                                placeholder="e.g. uk_solicitor_v1",
                                elem_classes=["compact-input"],
                                scale=4,
                            )
                            design_save_btn = gr.Button("Save Voice", scale=1)

                # TAB 3: CLONE VOICE (ENROLLMENT WITH WHISPER AUTO-TRANSCRIBE)
                with gr.Tab("🧬 Clone Voice"):
                    gr.Markdown("### Record or Upload Speaker Sample (WAV, MP3, M4A)")
                    create_ref_audio = gr.Audio(
                        label="Speaker Reference Clip",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )

                    with gr.Row():
                        auto_slice_btn = gr.Button("🎯 Auto-Extract Golden 8s Slice", variant="primary", size="sm")
                        transcribe_btn = gr.Button("✨ Auto-Transcribe Audio", variant="secondary", size="sm")

                    def do_auto_slice(audio_path):
                        if not audio_path:
                            raise gr.Error("Please upload or record reference audio first")
                        gr.Info("Analyzing audio and extracting optimal 8s slice with Whisper...")
                        slice_y, transcript, dur = extract_golden_reference_slice(audio_path)
                        temp_slice_path = OUTPUTS_DIR / "temp_golden_slice.wav"
                        import soundfile as sf
                        sf.write(str(temp_slice_path), slice_y, 24000)
                        gr.Info(f"🎉 Extracted {dur:.1f}s golden slice with clean sentence boundaries!")
                        return str(temp_slice_path), transcript

                    create_ref_text = gr.Textbox(
                        label="Exact Transcript of Reference Clip",
                        placeholder="Click 'Auto-Extract Golden 8s Slice' or 'Auto-Transcribe Audio'...",
                        lines=3,
                        elem_classes=["compact-input"],
                    )

                    auto_slice_btn.click(
                        fn=do_auto_slice,
                        inputs=[create_ref_audio],
                        outputs=[create_ref_audio, create_ref_text],
                    )

                    def do_transcribe_audio(audio_path):
                        if not audio_path:
                            raise gr.Error("Please upload or record reference audio first")
                        gr.Info("Transcribing audio with local Whisper...")
                        return transcribe_audio_clip(audio_path)

                    transcribe_btn.click(
                        fn=do_transcribe_audio,
                        inputs=[create_ref_audio],
                        outputs=[create_ref_text],
                    )

                    create_voice_name = gr.Textbox(
                        label="Speaker Persona Name",
                        placeholder="e.g. Priyanka or Geoff_Signature",
                        elem_classes=["compact-input"],
                    )
                    create_voice_btn = gr.Button("💾 Enroll & Save Cloned Speaker", variant="primary", elem_classes=["generate-btn"])

                    enrollment_status = gr.Markdown(visible=False)

                # TAB 4: SAVED VOICE LIBRARY
                with gr.Tab("💾 Saved Voice Library"):
                    with gr.Row():
                        saved_sample_picker = gr.Dropdown(
                            choices=["-- 📜 Load Script Template --"] + list(SAMPLE_DOCUMENTS.keys()),
                            value="-- 📜 Load Script Template --",
                            label="Document Template",
                            scale=4,
                        )
                        refresh_saved_btn = gr.Button("🔄 Refresh Library", scale=1)

                    clone_text = gr.Textbox(
                        label="Speech Script (supports [pause=500ms] tags)",
                        placeholder="Enter text to synthesize with saved voice...",
                        lines=3,
                        elem_classes=["compact-input"],
                    )

                    saved_sample_picker.change(
                        fn=lambda name: SAMPLE_DOCUMENTS.get(name, ""),
                        inputs=[saved_sample_picker],
                        outputs=[clone_text],
                    )

                    with gr.Row():
                        saved_voice_dropdown = gr.Dropdown(
                            choices=get_saved_voice_choices(),
                            value=get_saved_voice_choices()[0] if get_saved_voice_choices() else None,
                            label="Select Saved Speaker",
                            interactive=True,
                            scale=3,
                        )
                        clone_model = gr.Dropdown(
                            choices=list(CLONE_MODELS.keys()),
                            value="1.7B-Base" if is_model_downloaded(CLONE_MODELS.get("1.7B-Base", "")) else ("0.6B-Base" if "0.6B-Base" in CLONE_MODELS else list(CLONE_MODELS.keys())[0]),
                            label="Cloning Model",
                            scale=2,
                        )

                    # DETAILS OF SELECTED VOICE
                    with gr.Accordion("ℹ️ Voice Persona Details & Reference Clip", open=True):
                        voice_info_box = gr.Markdown("Select a voice above to view enrolled details.")
                        voice_audio_preview = gr.Audio(label="Reference Clip on Disk", type="filepath")

                    def on_voice_select(voice_name):
                        voices = load_saved_voices()
                        if not voice_name or voice_name not in voices:
                            return "No voice selected", None
                        data = voices[voice_name]
                        transcript_prev = data["transcript"][:280] + ("..." if len(data["transcript"]) > 280 else "")
                        meta = data.get("metadata", {})
                        created = meta.get("created", "N/A")
                        v_type = meta.get("type", "cloned")
                        desc = meta.get("persona") or meta.get("voice_description") or ""
                        desc_row = f"\n- **Persona Description**: *\"{desc}\"*" if desc else ""
                        md = f"""### 👤 **{voice_name}**
- **Type**: `{v_type}` | **Enrolled**: `{created}`{desc_row}
- **Transcript Reference**:
> *"{transcript_prev}"*
"""
                        return md, data["audio"]

                    saved_voice_dropdown.change(
                        fn=on_voice_select,
                        inputs=[saved_voice_dropdown],
                        outputs=[voice_info_box, voice_audio_preview],
                    )

                    # NUANCES & DSP RACK FOR CLONES
                    with gr.Accordion("🎛️ Voice Nuances & DSP Rack (Speed, Pitch, Tone, EQ)", open=True, elem_classes=["dsp-rack"]):
                        with gr.Row():
                            clone_speed = gr.Slider(
                                minimum=0.5,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                label="⚡ Speech Rate / Speed",
                            )
                            clone_pitch = gr.Slider(
                                minimum=-6.0,
                                maximum=6.0,
                                value=0.0,
                                step=0.5,
                                label="🎵 Pitch Shift (Semitones)",
                            )
                        with gr.Row():
                            clone_tone = gr.Dropdown(
                                choices=TONE_PRESETS,
                                value=TONE_PRESETS[0],
                                label="🎚️ Studio Tone EQ Filter",
                                scale=2,
                            )
                            clone_gain = gr.Slider(
                                minimum=-12.0,
                                maximum=12.0,
                                value=0.0,
                                step=0.5,
                                label="🔊 Master Gain (dB)",
                                scale=2,
                            )
                            clone_temp = gr.Slider(
                                minimum=0.1,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                label="🌡️ Temperature",
                                scale=2,
                            )

                    clone_btn = gr.Button("🧬 Synthesize with Saved Voice", variant="primary", elem_classes=["generate-btn"])

                # TAB 5: A/B VOICE AUDITION DECK
                with gr.Tab("⚖️ A/B Audition Deck"):
                    gr.Markdown("### Audition two voices or DSP settings side-by-side on the same script")
                    ab_text = gr.Textbox(
                        label="Audition Script",
                        value=SAMPLE_DOCUMENTS["⚖️ Solicitor Dictation (Companies Act 2006)"],
                        lines=3,
                        elem_classes=["compact-input"],
                    )

                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### 🅰️ Channel A")
                            ab_voice_a = gr.Dropdown(
                                choices=get_all_voice_choices(),
                                value=get_all_voice_choices()[0] if get_all_voice_choices() else VOICES[0],
                                label="Voice A",
                            )
                            ab_speed_a = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Speed A")
                            ab_pitch_a = gr.Slider(-6.0, 6.0, value=0.0, step=0.5, label="Pitch A")
                            ab_tone_a = gr.Dropdown(TONE_PRESETS, value="Natural (Flat)", label="Tone EQ A")
                            ab_player_a = gr.Audio(type="filepath", label="Take A Waveform")

                        with gr.Column():
                            gr.Markdown("#### 🅱️ Channel B")
                            ab_voice_b = gr.Dropdown(
                                choices=get_all_voice_choices(),
                                value="⭐ Saved: Priyanka" if "Priyanka" in get_saved_voice_choices() else (
                                    "⭐ Saved: Antigravity" if "Antigravity" in get_saved_voice_choices() else VOICES[1]
                                ),
                                label="Voice B",
                            )
                            ab_speed_b = gr.Slider(0.5, 2.0, value=0.9, step=0.05, label="Speed B")
                            ab_pitch_b = gr.Slider(-6.0, 6.0, value=-1.0, step=0.5, label="Pitch B")
                            ab_tone_b = gr.Dropdown(TONE_PRESETS, value="Studio Warmth", label="Tone EQ B")
                            ab_player_b = gr.Audio(type="filepath", label="Take B Waveform")

                    ab_render_btn = gr.Button("🎧 Render Both Takes for Comparison", variant="primary", elem_classes=["generate-btn"])

                    def do_ab_audition(text, v_a, spd_a, ptch_a, tone_a, v_b, spd_b, ptch_b, tone_b):
                        def render_chan(v, spd, ptch, tone):
                            if v.startswith("⭐ Saved: "):
                                raw_name = v.replace("⭐ Saved: ", "").strip()
                                path, _ = generate_clone(text, raw_name, 1.0, "0.6B-Base", spd, ptch, 0.0, tone, [])
                                return path
                            else:
                                path, _ = generate_preset(text, v, "", 1.0, "1.7B-CustomVoice", spd, ptch, 0.0, tone, [])
                                return path

                        gr.Info("Rendering Channel A...")
                        p_a = render_chan(v_a, spd_a, ptch_a, tone_a)
                        gr.Info("Rendering Channel B...")
                        p_b = render_chan(v_b, spd_b, ptch_b, tone_b)
                        return p_a, p_b

                    ab_render_btn.click(
                        fn=do_ab_audition,
                        inputs=[ab_text, ab_voice_a, ab_speed_a, ab_pitch_a, ab_tone_a, ab_voice_b, ab_speed_b, ab_pitch_b, ab_tone_b],
                        outputs=[ab_player_a, ab_player_b],
                    )

                # TAB 6: MODELS MANAGEMENT
                with gr.Tab("⚙️ Models & Hardware"):
                    gr.Markdown("### Apple Silicon Model Cache Status")
                    model_status_display = gr.Dataframe(
                        headers=["Model", "Status", "Size"],
                        label="Cached Weights in ~/.cache/huggingface/hub/",
                        interactive=False,
                    )

                    refresh_btn = gr.Button("🔄 Refresh Hardware Status", variant="primary")

                    with gr.Row(visible=False) as model_actions_row:
                        model_selector = gr.Dropdown(
                            choices=list(ALL_MODELS.keys()),
                            label="Select Model to Manage",
                        )
                        download_btn = gr.Button("⬇️ Download Model", variant="primary")
                        delete_btn_models = gr.Button("🗑️ Delete from Cache", variant="stop")

                    model_output = gr.Textbox(label="Status Log", interactive=False, visible=False)

        # RIGHT COLUMN - STUDIO OUTPUT DECK
        with gr.Column(scale=5, elem_classes=["history-section"]):
            gr.Markdown("### 🎧 Master Output Deck")

            output_slots = []
            for i in range(5):
                is_current = i == 0
                with gr.Group(visible=is_current) as container:
                    with gr.Row(elem_classes=["filename-row"]):
                        filename_box = gr.Textbox(
                            label="",
                            placeholder="Current Take (Slot 0)" if is_current else f"Previous Take {i}",
                            scale=4,
                            container=False,
                        )
                        rewind_btn = gr.Button("⏮", size="sm", scale=0, elem_classes=["icon-btn"])
                        delete_btn = gr.Button("🗑️", size="sm", scale=0, elem_classes=["icon-btn"])
                    audio_player = gr.Audio(
                        type="filepath",
                        label="",
                    )
                output_slots.append({
                    "filename": filename_box,
                    "rewind": rewind_btn,
                    "delete": delete_btn,
                    "audio": audio_player,
                    "container": container,
                })

            # EXPORT SECTION
            with gr.Accordion("📦 Master Export & Resampling", open=False):
                with gr.Row():
                    export_format_choice = gr.Dropdown(
                        choices=[
                            "WAV (48kHz Broadcast Master)",
                            "WAV (44.1kHz Hi-Fi)",
                            "WAV (24kHz Raw)",
                        ],
                        value="WAV (48kHz Broadcast Master)",
                        label="Target Standard",
                        scale=3,
                    )
                    export_master_btn = gr.Button("⬇️ Export Take 0", scale=2)
                export_file_out = gr.File(label="Exported Master Package")

                def do_export_master(history, fmt):
                    if not history:
                        raise gr.Error("No generated take available to export")
                    current_path = history[0]["path"]
                    exported = export_audio_master(current_path, OUTPUTS_DIR, fmt)
                    gr.Info(f"Exported to {exported.name}")
                    return str(exported)

                export_master_btn.click(
                    fn=do_export_master,
                    inputs=[history_state, export_format_choice],
                    outputs=[export_file_out],
                )

    # Flat list for slot outputs
    all_slot_outputs = []
    for slot in output_slots:
        all_slot_outputs.extend([slot["container"], slot["filename"], slot["audio"]])

    def shift_history(history):
        return refresh_slots_for_shift(history)

    def do_generate_preset(text, voice, instruct, temp, model, speed, pitch, gain, tone, history):
        path, new_history = generate_preset(text, voice, instruct, temp, model, speed, pitch, gain, tone, history)
        return [
            new_history,
            gr.update(visible=True),
            gr.update(value=new_history[0]["filename"]),
            gr.update(value=path, label=build_metadata_str(new_history[0])),
        ]

    def do_generate_design(text, instruct, language, temp, speed, pitch, gain, tone, history):
        path, new_history = generate_design(text, instruct, language, temp, speed, pitch, gain, tone, history)
        return [
            new_history,
            gr.update(visible=True),
            gr.update(value=new_history[0]["filename"]),
            gr.update(value=path, label=build_metadata_str(new_history[0])),
        ]

    def do_generate_clone(text, saved_voice, temp, model, speed, pitch, gain, tone, history):
        path, new_history = generate_clone(text, saved_voice, temp, model, speed, pitch, gain, tone, history)
        return [
            new_history,
            gr.update(visible=True),
            gr.update(value=new_history[0]["filename"]),
            gr.update(value=path, label=build_metadata_str(new_history[0])),
        ]

    def make_rename_handler(slot_index):
        def do_rename(new_name, history):
            if slot_index >= len(history) or not new_name.strip():
                return [history] + refresh_all_slots(history)
            new_history = rename_generation(history, slot_index, new_name.strip())
            return [new_history] + refresh_all_slots(new_history)
        return do_rename

    def make_delete_handler(slot_index):
        def do_delete(history):
            if slot_index >= len(history):
                return [history] + refresh_all_slots(history)
            new_history = delete_generation(history, slot_index, delete_file=True)
            return [new_history] + refresh_all_slots(new_history)
        return do_delete

    # REFRESH HANDLER FOR DROPDOWNS
    def do_refresh_voices_all():
        saved_choices = get_saved_voice_choices()
        all_choices = get_all_voice_choices()
        val_saved = saved_choices[0] if saved_choices else None
        val_all = all_choices[0] if all_choices else VOICES[0]
        gr.Info("Voice library reloaded!")
        return (
            gr.update(choices=saved_choices, value=val_saved),
            gr.update(choices=all_choices, value=val_all),
            gr.update(choices=all_choices),
            gr.update(choices=all_choices),
        )

    refresh_saved_btn.click(
        fn=do_refresh_voices_all,
        outputs=[saved_voice_dropdown, preset_voice, ab_voice_a, ab_voice_b],
    )
    preset_refresh_btn.click(
        fn=do_refresh_voices_all,
        outputs=[saved_voice_dropdown, preset_voice, ab_voice_a, ab_voice_b],
    )

    def do_create_voice(audio, transcript, name):
        safe_name = save_cloned_voice(audio, transcript, name)
        new_saved = get_saved_voice_choices()
        new_all = get_all_voice_choices()
        gr.Info(f"🎉 Voice '{safe_name}' enrolled successfully!")
        status_msg = f"### 🎉 Successfully Enrolled: **{safe_name}**\n- Available immediately in **Speech Studio** (`⭐ Saved: {safe_name}`) and **Saved Voice Library**."
        return (
            gr.update(choices=new_saved, value=safe_name),
            gr.update(choices=new_all, value=f"⭐ Saved: {safe_name}"),
            gr.update(choices=new_all),
            gr.update(choices=new_all),
            gr.update(value=status_msg, visible=True),
        )

    def do_save_designed_voice(history, text, instruct, name):
        if not history:
            raise gr.Error("Please generate audio first")
        audio_path = history[0]["path"]
        safe_name = save_designed_voice(audio_path, text, instruct, name)
        new_saved = get_saved_voice_choices()
        new_all = get_all_voice_choices()
        gr.Info(f"🎉 Voice '{safe_name}' saved to library!")
        return (
            gr.update(choices=new_saved, value=safe_name),
            gr.update(choices=new_all, value=f"⭐ Saved: {safe_name}"),
            gr.update(choices=new_all),
            gr.update(choices=new_all),
        )

    slot0_outputs = [output_slots[0]["container"], output_slots[0]["filename"], output_slots[0]["audio"]]
    reset_audio_js = "() => { document.querySelectorAll('audio').forEach(a => { a.currentTime = 0; a.pause(); }); }"

    # WIRING GENERATION BUTTONS
    preset_btn.click(
        fn=shift_history,
        inputs=[history_state],
        outputs=all_slot_outputs,
    ).then(
        fn=do_generate_preset,
        inputs=[
            preset_text,
            preset_voice,
            preset_instruct,
            preset_temp,
            preset_model,
            preset_speed,
            preset_pitch,
            preset_gain,
            preset_tone,
            history_state,
        ],
        outputs=[history_state] + slot0_outputs,
    ).then(
        fn=None,
        js=reset_audio_js,
    )

    design_btn.click(
        fn=shift_history,
        inputs=[history_state],
        outputs=all_slot_outputs,
    ).then(
        fn=do_generate_design,
        inputs=[
            design_text,
            design_instruct,
            design_language,
            design_temp,
            design_speed,
            design_pitch,
            design_gain,
            design_tone,
            history_state,
        ],
        outputs=[history_state] + slot0_outputs,
    ).then(
        fn=None,
        js=reset_audio_js,
    )

    clone_btn.click(
        fn=shift_history,
        inputs=[history_state],
        outputs=all_slot_outputs,
    ).then(
        fn=do_generate_clone,
        inputs=[
            clone_text,
            saved_voice_dropdown,
            clone_temp,
            clone_model,
            clone_speed,
            clone_pitch,
            clone_gain,
            clone_tone,
            history_state,
        ],
        outputs=[history_state] + slot0_outputs,
    ).then(
        fn=None,
        js=reset_audio_js,
    )

    # REWIND, RENAME, DELETE HANDLERS
    rewind_js = """(e) => {
        let el = e.target;
        while (el && !el.querySelector('audio')) el = el.parentElement;
        if (el) { const a = el.querySelector('audio'); a.currentTime = 0; a.pause(); }
    }"""
    for i, slot in enumerate(output_slots):
        slot["filename"].submit(
            fn=make_rename_handler(i),
            inputs=[slot["filename"], history_state],
            outputs=[history_state] + all_slot_outputs,
        )
        slot["filename"].blur(
            fn=make_rename_handler(i),
            inputs=[slot["filename"], history_state],
            outputs=[history_state] + all_slot_outputs,
        )
        slot["rewind"].click(fn=None, js=rewind_js)
        slot["delete"].click(
            fn=make_delete_handler(i),
            inputs=[history_state],
            outputs=[history_state] + all_slot_outputs,
            js="() => confirm('Delete this audio file from disk?')",
        )

    create_voice_btn.click(
        fn=do_create_voice,
        inputs=[create_ref_audio, create_ref_text, create_voice_name],
        outputs=[saved_voice_dropdown, preset_voice, ab_voice_a, ab_voice_b, enrollment_status],
    )

    design_save_btn.click(
        fn=do_save_designed_voice,
        inputs=[history_state, design_text, design_instruct, design_save_name],
        outputs=[saved_voice_dropdown, preset_voice, ab_voice_a, ab_voice_b],
    )

    # MODELS TAB HANDLERS
    def refresh_model_status():
        statuses = get_model_status()
        data = []
        for s in statuses:
            status = "✅ Downloaded" if s["downloaded"] else "❌ Not downloaded"
            size = f"{s['size'] / 1e9:.2f} GB" if s["downloaded"] else "—"
            data.append([s["name"], status, size])
        return data

    def do_download_model(model_name):
        if not model_name:
            return "Please select a model", refresh_model_status()
        repo_id = ALL_MODELS[model_name]
        result = download_model(repo_id)
        return result, refresh_model_status()

    def do_delete_model(model_name):
        if not model_name:
            return "Please select a model", refresh_model_status()
        repo_id = ALL_MODELS[model_name]
        result = delete_model(repo_id)
        return result, refresh_model_status()

    def refresh_and_show():
        return refresh_model_status(), gr.update(visible=True), gr.update(visible=True)

    refresh_btn.click(fn=refresh_and_show, outputs=[model_status_display, model_actions_row, model_output])
    download_btn.click(
        fn=do_download_model,
        inputs=[model_selector],
        outputs=[model_output, model_status_display],
    )
    delete_btn_models.click(
        fn=do_delete_model,
        inputs=[model_selector],
        outputs=[model_output, model_status_display],
        js="() => confirm('Delete this model from cache?')",
    )

if __name__ == "__main__":
    app.launch(css=CSS)
