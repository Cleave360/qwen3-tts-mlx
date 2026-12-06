# Qwen3-TTS Master Studio — Apple Silicon Run Guide

A sovereign, native neural text-to-speech studio and persistent daemon running locally on Apple Silicon Metal via MLX with zero-copy unified memory.

---

## 🚀 Quick Start Cheat Sheet

| Component | Endpoint / Command | Default Port | Description |
| :--- | :--- | :--- | :--- |
| **Gradio Web Studio UI** | `uv run python app.py` (in `qwen3-tts-mlx/`) | `http://127.0.0.1:7860` | Full hardware rack UI with DSP, voice cloning, auditions & Whisper STT |
| **Background Daemon** | Managed by macOS `launchd` (`com.qwen3tts.server`) | `http://127.0.0.1:2000` | Auto-restarting Unified Local Voice Gateway (Kokoro-82M + Qwen3-TTS) |
| **System-Wide `speak` CLI** | `speak "Hello"` / `pbpaste \| speak -v priyanka` | Connects to `:2000` | Calls `POST /v1/audio/speech` from any terminal, repo, or macOS Shortcut |
| **CLI & Python Client** | `python tts_client.py "Hello Geoff" --voice Priyanka_HD --clone` | Connects to `:2000` | Terminal CLI & programmatic Python client |

---

## 1. Running the Web Studio UI (`http://127.0.0.1:7860`)

The interactive web interface is designed like a professional DAW (Digital Audio Workstation) hardware rack.

### Starting the Server
Open your terminal and run:
```bash
cd /Users/geofflundholm/Documents/Voice_to_text/qwen3-tts-mlx
uv run python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.

### The 6 Studio Tabs

1. **🎙️ Speech Studio (Tab 1)**:
   - **Unified Voice Selector**: Custom voices (`⭐ Saved: Priyanka_HD`, `⭐ Saved: Antigravity_Visionary`, etc.) appear right at the top alongside built-in presets (`Vivian`, `Serena`, `Ryan`, etc.).
   - **Expressiveness Chips**: One-click styling (*Legal Solicitor*, *Broadcast Anchor*, *Rapid Briefing*, *Intimate Whisper*).
   - **DSP Nuance Rack**:
     - **Speed**: `0.85x` (deliberate) to `1.5x` (rapid).
     - **Pitch**: `-6.0 st` (deep baritone) to `+6.0 st` (bright soprano).
     - **Tone EQ Filter**: *Studio Warmth*, *Crisp Clarity*, *Radio/Broadcast*, *Telephone*, or *Natural (Flat)*.
     - **Master Gain**: `-12 dB` to `+12 dB` with soft peak limiting.
     - **Temperature**: `0.75 – 0.8` (stable clone) to `1.2` (creative storytelling).
   - **Smart Pacing**: Insert pauses into your script using tags like `[pause=500ms]` or `[pause=1.2s]`.

2. **🎨 Voice Design (Tab 2)**:
   - Generate brand new speaker personas from text prompts using the `1.7B-VoiceDesign` model.
   - Includes persona chips: *Antigravity AI*, *Senior UK Solicitor*, *News Anchor*, *Wise Mentor*, etc.
   - Save your creations directly to the permanent library.

3. **🧬 Clone Voice (Tab 3)**:
   - Upload any speaker sample (WAV, MP3, M4A) or record directly with your microphone.
   - **`🎯 Auto-Extract Golden 8s Slice`**: Upload a 2-minute voice memo and click this button—it automatically isolates the optimal 5–10s sentence group, applies zero-crossing trimming, peak-normalizes to `-1.0 dB`, and auto-fills the verbatim transcript!
   - **`✨ Auto-Transcribe Audio`**: Transcribes full audio clips locally using Whisper.
   - Click **`💾 Enroll & Save Cloned Speaker`** to make it instantly available across all tabs.

4. **💾 Saved Voice Library (Tab 4)**:
   - Browse all enrolled speakers (`Priyanka_HD`, `Antigravity_Visionary`, `Antigravity_Maverick`, etc.).
   - Inspect persona descriptions and enrolled transcripts.
   - **Interactive Reference Clip Player**: Listen to the enrolled reference audio right inside the browser.
   - **`🔄 Refresh Library`**: Re-scans disk on demand without restarting Python.

5. **⚖️ A/B Audition Deck (Tab 5)**:
   - Render two voices or DSP settings side-by-side on the exact same script (*Channel A* vs. *Channel B*).
   - Instant waveform preview and side-by-side comparison.

6. **⚙️ Models & Hardware (Tab 6)**:
   - Live Apple Silicon model cache status in `~/.cache/huggingface/hub/`.
   - Monitor downloaded model sizes and weights.

---

## 2. Managing the Background Daemon & Unified Voice Gateway (Port 2000)

The REST API & Unified Local Voice Gateway runs continuously in the background on **loopback port 2000** (`127.0.0.1:2000`) and restarts automatically on system boot via macOS `launchd`. It serves both **ultra-fast Kokoro-82M (~51× real-time)** and your **Qwen3-TTS saved/preset voices** behind a single OpenAI-compatible endpoint (`POST /v1/audio/speech`).

### LaunchAgent Management Commands

```bash
# Check if the service is running (Look for com.qwen3tts.server)
launchctl list | grep qwen3

# Restart the service (reloads code changes)
launchctl kickstart -k gui/$(id -u)/com.qwen3tts.server

# Stop the background daemon
launchctl bootout gui/$(id -u)/com.qwen3tts.server

# Start the background daemon
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.qwen3tts.server.plist
```

### Manual Foreground Run (Optional Debugging)
If you ever want to run the server in the foreground for debugging:
```bash
cd /Users/geofflundholm/Documents/Voice_to_text/qwen3-tts-mlx
uv run python server.py --host 127.0.0.1 --port 2000
```

### REST API Endpoints

- **Health Check**:
  ```bash
  curl http://127.0.0.1:2000/v1/health
  # Returns: {"status":"ok"}
  ```
- **List All Voices**:
  ```bash
  curl http://127.0.0.1:2000/v1/voices
  # Returns preset models and all enrolled saved custom voices
  ```
- **Unified OpenAI-Compatible Speech Gateway (`POST /v1/audio/speech`)** *(Recommended for all repos, ARPX, `research-indexer`, `mlx-live-assistant`, and third-party apps)*:
  ```bash
  # Ultra-fast Kokoro-82M (~51x real-time)
  curl -sS -X POST http://127.0.0.1:2000/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"tts-1","voice":"kokoro_george","input":"Hello from the unified local voice gateway.","response_format":"wav","speed":1.0}' \
    --output kokoro_out.wav

  # Saved Qwen3-TTS voice clone (or OpenAI aliases: alloy, echo, fable, onyx, nova, shimmer)
  curl -sS -X POST http://127.0.0.1:2000/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"tts-1","voice":"priyanka","input":"Hello from Priyanka via the unified gateway."}' \
    --output priyanka_out.wav
  ```
- **System-Wide `speak` CLI (`~/.local/bin/speak`)**:
  ```bash
  speak "Hello from anywhere on macOS"
  speak -v priyanka "Read this in Priyanka's voice"
  speak -v kokoro_emma -s 1.1 "Faster narration"
  pbpaste | speak                      # Speak clipboard contents
  speak -v kokoro_george -o out.wav "Save to file without playing"
  ```
  > **macOS Hotkey Tip**: Create a macOS Shortcut / Quick Action (`Receive Text` → `Run Shell Script` running `~/.local/bin/speak`) and assign a keyboard shortcut in **System Settings → Keyboard → Services** to read highlighted text in any app.
- **Custom Voice Registry (`voices.toml` & Hot-Reload Override)**:
  - Default mappings live in `qwen3-tts-mlx/voices.toml`.
  - To add or override voices without editing this repo, create **`~/.config/kindred/voices.toml`** (hot-reloaded on every request — zero restarts needed).
- **Synthesize Speech (Preset)**:
  ```bash
  curl -X POST http://127.0.0.1:2000/v1/tts/preset \
    -H "Content-Type: application/json" \
    -d '{"text": "Hello world", "voice": "Ryan", "speed": 1.0, "pitch": 0.0, "tone": "Studio Warmth"}' \
    --output output.wav
  ```
- **Synthesize Speech (Cloned / Saved Voice)**:
  ```bash
  curl -X POST http://127.0.0.1:2000/v1/tts/clone \
    -H "Content-Type: application/json" \
    -d '{"text": "Hello Geoff", "voice": "Priyanka_HD", "speed": 1.0, "tone": "Crisp Clarity", "temperature": 0.75}' \
    --output priyanka_output.wav
  ```

---

## 3. CLI & Python Client (`tts_client.py`)

A client utility is located at `/Users/geofflundholm/Documents/Voice_to_text/tts_client.py` (and copied to `qwen3-tts-mlx/tts_client.py`).

### CLI Usage Examples

```bash
# Basic preset generation
python tts_client.py "Hello Geoff" --voice Ryan -o greeting.wav

# Synthesize with Priyanka (High-Fidelity 8s Slice)
python tts_client.py --text "I was just checking on the monstera plant by the window." --voice Priyanka_HD --clone -o priyanka_plant.wav

# Synthesize with Antigravity (British Visionary)
python tts_client.py --text "Memory layout verified. Zero-copy Metal buffer bound." --voice Antigravity_Visionary --clone

# Synthesize with Antigravity (Silicon Maverick)
python tts_client.py --text "Build complete in 420 milliseconds. All tests passing." --voice Antigravity_Maverick --clone

# Synthesize with Antigravity (Midnight Narrator)
python tts_client.py --text "Commencing deep memory consolidation and research audit." --voice Antigravity_Cinematic --clone

# Synthesize with Antigravity (Aristocratic Wit)
python tts_client.py --text "Patent disclosure PAT-008 conforms to all statutory criteria." --voice Antigravity_Sophisticate --clone

# Add DSP nuance filters
python tts_client.py "Breaking news bulletin." --voice Ryan --speed 1.15 --pitch 1.0 --tone "Crisp Clarity" --gain 1.5 -o alert.wav
```

### Python Programmatic Usage
```python
from tts_client import TTSClient

client = TTSClient("http://127.0.0.1:2000")

# Check status
print(client.health())
print(client.list_voices())

# Synthesize speech
audio_bytes = client.clone(
    text="Sovereign intelligence online. Zero-copy Metal buffers initialized.",
    voice="Antigravity_Visionary",
    speed=1.0,
    pitch=0.0,
    tone="Studio Warmth",
    temperature=0.75,
)

with open("output.wav", "wb") as f:
    f.write(audio_bytes)
```

---

## 4. Voice Persona Directory

All saved voices live in `/Users/geofflundholm/Documents/Voice_to_text/qwen3-tts-mlx/saved_voices/`:

| Voice Key | Character & Archetype | Ideal Use Case | Recommended DSP Settings |
| :--- | :--- | :--- | :--- |
| **`Priyanka_HD`** | Upbeat, conversational, bright articulation (7.92s slice) | Conversational voice, warm female dialogue | `Tone: Crisp Clarity`, `Temp: 0.75` |
| **`Priyanka`** | Original uncurated 131s monologue memo | Baseline comparison | `Tone: Natural (Flat)` |
| **`Antigravity_Visionary`** | Warm, velvety polymath baritone with dry wit | Systems architecture, deep reasoning, pair programming | `Tone: Studio Warmth`, `Speed: 1.02x` |
| **`Antigravity_Maverick`** | Fast-paced, confident transatlantic tech innovator | Rapid prototyping, terminal alerts, agile standups | `Tone: Crisp Clarity`, `Speed: 1.05x` |
| **`Antigravity_Cinematic`** | Deep, smoky bass-baritone with intimate acoustics | Late-night work, audio logs, deep narrative dictations | `Tone: Studio Warmth`, `Pitch: -1.0st` |
| **`Antigravity_Sophisticate`** | Cultured British gentleman with razor-sharp diction | Regulatory compliance, IP disclosures, executive reviews | `Tone: Natural (Flat)`, `Speed: 1.0x` |
| **`Antigravity`** | Default alias (currently mapped to Visionary) | General agent voice | `Tone: Studio Warmth` |

---

## 5. Downloaded Model Registry

All 4 MLX models are downloaded in `~/.cache/huggingface/hub/` (~16.1 GB total):

| Model Name | HuggingFace Repo | Size | Purpose |
| :--- | :--- | :--- | :--- |
| **`1.7B-Base`** | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` | 4.54 GB | **Primary Voice Cloning Foundation Engine** |
| **`1.7B-CustomVoice`** | `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` | 4.52 GB | 9 Built-in Preset Voices with style prompt tuning |
| **`1.7B-VoiceDesign`** | `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` | 4.52 GB | Text-to-Voice Persona Generation |
| **`0.6B-Base`** | `mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16` | 2.52 GB | Lightweight distilled cloning fallback |

---

## 6. Development & IDE Settings

The Python environment is managed via `uv` in `qwen3-tts-mlx/.venv` (Python 3.11.15).

To ensure VS Code and type checkers (Pyrefly / Pylance / Mypy) resolve dependencies without errors, `.vscode/settings.json` is configured:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/qwen3-tts-mlx/.venv/bin/python",
  "python.analysis.extraPaths": [
    "${workspaceFolder}/qwen3-tts-mlx"
  ]
}
```

If prompted by VS Code to select an interpreter:
1. Press `Cmd + Shift + P`.
2. Type `Python: Select Interpreter`.
3. Choose `./qwen3-tts-mlx/.venv/bin/python`.
