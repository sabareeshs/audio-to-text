# audio_to_text

Local realtime speech transcription for Apple Silicon Macs using `mlx-whisper`.

## Status

This project captures microphone audio in short chunks, transcribes a rolling
window locally, and prints stabilized text to the terminal.

## Requirements

- macOS on Apple Silicon
- Python 3.9+
- Microphone permission for Terminal/Codex
- `portaudio`

## Setup

```bash
cd /Users/sabs/audio_to_text
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

If `sounddevice` fails to install or import, install PortAudio first:

```bash
brew install portaudio
```

## Run

```bash
cd /Users/sabs/audio_to_text
source .venv/bin/activate
audio-to-text --model mlx-community/whisper-small-mlx
```

To inspect microphone device indexes:

```bash
audio-to-text --list-devices
```

To be stricter about silence and reduce hallucinated output:

```bash
audio-to-text --no-speech-threshold 0.4
```

To save the transcript to a file:

```bash
audio-to-text --save-transcript
```

That uses a timestamped default path under `/tmp`, for example
`/tmp/audio-to-text-20251115-103000.txt`.

To choose a path explicitly:

```bash
audio-to-text --save-transcript ~/my-transcript.txt
```

When transcript saving is enabled, the app writes:

- a final cleaned full-session transcript to the chosen `.txt` path
- a raw JSONL event log next to it, using a `.raw.jsonl` suffix

Reset messages still go to the terminal. The final transcript is generated from
the raw event log on shutdown.

## Notes

- The first model download can take time and requires network access.
- Smaller models reduce latency. Larger models improve accuracy.
- Press `Ctrl+C` to stop the app.
