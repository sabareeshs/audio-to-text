from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import mlx_whisper
except ImportError as exc:  # pragma: no cover - import error is user-facing
    raise SystemExit(
        "mlx_whisper is not installed. Create a virtualenv and install "
        "requirements.txt first."
    ) from exc


@dataclass
class TranscriptResult:
    text: str
    no_speech_prob: float | None


def transcribe_window(
    audio: np.ndarray,
    model: str,
    language: str | None,
) -> TranscriptResult:
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model,
        language=language,
    )

    text = " ".join(result.get("text", "").split())
    segments = result.get("segments", [])
    no_speech_prob = None
    if segments:
        probs = [
            segment["no_speech_prob"]
            for segment in segments
            if "no_speech_prob" in segment
        ]
        if probs:
            no_speech_prob = max(probs)

    return TranscriptResult(text=text, no_speech_prob=no_speech_prob)
