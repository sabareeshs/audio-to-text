from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class Config:
    model: str
    language: str | None
    chunk_seconds: float
    window_seconds: float
    step_seconds: float
    device: int | None
    no_speech_threshold: float
    transcript_file: Path | None
    raw_log_file: Path | None


def default_transcript_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("/tmp") / f"audio-to-text-{timestamp}.txt"


def default_raw_log_path(transcript_path: Path) -> Path:
    if transcript_path.suffix:
        return transcript_path.with_suffix(".raw.jsonl")
    return transcript_path.with_name(f"{transcript_path.name}.raw.jsonl")
