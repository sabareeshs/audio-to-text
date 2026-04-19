from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class TranscriptEvent:
    index: int
    kind: str
    timestamp: str
    text: str
    no_speech_prob: float | None


class EventLogger:
    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._events: list[TranscriptEvent] = []
        self._next_index = 1
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def events(self) -> list[TranscriptEvent]:
        return list(self._events)

    def log(
        self,
        *,
        kind: str,
        text: str,
        no_speech_prob: float | None,
    ) -> TranscriptEvent:
        event = TranscriptEvent(
            index=self._next_index,
            kind=kind,
            timestamp=datetime.now(timezone.utc).isoformat(),
            text=text,
            no_speech_prob=no_speech_prob,
        )
        self._next_index += 1
        self._events.append(event)
        if self._path is not None:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(event), ensure_ascii=True) + "\n")
        return event


def write_transcript(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")
