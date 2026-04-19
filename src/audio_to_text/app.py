from __future__ import annotations

import argparse
import queue
import signal
import sys
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd

from audio_to_text.audio import AudioBuffer, SAMPLE_RATE
from audio_to_text.config import Config, default_raw_log_path, default_transcript_path
from audio_to_text.engine import transcribe_window
from audio_to_text.session_log import EventLogger, write_transcript
from audio_to_text.transcript_builder import (
    build_transcript,
    common_prefix_words,
    remove_prefix_words,
)


def printer_loop(
    audio_buffer: AudioBuffer,
    config: Config,
    stop_event: threading.Event,
    errors: "queue.Queue[BaseException]",
    event_logger: EventLogger,
) -> None:
    previous_window = ""

    while not stop_event.wait(config.step_seconds):
        samples = audio_buffer.snapshot()
        if samples.size < int(config.chunk_seconds * SAMPLE_RATE):
            continue

        try:
            transcript = transcribe_window(samples, config.model, config.language)
        except BaseException as exc:  # pragma: no cover - runtime surface
            errors.put(exc)
            stop_event.set()
            return

        if (
            transcript.no_speech_prob is not None
            and transcript.no_speech_prob >= config.no_speech_threshold
        ):
            event_logger.log(
                kind="skip_silence",
                text=transcript.text,
                no_speech_prob=transcript.no_speech_prob,
            )
            continue

        text = transcript.text
        if not text:
            continue

        kind = "append" if text.startswith(previous_window) else "reset"
        if kind == "append":
            delta = text[len(previous_window) :].strip()
            if delta:
                print(delta, flush=True)
        else:
            print(f"\n[text reset] {text}", flush=True)

        event_logger.log(
            kind=kind,
            text=text,
            no_speech_prob=transcript.no_speech_prob,
        )
        previous_window = text

    samples = audio_buffer.snapshot()
    if samples.size < int(config.chunk_seconds * SAMPLE_RATE):
        return

    try:
        transcript = transcribe_window(samples, config.model, config.language)
    except BaseException as exc:  # pragma: no cover - runtime surface
        errors.put(exc)
        return

    if (
        transcript.no_speech_prob is not None
        and transcript.no_speech_prob >= config.no_speech_threshold
    ):
        event_logger.log(
            kind="final_skip_silence",
            text=transcript.text,
            no_speech_prob=transcript.no_speech_prob,
        )
        return

    if transcript.text:
        stable_prefix = common_prefix_words(previous_window, transcript.text)
        final_delta = remove_prefix_words(transcript.text, stable_prefix)
        if final_delta:
            print(final_delta, flush=True)
        print("[finalized]", flush=True)
        event_logger.log(
            kind="final",
            text=transcript.text,
            no_speech_prob=transcript.no_speech_prob,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Realtime microphone transcription using mlx-whisper."
    )
    parser.add_argument(
        "--model",
        default="mlx-community/whisper-small-mlx",
        help="Hugging Face repo or local path for the MLX Whisper model.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code such as en.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=2.0,
        help="Minimum recorded audio before transcription starts.",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=12.0,
        help="Rolling audio window sent to the model.",
    )
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=2.0,
        help="How often to transcribe the rolling window.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Optional input device index from sounddevice.query_devices().",
    )
    parser.add_argument(
        "--no-speech-threshold",
        type=float,
        default=0.6,
        help="Ignore windows whose no_speech_prob meets or exceeds this value.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available audio devices and exit.",
    )
    parser.add_argument(
        "--save-transcript",
        nargs="?",
        const="default",
        default=None,
        metavar="PATH",
        help="Write the final cleaned full-session transcript to PATH. If PATH is omitted, use a timestamped file in /tmp.",
    )
    return parser


def build_config(args: argparse.Namespace) -> Config:
    transcript_file = None
    raw_log_file = None
    if args.save_transcript is not None:
        transcript_file = (
            default_transcript_path()
            if args.save_transcript == "default"
            else Path(args.save_transcript).expanduser()
        )
        raw_log_file = default_raw_log_path(transcript_file)

    return Config(
        model=args.model,
        language=args.language,
        chunk_seconds=args.chunk_seconds,
        window_seconds=args.window_seconds,
        step_seconds=args.step_seconds,
        device=args.device,
        no_speech_threshold=args.no_speech_threshold,
        transcript_file=transcript_file,
        raw_log_file=raw_log_file,
    )


def main() -> int:
    args = build_parser().parse_args()
    config = build_config(args)

    if args.list_devices:
        print(sd.query_devices())
        return 0

    stop_event = threading.Event()
    errors: "queue.Queue[BaseException]" = queue.Queue()
    audio_buffer = AudioBuffer(max_seconds=config.window_seconds)
    event_logger = EventLogger(config.raw_log_file)

    def on_signal(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    def audio_callback(
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info
        if status:
            print(f"[audio] {status}", file=sys.stderr, flush=True)
        audio_buffer.extend(indata[:, 0])

    worker = threading.Thread(
        target=printer_loop,
        args=(audio_buffer, config, stop_event, errors, event_logger),
        daemon=True,
    )
    worker.start()

    print("Starting microphone capture. Press Ctrl+C to stop.", flush=True)
    print(f"Model: {config.model}", flush=True)
    if config.transcript_file is not None:
        print(f"Transcript file: {config.transcript_file}", flush=True)
        print(f"Raw log file: {config.raw_log_file}", flush=True)

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback,
            device=config.device,
            blocksize=int(config.chunk_seconds * SAMPLE_RATE / 2),
        ):
            while not stop_event.wait(0.2):
                if not errors.empty():
                    raise errors.get()
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        worker.join(timeout=2.0)

    if config.transcript_file is not None:
        final_text = build_transcript(
            event_logger.events,
            no_speech_threshold=config.no_speech_threshold,
        )
        write_transcript(config.transcript_file, final_text)
        print(f"[saved] {config.transcript_file}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
