from __future__ import annotations

import string
from dataclasses import dataclass

from audio_to_text.session_log import TranscriptEvent

MATCH_SCORE = 3
MISMATCH_SCORE = -2
GAP_SCORE = -2
MAX_SCROLL_WORDS = 8
MIN_MATCHED_WORDS = 4


@dataclass
class AlignmentResult:
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    matched_words: int
    score: int


def split_words(text: str) -> list[str]:
    return text.split()


def join_words(words: list[str]) -> str:
    return " ".join(words)


def word_count(text: str) -> int:
    return len(split_words(text))


def strip_terminal_punctuation(word: str) -> str:
    return word.rstrip(".?!,;:")


def normalize_word(word: str) -> str:
    return word.strip(string.punctuation).lower()


def words_match(left: str, right: str) -> bool:
    return normalize_word(left) == normalize_word(right)


def common_prefix_size(left_words: list[str], right_words: list[str]) -> int:
    size = 0
    while (
        size < len(left_words)
        and size < len(right_words)
        and words_match(left_words[size], right_words[size])
    ):
        size += 1
    return size


def common_prefix_words(left: str, right: str) -> str:
    left_words = split_words(left)
    right_words = split_words(right)
    size = common_prefix_size(left_words, right_words)
    return join_words(left_words[:size])


def remove_prefix_words(text: str, prefix: str) -> str:
    words = split_words(text)
    prefix_words = split_words(prefix)
    size = common_prefix_size(words, prefix_words)
    if size == len(prefix_words):
        return join_words(words[len(prefix_words) :])
    return text


def merge_transcript(existing: str, addition: str) -> str:
    if not addition:
        return existing
    if not existing:
        return addition

    existing_words = split_words(existing)
    addition_words = split_words(addition)
    max_overlap = min(len(existing_words), len(addition_words))
    for size in range(max_overlap, 0, -1):
        if all(
            words_match(left, right)
            for left, right in zip(existing_words[-size:], addition_words[:size])
        ):
            return join_words(existing_words + addition_words[size:])
    return join_words(existing_words + addition_words)


def align_words(left_words: list[str], right_words: list[str]) -> AlignmentResult | None:
    if not left_words or not right_words:
        return None

    rows = len(left_words) + 1
    cols = len(right_words) + 1
    scores = [[0] * cols for _ in range(rows)]
    pointers = [[None] * cols for _ in range(rows)]
    best_score = 0
    best_pos = None

    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = scores[i - 1][j - 1] + (
                MATCH_SCORE
                if words_match(left_words[i - 1], right_words[j - 1])
                else MISMATCH_SCORE
            )
            up = scores[i - 1][j] + GAP_SCORE
            left = scores[i][j - 1] + GAP_SCORE
            score = max(0, diagonal, up, left)
            scores[i][j] = score

            if score == 0:
                continue
            if score == diagonal:
                pointers[i][j] = "diag"
            elif score == up:
                pointers[i][j] = "up"
            else:
                pointers[i][j] = "left"

            if score > best_score:
                best_score = score
                best_pos = (i, j)

    if best_pos is None:
        return None

    i, j = best_pos
    left_end = i
    right_end = j
    matched_words = 0

    while i > 0 and j > 0 and scores[i][j] > 0:
        pointer = pointers[i][j]
        if pointer == "diag":
            if words_match(left_words[i - 1], right_words[j - 1]):
                matched_words += 1
            i -= 1
            j -= 1
        elif pointer == "up":
            i -= 1
        else:
            j -= 1

    return AlignmentResult(
        left_start=i,
        left_end=left_end,
        right_start=j,
        right_end=right_end,
        matched_words=matched_words,
        score=best_score,
    )


def is_scroll_alignment(
    alignment: AlignmentResult,
    left_words: list[str],
    right_words: list[str],
) -> bool:
    if alignment.matched_words < MIN_MATCHED_WORDS:
        return False
    if alignment.right_start > 2:
        return False
    if alignment.left_start <= 0 or alignment.left_start > MAX_SCROLL_WORDS:
        return False

    remaining_left = len(left_words) - alignment.left_start
    remaining_right = len(right_words) - alignment.right_start
    overlap_size = min(remaining_left, remaining_right)
    if overlap_size <= 0:
        return False

    return alignment.matched_words / overlap_size >= 0.5


def render_transcript(committed: str, active: str) -> str:
    return merge_transcript(committed, active)


def extend_with_tail(base_text: str, extension_words: list[str]) -> str:
    if not extension_words:
        return base_text
    base_words = split_words(base_text)
    if not base_words:
        return join_words(extension_words)
    base_words[-1] = strip_terminal_punctuation(base_words[-1])
    return join_words(base_words + extension_words)


def is_prefix_extension(
    alignment: AlignmentResult,
    left_words: list[str],
    right_words: list[str],
) -> bool:
    return (
        alignment.left_start == 0
        and alignment.right_start == 0
        and alignment.left_end == len(left_words)
        and alignment.matched_words == len(left_words)
        and len(right_words) >= len(left_words)
    )


def is_suffix_continuation(
    alignment: AlignmentResult,
    left_words: list[str],
    right_words: list[str],
) -> bool:
    if alignment.matched_words < MIN_MATCHED_WORDS:
        return False
    if alignment.left_end < len(left_words) - 1:
        return False
    if alignment.right_start <= 0:
        return False
    if alignment.right_end >= len(right_words):
        return False
    return True


def has_tail_extension(
    alignment: AlignmentResult,
    left_words: list[str],
    right_words: list[str],
) -> bool:
    return (
        alignment.matched_words >= MIN_MATCHED_WORDS
        and alignment.left_end >= len(left_words) - 1
        and alignment.right_end < len(right_words)
    )


def build_transcript(events: list[TranscriptEvent], no_speech_threshold: float) -> str:
    committed_text = ""
    active_text = ""
    best_reference_text = ""

    for event in events:
        if event.kind not in {"append", "reset", "final"}:
            continue
        if (
            event.no_speech_prob is not None
            and event.no_speech_prob >= no_speech_threshold
        ):
            continue
        if not event.text:
            continue

        if not active_text:
            active_text = event.text
            best_reference_text = event.text
            continue

        active_words = split_words(active_text)
        current_words = split_words(event.text)
        alignment = align_words(active_words, current_words)
        if alignment and is_prefix_extension(alignment, active_words, current_words):
            active_text = event.text
            if word_count(active_text) > word_count(best_reference_text):
                best_reference_text = active_text
            continue

        if alignment and has_tail_extension(alignment, active_words, current_words):
            active_text = extend_with_tail(
                active_text,
                current_words[alignment.right_end :],
            )
            if word_count(active_text) > word_count(best_reference_text):
                best_reference_text = active_text
            continue

        if alignment and is_scroll_alignment(alignment, active_words, current_words):
            scrolled_prefix = join_words(active_words[: alignment.left_start])
            committed_text = merge_transcript(committed_text, scrolled_prefix)
            active_text = event.text
            best_reference_text = render_transcript(committed_text, active_text)
            continue

        if alignment and is_suffix_continuation(alignment, active_words, current_words):
            active_text = extend_with_tail(
                active_text,
                current_words[alignment.right_end :],
            )
            if word_count(active_text) > word_count(best_reference_text):
                best_reference_text = active_text
            continue

        active_text = event.text
        if word_count(active_text) > word_count(best_reference_text):
            best_reference_text = active_text

    if not committed_text and word_count(best_reference_text) > word_count(active_text):
        return best_reference_text

    return render_transcript(committed_text, active_text)
