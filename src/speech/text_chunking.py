"""
split long text into sentence-sized chunks for tts synthesis.

synthesizing a whole long llm response in one call delays the first audio
until the provider has processed all of it. feeding the provider one chunk
at a time lets playback start after the first chunk while the rest is still
being synthesized.
"""
import re
from typing import List

# sentence boundary: end punctuation followed by whitespace.
# abbreviations like "e.g. this" will split early, which is harmless for tts:
# the chunk is simply shorter.
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")

DEFAULT_MAX_CHARS = 280


def split_text_for_tts(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> List[str]:
    """
    split `text` into chunks of at most `max_chars` characters.

    chunks break on sentence boundaries when possible; a single sentence
    longer than `max_chars` is split on word boundaries, and a single word
    longer than `max_chars` is hard-split. short text is returned as one
    chunk, unchanged apart from surrounding whitespace.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for sentence in _SENTENCE_RE.split(text):
        for piece in _split_long_sentence(sentence, max_chars):
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= max_chars:
                current = f"{current} {piece}"
            else:
                flush()
                current = piece
    flush()
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    pieces: List[str] = []
    current = ""
    for word in sentence.split(" "):
        while len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces
