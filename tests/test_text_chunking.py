"""tests for src/speech/text_chunking.py (pure stdlib, no providers)."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "text_chunking",
    pathlib.Path(__file__).parent.parent / "src" / "speech" / "text_chunking.py",
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
split_text_for_tts = _module.split_text_for_tts


def test_short_text_is_one_chunk():
    assert split_text_for_tts("Ciao, come stai?") == ["Ciao, come stai?"]


def test_empty_text():
    assert split_text_for_tts("") == []
    assert split_text_for_tts("   \n ") == []


def test_long_text_splits_on_sentences_within_limit():
    text = " ".join(f"Questa è la frase numero {i} della risposta." for i in range(30))
    chunks = split_text_for_tts(text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # no words lost or reordered
    assert " ".join(chunks) == text


def test_single_long_sentence_splits_on_words():
    text = "parola " * 100
    chunks = split_text_for_tts(text.strip(), max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks) == text.strip()


def test_single_long_word_is_hard_split():
    chunks = split_text_for_tts("a" * 300, max_chars=100)
    assert chunks == ["a" * 100] * 3


def test_first_chunk_is_short_enough_for_fast_first_audio():
    text = "Prima frase breve. " + " ".join(
        f"Poi arriva la frase {i} con altro contenuto da sintetizzare." for i in range(20)
    )
    chunks = split_text_for_tts(text)
    assert len(chunks[0]) <= 280
    assert chunks[0].startswith("Prima frase breve.")
