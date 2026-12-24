"""Text preparation for Supertonic 3."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

LANGUAGES = (
    "ar",
    "bg",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "fi",
    "fr",
    "hi",
    "hr",
    "hu",
    "id",
    "it",
    "ja",
    "ko",
    "lt",
    "lv",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "tr",
    "uk",
    "vi",
)
"""ISO 639-1 codes the model was trained on."""

UNKNOWN_LANGUAGE = "na"

_JAPANESE = re.compile("[\u3040-\u30ff\u3400-\u9fff]")
_KOREAN = re.compile("[\uac00-\ud7af]")
_VIETNAMESE = re.compile("[\u01a0\u01a1\u01af\u01b0\u1ea0-\u1ef9]")


@dataclass(frozen=True)
class Pacing:
    """How a language is read aloud.

    Attributes:
        max_chars: Longest chunk spoken in one pass.
        speed: Factor by which speech is faster than the predicted duration.
    """

    max_chars: int
    speed: float


DEFAULT_PACING = Pacing(max_chars=300, speed=1.05)
LANGUAGE_PACING = {
    "ja": Pacing(max_chars=120, speed=1.05),
    "ko": Pacing(max_chars=120, speed=1.05),
    "vi": Pacing(max_chars=90, speed=1.55),
}
"""Vietnamese is short and fast, because the model stutters and skips words in
long or slow Vietnamese speech."""


def guess_language(text: str) -> str | None:
    """Return the language that a text's letters give away.

    Args:
        text: Text in an unknown language.

    Returns:
        ``ja``, ``ko``, ``vi``, or ``None`` for any other language.
    """

    text = unicodedata.normalize("NFC", text)
    for language, letters in (
        ("ja", _JAPANESE),
        ("ko", _KOREAN),
        ("vi", _VIETNAMESE),
    ):
        if letters.search(text):
            return language
    return None


_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_ABBREVIATIONS = (
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Prof.",
    "Sr.",
    "Jr.",
    "Ph.D.",
    "etc.",
    "e.g.",
    "i.e.",
    "vs.",
    "Inc.",
    "Ltd.",
    "Co.",
    "Corp.",
    "St.",
    "Ave.",
    "Blvd.",
)
_SENTENCE_BREAK = re.compile(
    "".join(f"(?<!{re.escape(word)})" for word in _ABBREVIATIONS)
    + r"(?<!\b[A-Z]\.)(?<=[.!?])\s+|(?<=[。！？])\s*"
)
_CLAUSE_BREAK = re.compile(r"(?<=[,;:])\s+|(?<=[、，；：])\s*")
_WORD_BREAK = re.compile(r"\s+")

_EMOJI = re.compile("[\U0001f1e6-\U0001f1ff\U0001f300-\U0001faff\u2600-\u27bf]+")
_REPLACEMENTS = str.maketrans(
    {
        "–": "-",
        "‑": "-",
        "—": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "`": "'",
        **dict.fromkeys("_[]|/#→←<>", " "),
        **dict.fromkeys("♥☆♡©\\", ""),
        "@": " at ",
        "₫": " đồng",
    }
)
_EXPANSIONS = (("e.g.,", "for example, "), ("i.e.,", "that is, "))
_SPACE_BEFORE_PUNCTUATION = re.compile(r" (?=[,.!?;:'])")
_REPEATED_QUOTE = re.compile(r"([\"'])\1+")
_CLOSING_CHARACTERS = tuple(".!?;:,'\")]}。」』】〉》›»")


def split_text(text: str, max_chars: int) -> list[str]:
    """Split a text into chunks the model can speak in one pass.

    Chunks end at a paragraph or sentence where possible, then at a clause,
    then at a word, and only then inside a word.

    Args:
        text: Text of any length.
        max_chars: Longest allowed chunk.

    Returns:
        Non-empty chunks in reading order.
    """

    text = unicodedata.normalize("NFC", text)
    chunks = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        chunks.extend(_pack(paragraph, max_chars, (_SENTENCE_BREAK, _CLAUSE_BREAK)))
    return chunks


def _pack(text: str, limit: int, breaks: tuple[re.Pattern[str], ...]) -> Iterator[str]:
    chunk = ""
    for piece in _pieces(text, limit, breaks):
        joined = f"{chunk} {piece}" if chunk else piece
        if len(joined) <= limit:
            chunk = joined
            continue
        yield chunk
        chunk = piece
    if chunk:
        yield chunk


def _pieces(
    text: str, limit: int, breaks: tuple[re.Pattern[str], ...]
) -> Iterator[str]:
    first, *rest = breaks or (_WORD_BREAK,)
    for piece in filter(None, map(str.strip, first.split(text))):
        if len(piece) <= limit:
            yield piece
        elif breaks:
            yield from _pack(piece, limit, tuple(rest))
        else:
            yield from (piece[i : i + limit] for i in range(0, len(piece), limit))


def normalize_text(text: str) -> str:
    """Rewrite a chunk the way the model's training text was written.

    Args:
        text: One chunk of :func:`split_text`.

    Returns:
        Decomposed text without emoji or markup characters that ends in
        punctuation.
    """

    text = _EMOJI.sub("", unicodedata.normalize("NFKD", text))
    text = text.translate(_REPLACEMENTS)
    for expression, spoken in _EXPANSIONS:
        text = text.replace(expression, spoken)
    text = _SPACE_BEFORE_PUNCTUATION.sub("", " ".join(text.split()))
    text = _REPEATED_QUOTE.sub(r"\1", text)
    return text if text.endswith(_CLOSING_CHARACTERS) else f"{text}."


class CharacterTokenizer:
    """Maps characters to model ids.

    Args:
        index: Id per Unicode code point, negative for unknown characters.
    """

    def __init__(self, index: list[int]) -> None:
        self._index = index

    def encode(self, text: str, language: str | None) -> list[int]:
        """Return the ids of a chunk inside its language tags.

        Args:
            text: One chunk of :func:`split_text`.
            language: One of :data:`LANGUAGES`, or ``None`` when unknown.

        Returns:
            The ids, or an empty list when the chunk has no letter or digit
            the model knows.
        """

        known = "".join(c for c in normalize_text(text) if self._id(c) >= 0)
        if not any(c.isalnum() for c in known):
            return []
        tag = language or UNKNOWN_LANGUAGE
        return [self._id(c) for c in f"<{tag}>{known}</{tag}>"]

    def _id(self, character: str) -> int:
        code_point = ord(character)
        return self._index[code_point] if code_point < len(self._index) else -1
