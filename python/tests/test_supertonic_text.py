"""Tests for Supertonic text preparation."""

from __future__ import annotations

import pytest

from mlx_worker.supertonic.number_words import spell_numbers
from mlx_worker.supertonic.text import (
    CharacterTokenizer,
    guess_language,
    normalize_text,
    split_text,
)


def _tokenizer(alphabet: str) -> CharacterTokenizer:
    index = [-1] * 0x10000
    for character in alphabet:
        index[ord(character)] = ord(character)
    return CharacterTokenizer(index)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Cuộc họp dời sang thứ Năm.", "vi"),
        ("会議は木曜日です。", "ja"),
        ("회의는 목요일입니다.", "ko"),
        ("The café meeting is on Thursday.", None),
    ],
)
def test_guesses_languages_with_their_own_letters(
    text: str, language: str | None
) -> None:
    assert guess_language(text) == language


def test_split_keeps_short_paragraphs_whole() -> None:
    text = "Hello Dana. See you soon.\r\n\r\nBest regards"

    assert split_text(text, 300) == ["Hello Dana. See you soon.", "Best regards"]


def test_split_prefers_sentences_and_keeps_abbreviations() -> None:
    text = "Dr. Rivera agreed to it. We start on Monday."

    assert split_text(text, 30) == ["Dr. Rivera agreed to it.", "We start on Monday."]


def test_split_japanese_sentences_without_spaces() -> None:
    assert split_text("会議です。予算を送ってください。", 12) == [
        "会議です。",
        "予算を送ってください。",
    ]


def test_split_falls_back_to_clauses_words_and_characters() -> None:
    assert split_text("one two, three four", 10) == ["one two,", "three four"]
    assert split_text("one two three", 8) == ["one two", "three"]
    assert split_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]


@pytest.mark.parametrize("limit", [7, 40, 90])
def test_split_respects_the_limit_and_loses_no_letter(limit: int) -> None:
    text = "Em đồng ý, nhưng cần thêm hai ngày. Cảm ơn anh!\n\n長い文章です。はい、そうです。"

    chunks = split_text(text, limit)

    assert all(0 < len(chunk) <= limit for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_split_of_blank_text_is_empty() -> None:
    assert split_text(" \n\n \n", 300) == []


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("Thanks 🎉 a lot", "Thanks a lot."),
        ("“Yes” — he said ,ok", '"Yes" - he said,ok.'),
        ("a_b/c [d] <en>", "a b c d en."),
        ("終わり。", "終わり。"),
        ("dana@example.com", "dana at example.com."),
        ("500₫", "500 đồng."),
    ],
)
def test_normalize_matches_the_training_text(text: str, normalized: str) -> None:
    import unicodedata

    assert unicodedata.normalize("NFC", normalize_text(text)) == normalized


def test_normalize_decomposes_accents() -> None:
    assert normalize_text("ế.") == "e\u0302\u0301."


def test_tokenizer_wraps_text_in_language_tags() -> None:
    tokenizer = _tokenizer("<>/.envaHi")

    assert "".join(map(chr, tokenizer.encode("Hi", "en"))) == "<en>Hi.</en>"
    assert "".join(map(chr, tokenizer.encode("Hi", None))) == "<na>Hi.</na>"


def test_tokenizer_drops_unknown_characters() -> None:
    tokenizer = _tokenizer("<>/.enHi")

    assert "".join(map(chr, tokenizer.encode("H\u4e00i\U00020000", "en"))) == (
        "<en>Hi.</en>"
    )


def test_tokenizer_returns_nothing_for_unspeakable_text() -> None:
    tokenizer = _tokenizer("<>/.en!")

    assert tokenizer.encode("🎉 !!!", "en") == []


@pytest.mark.parametrize(
    ("text", "spelled"),
    [
        ("12.450.000 đồng", "mười hai triệu bốn trăm năm mươi nghìn đồng"),
        ("12,450 và 12.450", "mười hai nghìn bốn trăm năm mươi và " * 2),
        ("8,5%", "tám phẩy năm phần trăm"),
        ("1.234,5", "một nghìn hai trăm ba mươi bốn phẩy năm"),
        ("0.125", "không phẩy một hai năm"),
        (
            "ngày 14/3/2027",
            "ngày mười bốn tháng ba năm hai nghìn không trăm hai mươi bảy",
        ),
        ("2027-03-14", "mười bốn tháng ba năm hai nghìn không trăm hai mươi bảy"),
        ("15:30", "mười lăm giờ ba mươi"),
        ("8:00", "tám giờ"),
        ("$20", "hai mươi đô la"),
        ("500₫", "năm trăm đồng"),
        ("-5", "âm năm"),
        ("0, 10, 21, 24, 55", "không, mười, hai mươi mốt, hai mươi bốn, năm mươi lăm"),
        ("105 1005", "một trăm linh năm một nghìn không trăm linh năm"),
        ("2.000.000.000", "hai tỷ"),
        ("0901", "không chín không một"),
        ("Q3 và AB12.5", "Q3 và AB12.5"),
    ],
)
def test_spells_vietnamese_numbers(text: str, spelled: str) -> None:
    assert spell_numbers(text, "vi") == spelled.removesuffix(" và ")


@pytest.mark.parametrize(
    ("text", "spelled"),
    [
        ("12,450円", "一万二千四百五十円"),
        ("１２，４５０円", "一万二千四百五十円"),
        ("¥10,000,000", "一千万円"),
        ("320万円", "三百二十万円"),
        ("2027年3月14日", "二千二十七年三月十四日"),
        ("2027/3/14", "二千二十七年三月十四日"),
        ("3/14", "三月十四日"),
        ("17:30", "十七時三十分"),
        ("8.5%", "八点五パーセント"),
        ("0と1000と11111", "ゼロと千と一万千百十一"),
        ("100000000", "一億"),
    ],
)
def test_spells_japanese_numbers(text: str, spelled: str) -> None:
    assert spell_numbers(text, "ja") == spelled


@pytest.mark.parametrize(
    ("text", "spelled"),
    [
        ("$12,450.75", "twelve thousand four hundred fifty point seven five dollars"),
        ("1,000,016", "one million sixteen"),
        ("1,200 in 1999", "one thousand two hundred in 1999"),
        ("2,027", "two thousand twenty-seven"),
        ("345,000", "three hundred forty-five thousand"),
        ("$3.2 million", "3 point two million dollars"),
        ("$450K", "450 thousand dollars"),
        ("8.5%", "8 point five percent"),
        ("March 14, 2027", "March 14, 2027"),
        ("2027-03-14", "March 14, 2027"),
        ("5:30 PM", "5:30 PM"),
        ("9:05 and 9:00", "9 oh 5 and 9 o'clock"),
        ("3/14", "3/14"),
        ("Q3", "Q3"),
    ],
)
def test_spells_large_english_numbers(text: str, spelled: str) -> None:
    assert spell_numbers(text, "en") == spelled


def test_scale_words_stay_next_to_their_number() -> None:
    assert spell_numbers("$3,2 triệu", "vi") == "ba phẩy hai triệu đô la"
    assert spell_numbers("¥320万", "ja") == "三百二十万円"


@pytest.mark.parametrize("text", ["99/99/2027", "25:99"])
def test_impossible_dates_and_times_are_not_read_as_such(text: str) -> None:
    spelled = spell_numbers(text, "vi")

    assert "tháng" not in spelled
    assert "giờ" not in spelled


def test_identifiers_are_read_digit_by_digit() -> None:
    assert spell_numbers("1234567890123", "ja") == "一二三四五六七八九〇一二三"


@pytest.mark.parametrize("language", ["fr", None])
def test_other_languages_keep_their_digits(language: str | None) -> None:
    assert spell_numbers("$12,450.75 on 3/14", language) == "$12,450.75 on 3/14"
