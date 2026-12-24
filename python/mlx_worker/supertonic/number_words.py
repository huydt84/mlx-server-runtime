"""Writes numbers as words in the languages whose digits the model misreads."""

from __future__ import annotations

import calendar
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

MAX_SPELLED_DIGITS = 12
"""Longer digit runs are identifiers, which are read digit by digit."""

YEARS = range(1900, 2100)

_NUMBER = r"\d+(?:[.,]\d+)*"
_ISO_DATE = re.compile(r"(?<![\d/-])(\d{4})([-/])(\d{1,2})\2(\d{1,2})(?![\d/-])")
_DAY_FIRST_DATE = re.compile(
    r"(?<![\d/.-])(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?![\d/-])"
)
_SHORT_DATE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])")
_CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::\d{2})?(?![\d:])")
_PERCENT = re.compile(rf"({_NUMBER})\s*%")
_SCALE_WORD = r"\s*(?:thousand|million|billion|nghìn|ngàn|triệu|tỷ|[千百]?万|億)"
_CURRENCY_BEFORE = re.compile(rf"([$€¥₫])\s*({_NUMBER})({_SCALE_WORD}|[KMB]\b)?")
_CURRENCY_AFTER = re.compile(rf"({_NUMBER})\s*([$€¥₫])")
_MINUS = re.compile(r"(?<!\S)[-−](?=\d)")
_FREE_NUMBER = re.compile(rf"(?<![A-Za-z0-9])(?<![A-Za-z0-9][.,]){_NUMBER}")


@dataclass(frozen=True)
class NumberReader:
    """The number words of one language.

    Attributes:
        integer: Words of a non-negative integer.
        digits: Words of a digit sequence read one by one.
        decimal: Joins the words of the whole part and the fraction digits.
        date: Words of a year (or ``None``), month and day.
        clock: Words of an hour and a minute.
        percent: Follows the number of a percentage.
        currencies: Follows an amount, by currency symbol.
        minus: Precedes a negative number.
        scale_letters: Words for the letter after an amount like ``$5M``.
        slash_dates: Order of month and day in dates like ``3/14``, or
            ``None`` when readers disagree and the date stays as written.
        keeps_years: Whether four digits that can be a year stay as written.
    """

    integer: Callable[[int], str]
    digits: Callable[[str], str]
    decimal: Callable[[str, str], str]
    date: Callable[[int | None, int, int], str]
    clock: Callable[[int, int], str]
    percent: str
    currencies: dict[str, str]
    minus: str
    scale_letters: dict[str, str]
    slash_dates: Literal["month-day", "day-month"] | None
    keeps_years: bool = False

    def rewrite(self, text: str) -> str:
        """Return ``text`` with its numbers as words, except in codes like Q3."""

        text = _ISO_DATE.sub(lambda m: self._date(m, m[1], m[3], m[4]), text)
        if self.slash_dates is not None:
            text = _DAY_FIRST_DATE.sub(lambda m: self._date(m, m[4], m[3], m[1]), text)
            text = _SHORT_DATE.sub(self._short_date, text)
        text = _CLOCK.sub(self._clock, text)
        text = _CURRENCY_BEFORE.sub(self._amount, text)
        text = _CURRENCY_AFTER.sub(lambda m: m[1] + self.currencies[m[2]], text)
        text = _PERCENT.sub(lambda m: m[1] + self.percent, text)
        text = _MINUS.sub(self.minus, text)
        return _FREE_NUMBER.sub(lambda m: self._number(m[0]), text)

    def _date(self, match: re.Match[str], year: str, month: str, day: str) -> str:
        if not _is_date(int(month), int(day)):
            return match[0]
        return self.date(int(year), int(month), int(day))

    def _short_date(self, match: re.Match[str]) -> str:
        first, second = int(match[1]), int(match[2])
        month, day = (
            (first, second) if self.slash_dates == "month-day" else (second, first)
        )
        return self.date(None, month, day) if _is_date(month, day) else match[0]

    def _amount(self, match: re.Match[str]) -> str:
        scale = match[3] or ""
        scale = self.scale_letters.get(scale, scale)
        return match[2] + scale + self.currencies[match[1]]

    def _clock(self, match: re.Match[str]) -> str:
        hour, minute = int(match[1]), int(match[2])
        return self.clock(hour, minute) if hour < 25 and minute < 60 else match[0]

    def _number(self, number: str) -> str:
        if self.keeps_years and number.isdigit() and int(number) in YEARS:
            return number
        whole, fraction = _split_decimal(number)
        if len(whole) > MAX_SPELLED_DIGITS or (len(whole) > 1 and whole[0] == "0"):
            words = self.digits(whole)
        else:
            words = self.integer(int(whole))
        return self.decimal(words, self.digits(fraction)) if fraction else words


def spell_numbers(text: str, language: str | None) -> str:
    """Write the numbers of a text as words where the model needs it.

    Args:
        text: Text with digits, dates, times, percentages or amounts.
        language: ISO 639-1 code, or ``None`` when unknown.

    Returns:
        The rewritten text, or ``text`` itself for a language whose digits the
        model reads well.
    """

    reader = _READERS.get(language or "")
    if reader is None:
        return text
    return reader.rewrite(_ascii_digits(text))


def _ascii_digits(text: str) -> str:
    return "".join(
        unicodedata.normalize("NFKC", c) if "\uff01" <= c <= "\uff5e" else c
        for c in text
    )


def _is_date(month: int, day: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= 31


def _split_decimal(number: str) -> tuple[str, str]:
    """Return the whole and fraction digits of a written number.

    The last separator starts a fraction unless three digits follow it, and
    the separator that groups thousands never does.
    """

    parts = re.split("[.,]", number)
    separators = re.findall("[.,]", number)
    if not separators:
        return number, ""
    grouped = all(len(part) == 3 for part in parts[1:-1]) and 1 <= len(parts[0]) <= 3
    mixed = len(set(separators)) == 2
    if grouped and len(parts[-1]) == 3 and not mixed and parts[0] != "0":
        return "".join(parts), ""
    return "".join(parts[:-1]), parts[-1]


_EN_SMALL = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS = (
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_EN_SCALES = ("", " thousand", " million", " billion")
_EN_FAMILIAR = 1000


def _english_integer(number: int) -> str:
    """Return words for a large number, and digits for a small one."""

    if number < _EN_FAMILIAR:
        return str(number)
    groups = []
    for scale in _EN_SCALES:
        number, group = divmod(number, 1000)
        if group:
            groups.append(_english_group(group) + scale)
    return " ".join(reversed(groups))


def _english_group(group: int) -> str:
    hundreds, rest = divmod(group, 100)
    words = [f"{_EN_SMALL[hundreds]} hundred"] if hundreds else []
    if rest >= 20:
        tens, units = divmod(rest, 10)
        tail = f"-{_EN_SMALL[units]}" if units else ""
        words.append(_EN_TENS[tens - 2] + tail)
    elif rest:
        words.append(_EN_SMALL[rest])
    return " ".join(words)


def _english_date(year: int | None, month: int, day: int) -> str:
    words = f"{calendar.month_name[month]} {day}"
    return words if year is None else f"{words}, {year}"


def _english_clock(hour: int, minute: int) -> str:
    if minute == 0:
        return f"{hour} o'clock"
    return f"{hour} oh {minute}" if minute < 10 else f"{hour}:{minute}"


_VI_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_VI_SCALES = ("", " nghìn", " triệu", " tỷ")


def _vietnamese_integer(number: int) -> str:
    if number == 0:
        return _VI_DIGITS[0]
    groups = []
    for scale in _VI_SCALES:
        number, group = divmod(number, 1000)
        if group:
            groups.append(_vietnamese_group(group, leading=number == 0) + scale)
    return " ".join(reversed(groups))


def _vietnamese_group(group: int, *, leading: bool) -> str:
    hundreds, rest = divmod(group, 100)
    tens, units = divmod(rest, 10)
    words = [] if leading and not hundreds else [_VI_DIGITS[hundreds], "trăm"]
    if tens == 1:
        words.append("mười")
    elif tens:
        words += [_VI_DIGITS[tens], "mươi"]
    elif units and words:
        words.append("linh")
    if units == 1 and tens > 1:
        words.append("mốt")
    elif units == 5 and tens:
        words.append("lăm")
    elif units:
        words.append(_VI_DIGITS[units])
    return " ".join(words)


def _vietnamese_date(year: int | None, month: int, day: int) -> str:
    words = f"{_vietnamese_integer(day)} tháng {_vietnamese_integer(month)}"
    return words if year is None else f"{words} năm {_vietnamese_integer(year)}"


def _vietnamese_clock(hour: int, minute: int) -> str:
    words = f"{_vietnamese_integer(hour)} giờ"
    return f"{words} {_vietnamese_integer(minute)}" if minute else words


_JA_DIGITS = "〇一二三四五六七八九"
_JA_UNITS = ("", "十", "百", "千")
_JA_SCALES = ("", "万", "億")


def _japanese_integer(number: int) -> str:
    if number == 0:
        return "ゼロ"
    groups = []
    for scale in _JA_SCALES:
        number, group = divmod(number, 10_000)
        if group:
            groups.append(_japanese_group(group, scaled=bool(scale)) + scale)
    return "".join(reversed(groups))


def _japanese_group(group: int, *, scaled: bool) -> str:
    words = ""
    for power in (3, 2, 1, 0):
        digit = group // 10**power % 10
        silent_one = digit == 1 and 0 < power and not (scaled and power == 3)
        if digit:
            words += ("" if silent_one else _JA_DIGITS[digit]) + _JA_UNITS[power]
    return words


def _japanese_date(year: int | None, month: int, day: int) -> str:
    words = f"{_japanese_integer(month)}月{_japanese_integer(day)}日"
    return words if year is None else f"{_japanese_integer(year)}年{words}"


def _japanese_clock(hour: int, minute: int) -> str:
    words = f"{_japanese_integer(hour)}時"
    return f"{words}{_japanese_integer(minute)}分" if minute else words


_READERS = {
    "en": NumberReader(
        integer=_english_integer,
        digits=lambda digits: " ".join(_EN_SMALL[int(d)] for d in digits),
        decimal=lambda whole, fraction: f"{whole} point {fraction}",
        date=_english_date,
        clock=_english_clock,
        percent=" percent",
        currencies={"$": " dollars", "€": " euros", "¥": " yen", "₫": " dong"},
        minus="minus ",
        scale_letters={"K": " thousand", "M": " million", "B": " billion"},
        slash_dates=None,
        keeps_years=True,
    ),
    "vi": NumberReader(
        integer=_vietnamese_integer,
        digits=lambda digits: " ".join(_VI_DIGITS[int(d)] for d in digits),
        decimal=lambda whole, fraction: f"{whole} phẩy {fraction}",
        date=_vietnamese_date,
        clock=_vietnamese_clock,
        percent=" phần trăm",
        currencies={"$": " đô la", "€": " euro", "¥": " yên", "₫": " đồng"},
        minus="âm ",
        scale_letters={"K": " nghìn", "M": " triệu", "B": " tỷ"},
        slash_dates="day-month",
    ),
    "ja": NumberReader(
        integer=_japanese_integer,
        digits=lambda digits: "".join(_JA_DIGITS[int(d)] for d in digits),
        decimal=lambda whole, fraction: f"{whole}点{fraction}",
        date=_japanese_date,
        clock=_japanese_clock,
        percent="パーセント",
        currencies={"$": "ドル", "€": "ユーロ", "¥": "円", "₫": "ドン"},
        minus="マイナス",
        scale_letters={"K": "千", "M": "百万", "B": "十億"},
        slash_dates="month-day",
    ),
}
