"""Lightweight Russian number and measurement normalization for Silero."""
from __future__ import annotations

import re


# Unit forms for one, two to four, five to twenty, and decimal values.
_UNITS = {
    "celsius": ("градус Цельсия", "градуса Цельсия", "градусов Цельсия"),
    "fahrenheit": ("градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта"),
    "degree": ("градус", "градуса", "градусов"),
    "percent": ("процент", "процента", "процентов"),
    "hpa": ("гектопаскаль", "гектопаскаля", "гектопаскалей"),
    "mmhg": ("миллиметр ртутного столба", "миллиметра ртутного столба", "миллиметров ртутного столба"),
    "kpa": ("килопаскаль", "килопаскаля", "килопаскалей"),
    "mbar": ("миллибар", "миллибара", "миллибаров"),
    "ppm": ("часть на миллион", "части на миллион", "частей на миллион"),
    "speed": ("метр в секунду", "метра в секунду", "метров в секунду"),
}
_NUMBER = re.compile(
    r"(?<![0-9])(?P<sign>[+\-−])?(?P<whole>[0-9]+)"
    r"(?:[.,](?P<fraction>[0-9]+))?"
    r"(?:[ \t]*(?:(?P<celsius>°[ \t]*[cс])|(?P<fahrenheit>°[ \t]*[fф])"
    r"|(?P<degree>°)(?![a-zа-яё])|(?P<percent>%)"
    r"|(?P<hpa>гпа|hpa)|(?P<kpa>кпа|kpa)"
    r"|(?P<mmhg>мм[ \t]*рт\.?[ \t]*ст|mmhg)"
    r"|(?P<mbar>мбар|mbar)|(?P<ppm>ppm)|(?P<speed>м/с|m/s))"
    r"(?![a-zа-яё]))?",
    re.IGNORECASE,
)
_DENOMINATORS = (
    ("десятая", "десятых"),
    ("сотая", "сотых"),
    ("тысячная", "тысячных"),
    ("десятитысячная", "десятитысячных"),
    ("стотысячная", "стотысячных"),
    ("миллионная", "миллионных"),
)


def _plural_index(n: int) -> int:
    if 11 <= n % 100 <= 14:
        return 2
    if n % 10 == 1:
        return 0
    if 2 <= n % 10 <= 4:
        return 1
    return 2


def normalize_silero_numbers(text: str) -> str:
    """Expand signed integers, decimals and common sensor units into speech.

    This is deliberately not a full Russian morphological or date parser.
    It uses nominative cardinal numbers and preserves decimal precision.
    """
    if not _NUMBER.search(text):
        return text
    from num2words import num2words

    def words(n: int, gender: str = "m") -> str:
        return num2words(n, lang="ru", gender=gender)

    def convert(match: re.Match[str]) -> str:
        whole = int(match["whole"])
        fraction = match["fraction"]
        unit = next((name for name in _UNITS if match[name] is not None), None)
        sign = {"-": "минус ", "−": "минус ", "+": "плюс "}.get(match["sign"], "")
        if fraction is None:
            result = words(whole, "f" if unit == "ppm" else "m")
            index = _plural_index(whole)
        else:
            if len(fraction) <= len(_DENOMINATORS):
                numerator = int(fraction)
                whole_form = "целая" if _plural_index(whole) == 0 else "целых"
                denominator = _DENOMINATORS[len(fraction) - 1][0 if _plural_index(numerator) == 0 else 1]
                result = f"{words(whole, 'f')} {whole_form} {words(numerator, 'f')} {denominator}"
            else:
                result = words(whole) + " запятая " + " ".join(words(int(digit)) for digit in fraction)
            index = 1  # decimal quantities govern the genitive singular
        if unit is not None:
            result += " " + _UNITS[unit][index]
        return sign + result

    return _NUMBER.sub(convert, text)
