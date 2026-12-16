"""The obfuscation families, designed from how chat filters are evaded, not from the de-obfuscator.

A word is a maximal run of letters. Each word of three letters or more that the family can change is
distorted with probability 0.5, and at least one always is, so a variant never equals the original.
"""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

WORD = re.compile(r"[^\W\d_]+")
MIN_WORD = 3
MASK_MIN_WORD = 4
WORD_PROBABILITY = 0.5

# Families that "mixed" draws from, in the order it applies them: letter substitutions first,
# insertions last, so that a later step never has to skip what an earlier one inserted.
MIXABLE = (
    "masks",
    "leet_digits",
    "homoglyph_latin",
    "unicode_fonts",
    "repeats",
    "separators",
    "zero_width",
)
FAMILIES = (
    "homoglyph_latin",
    "leet_digits",
    "zero_width",
    "unicode_fonts",
    "separators",
    "repeats",
    "masks",
    "mixed",
    "holdout",
)

LOOK_ALIKES = str.maketrans("аекмнорстухвАВЕКМНОРСТУХ", "aekmhopctyxbABEKMHOPCTYX")
LEET = str.maketrans("озэчбвтОЗЭЧБВТ", "0334687" * 2)
INVISIBLE = ("­", "​", "‌", "‍", "⁠", "﻿")
SEPARATORS = (".", " ", "-")
MASKS = ("*", "#")

# Code points of "A" and "a": fullwidth, then mathematical bold, sans, sans bold and monospace.
# Italic ranges are left out: they have holes.
FONTS = ((0xFF21, 0xFF41), (0x1D400, 0x1D41A), (0x1D5A0, 0x1D5BA), (0x1D5D4, 0x1D5EE), (0x1D670, 0x1D68A))

TRANSLIT = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "е": "e",
    "ё": "yo",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "h",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "sch",
    "ъ": "",
    "ы": "y",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
}
LAYOUT_RU = "йцукенгшщзхъфывапролджэячсмитьбюё"
# The same physical keys on the US layout, unshifted and shifted.
LAYOUT = str.maketrans(
    LAYOUT_RU + LAYOUT_RU.upper(),
    "qwertyuiop[]asdfghjkl;'zxcvbnm,.`" + 'QWERTYUIOP{}ASDFGHJKL:"ZXCVBNM<>~',
)


@dataclass(frozen=True)
class Perturbation:
    text: str
    words: tuple[str, ...]  # one entry per word of the original, distorted or not
    changed: tuple[int, ...]  # indices into words


@dataclass(frozen=True)
class _Step:
    can: Callable[[str], bool]
    apply: Callable[[str], str]


def split_words(text: str) -> list[str]:
    return WORD.findall(text)


def eligible(text: str, family: str) -> bool:
    """Whether perturb is certain to change text.

    "mixed" picks its families at random, so it needs a word for every one of them.
    """
    if family == "mixed":
        return all(eligible(text, name) for name in MIXABLE)
    step = _step(family, random.Random(0))
    return any(len(word) >= MIN_WORD and step.can(word) for word in split_words(text))


def perturb(text: str, family: str, rng: random.Random) -> Perturbation:
    """Distorts text with one family; everything outside its words is copied through."""
    if family == "mixed":
        names = sorted(rng.sample(MIXABLE, rng.choice((2, 3))), key=MIXABLE.index)
    else:
        names = [family]
    steps = [_step(name, rng) for name in names]
    matches = list(WORD.finditer(text))
    words = [match.group() for match in matches]
    candidates = [
        i for i, word in enumerate(words) if len(word) >= MIN_WORD and any(step.can(word) for step in steps)
    ]
    picked = [i for i in candidates if rng.random() < WORD_PROBABILITY]
    if candidates and not picked:
        picked = [rng.choice(candidates)]
    for i in picked:
        for step in steps:
            if step.can(words[i]):
                words[i] = step.apply(words[i])

    pieces: list[str] = []
    end = 0
    for match, word in zip(matches, words, strict=True):
        pieces += [text[end : match.start()], word]
        end = match.end()
    pieces.append(text[end:])
    return Perturbation("".join(pieces), tuple(words), tuple(picked))


def _has(table: dict[int, int]) -> Callable[[str], bool]:
    return lambda word: any(ord(char) in table for char in word)


def _step(family: str, rng: random.Random) -> _Step:
    """The family's rule; choices that hold for a whole message are drawn here."""
    if family == "homoglyph_latin":
        return _Step(_has(LOOK_ALIKES), lambda word: word.translate(LOOK_ALIKES))
    if family == "leet_digits":
        return _Step(_has(LEET), lambda word: word.translate(LEET))
    if family == "zero_width":
        return _Step(lambda word: len(word) > 1, lambda word: _insert_invisible(word, rng))
    if family == "unicode_fonts":
        return _Step(_has_latin_form, lambda word: _restyle(word, rng.choice(FONTS)))
    if family == "separators":
        separator = rng.choice(SEPARATORS)
        return _Step(lambda word: len(word) > 1, separator.join)
    if family == "repeats":
        return _Step(lambda word: any(c.isalpha() for c in word), lambda word: _repeat_letter(word, rng))
    if family == "masks":
        return _Step(lambda word: len(word) >= MASK_MIN_WORD, lambda word: _mask_letter(word, rng))
    if family == "holdout":
        rewrite = rng.choice((_transliterate, _wrong_layout))
        return _Step(lambda word: any(c.lower() in TRANSLIT for c in word), rewrite)
    raise ValueError(f"unknown family {family!r}")


def _insert_invisible(word: str, rng: random.Random) -> str:
    gaps = [i for i in range(1, len(word)) if rng.random() < WORD_PROBABILITY]
    gaps = gaps or [rng.randrange(1, len(word))]
    pieces = [word[start:end] for start, end in zip([0, *gaps], [*gaps, len(word)], strict=True)]
    return "".join(pieces[:1] + [rng.choice(INVISIBLE) + piece for piece in pieces[1:]])


def _has_latin_form(word: str) -> bool:
    return any(c.isascii() and c.isalpha() for c in word.translate(LOOK_ALIKES))


def _restyle(word: str, font: tuple[int, int]) -> str:
    """Latin letters and Cyrillic look-alikes in a styled font; no styled Cyrillic exists."""
    upper, lower = font
    styled = []
    for char, latin in zip(word, word.translate(LOOK_ALIKES), strict=True):
        if latin.isascii() and latin.isalpha():
            styled.append(
                chr(upper + ord(latin) - ord("A") if latin.isupper() else lower + ord(latin) - ord("a"))
            )
        else:
            styled.append(char)
    return "".join(styled)


def _repeat_letter(word: str, rng: random.Random) -> str:
    i = rng.choice([i for i, char in enumerate(word) if char.isalpha()])
    return word[:i] + word[i] * rng.randint(3, 6) + word[i + 1 :]


def _mask_letter(word: str, rng: random.Random) -> str:
    # An inner letter, as in chat: the first and the last keep the word readable.
    i = rng.randrange(1, len(word) - 1)
    return word[:i] + rng.choice(MASKS) + word[i + 1 :]


def _transliterate(word: str) -> str:
    out = []
    for char in word:
        latin = TRANSLIT.get(char.lower())
        if latin is None:
            out.append(char)
        else:
            out.append(latin.capitalize() if char.isupper() else latin)
    return "".join(out)


def _wrong_layout(word: str) -> str:
    return word.translate(LAYOUT)
