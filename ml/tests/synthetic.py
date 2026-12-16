from collections.abc import Sequence
from pathlib import Path

ADJECTIVES = (
    "тихий",
    "жёлтый",
    "старый",
    "новый",
    "быстрый",
    "ранний",
    "дальний",
    "светлый",
    "тёмный",
    "пустой",
)
NOUNS = ("дом", "лес", "город", "мост", "сад", "двор", "порт", "рынок", "пляж", "вокзал")
PLACES = ("утром", "вечером", "зимой", "летом", "сегодня")

CLASS_WORDS = {
    "NORMAL": ("погода", "магазин", "автобус", "праздник"),
    "INSULT": ("урод", "дебил", "тупица", "кретин"),
    "THREAT": ("убью", "зарежу", "закопаю", "пристрелю"),
    "OBSCENITY": ("изнасилую", "надругаюсь", "домогаться", "растлить"),
}


def phrase(index: int) -> str:
    adjective = ADJECTIVES[index % len(ADJECTIVES)]
    noun = NOUNS[(index // len(ADJECTIVES)) % len(NOUNS)]
    place = PLACES[(index // (len(ADJECTIVES) * len(NOUNS))) % len(PLACES)]
    return f"{adjective} {noun} {place}"


def labeled_line(index: int, labels: Sequence[str]) -> str:
    words = " ".join(CLASS_WORDS[label][index % 4] for label in labels)
    head = ",".join(f"__label__{label}" for label in labels)
    return f"{head} {phrase(index)} {words}"


def synthetic_lines(counts: Sequence[tuple[tuple[str, ...], int]]) -> list[str]:
    """Lines with unique normalized texts: each line gets its own phrase index."""
    lines: list[str] = []
    index = 0
    for labels, count in counts:
        for _ in range(count):
            lines.append(labeled_line(index, labels))
            index += 1
    return lines


SMALL_DATASET: tuple[tuple[tuple[str, ...], int], ...] = (
    (("NORMAL",), 120),
    (("INSULT",), 40),
    (("THREAT",), 20),
    (("OBSCENITY",), 15),
    (("INSULT", "THREAT"), 12),
    (("INSULT", "OBSCENITY"), 4),
    (("OBSCENITY", "THREAT"), 3),
)

SMOKE_DATASET: tuple[tuple[tuple[str, ...], int], ...] = (
    (("NORMAL",), 110),
    (("INSULT",), 40),
    (("THREAT",), 25),
    (("OBSCENITY",), 25),
)


def write_raw(path: Path, lines: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path
