"""Robustness of the profanity lexicon to obfuscation, not its recall.

OK.ru has no profanity labels. The reference set is the test messages in which the lexicon finds
profanity in the clean text; the question is in how many of their obfuscated variants it still finds
some. A variant need not have the profane word distorted, so the rates are also given over the variants
in which it was.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmarks.adversarial.generate import variant
from benchmarks.adversarial.perturb import FAMILIES, eligible, perturb, split_words
from benchmarks.deobf import has_profanity


def corpus_lines(paths: Sequence[Path]) -> list[str]:
    lines = [line for path in paths for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line.strip() and not line.startswith("#")]


def _share(hits: int, total: int) -> float | None:
    return hits / total if total else None


def measure_profanity(
    binary: Path, texts: Mapping[str, str], clean_corpora: Sequence[Path], seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """texts maps message ids to raw test messages. Returns the report section and per-family counts.

    Raises ValueError when the lexicon finds nothing in texts.
    """
    ids = list(texts)
    reference = [
        key for key, found in zip(ids, has_profanity(binary, [texts[k] for k in ids]), strict=True) if found
    ]
    if not reference:
        raise ValueError("no reference messages: the lexicon finds nothing in the clean texts")

    words = [(key, i, word) for key in reference for i, word in enumerate(split_words(texts[key]))]
    profane_words: dict[str, set[int]] = {key: set() for key in reference}
    for (key, i, _), found in zip(words, has_profanity(binary, [w for _, _, w in words]), strict=True):
        if found:
            profane_words[key].add(i)

    by_family: dict[str, dict[str, float]] = {}
    detail: dict[str, dict[str, Any]] = {}
    totals = {"n": 0, "raw": 0, "deobf": 0}
    for family in FAMILIES:
        keys = [key for key in reference if eligible(texts[key], family)]
        if not keys:
            continue
        variants = [perturb(texts[key], family, variant(texts[key], key, family, seed)) for key in keys]
        obfuscated = [v.text for v in variants]
        raw = has_profanity(binary, obfuscated, normalized=False)
        deobf = has_profanity(binary, obfuscated)
        hit = [bool(profane_words[key] & set(v.changed)) for key, v in zip(keys, variants, strict=True)]
        n_hit = sum(hit)
        by_family[family] = {"raw": sum(raw) / len(keys), "deobf": sum(deobf) / len(keys)}
        detail[family] = {
            "n": len(keys),
            "n_profane_word_changed": n_hit,
            "raw_when_changed": _share(sum(r for r, h in zip(raw, hit, strict=True) if h), n_hit),
            "deobf_when_changed": _share(sum(d for d, h in zip(deobf, hit, strict=True) if h), n_hit),
        }
        totals = {
            "n": totals["n"] + len(keys),
            "raw": totals["raw"] + sum(raw),
            "deobf": totals["deobf"] + sum(deobf),
        }

    clean = corpus_lines(clean_corpora)
    section = {
        "n_reference": len(reference),
        "detected_obfuscated_raw": totals["raw"] / totals["n"],
        "detected_obfuscated_deobf": totals["deobf"] / totals["n"],
        "n_clean_corpus": len(clean),
        "false_positive_rate_clean": sum(has_profanity(binary, clean)) / len(clean),
        "by_family": by_family,
    }
    return section, {"test_messages": len(ids), "by_family": detail}
