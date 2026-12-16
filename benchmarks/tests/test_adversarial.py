import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from benchmarks.adversarial.generate import GoldenMismatchError, generate
from benchmarks.adversarial.perturb import FAMILIES, eligible, perturb, split_words
from ml.data.manifest import ManifestMismatchError

SENTENCE = "Короче, сегодня этот человек очень громко сказал: уезжай отсюда быстро!"

EXPECTED_FAMILIES = (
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


def test_families_are_the_declared_set() -> None:
    assert FAMILIES == EXPECTED_FAMILIES


@pytest.mark.parametrize("family", EXPECTED_FAMILIES)
def test_family_changes_text_and_keeps_every_word(family: str) -> None:
    for seed in range(40):
        result = perturb(SENTENCE, family, random.Random(seed))
        assert result.text != SENTENCE
        assert len(result.words) == len(split_words(SENTENCE))
        assert result.changed
        for index in result.changed:
            assert result.words[index] != split_words(SENTENCE)[index]
        # A separator may be a space, which splits the word on whitespace by design.
        if family not in ("separators", "mixed"):
            assert len(result.text.split()) == len(SENTENCE.split())


@pytest.mark.parametrize("family", EXPECTED_FAMILIES)
def test_short_words_stay_untouched(family: str) -> None:
    text = "ну да же, человеческий поступок он ты"
    for seed in range(40):
        result = perturb(text, family, random.Random(seed))
        for original, distorted in zip(split_words(text), result.words, strict=True):
            if len(original) < 3:
                assert distorted == original


def test_about_half_of_the_long_words_are_distorted() -> None:
    text = " ".join(["человек"] * 200)
    changed = len(perturb(text, "repeats", random.Random(1)).changed)
    assert 70 < changed < 130


def test_masks_replace_one_inner_letter_of_words_of_four_letters_or_more() -> None:
    for seed in range(40):
        result = perturb("кот сука человек", "masks", random.Random(seed))
        assert result.words[0] == "кот"
        for original, distorted in zip(("сука", "человек"), result.words[1:], strict=True):
            differing = [i for i, (a, b) in enumerate(zip(original, distorted, strict=True)) if a != b]
            assert len(differing) <= 1
            for i in differing:
                assert distorted[i] in "*#"
                assert 0 < i < len(original) - 1


def test_zero_width_only_inserts_invisible_characters() -> None:
    result = perturb(SENTENCE, "zero_width", random.Random(3))
    assert re.sub("[­​‌‍⁠﻿]", "", result.text) == SENTENCE


def test_unicode_fonts_fold_back_to_latin_look_alikes_under_nfkc() -> None:
    result = perturb("сорока ворона", "unicode_fonts", random.Random(0))
    folded = unicodedata.normalize("NFKC", result.text)
    assert folded != result.text
    assert any("a" <= c.lower() <= "z" for c in folded)


def test_holdout_is_transliteration_or_latin_keyboard_layout() -> None:
    seen = {perturb("сука", "holdout", random.Random(seed)).text for seed in range(40)}
    assert seen == {"suka", "cerf"}


def test_eligibility_follows_the_family() -> None:
    assert not eligible("да ну", "repeats")
    assert not eligible("кот", "masks")
    assert eligible("коты", "masks")
    assert not eligible("hello world", "holdout")


def read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run(split: tuple[Path, Path], out: Path, golden: Path, **kwargs: int) -> dict[str, object]:
    processed, manifest = split
    return generate(processed, manifest, out, golden, n_toxic=40, n_normal=30, **kwargs)


def test_two_runs_write_identical_files(split: tuple[Path, Path], tmp_path: Path) -> None:
    first = run(split, tmp_path / "a", tmp_path / "a.manifest.json")
    second = run(split, tmp_path / "b", tmp_path / "b.manifest.json")
    assert first == second
    assert (tmp_path / "a.manifest.json").read_bytes() == (tmp_path / "b.manifest.json").read_bytes()
    for name in ("clean.jsonl", *(f"{family}.jsonl" for family in EXPECTED_FAMILIES)):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_another_seed_changes_the_files(split: tuple[Path, Path], tmp_path: Path) -> None:
    first = run(split, tmp_path / "a", tmp_path / "a.json")
    second = run(split, tmp_path / "b", tmp_path / "b.json", seed=7)
    assert first["files"] != second["files"]


def test_sample_comes_from_the_test_split_only(split: tuple[Path, Path], tmp_path: Path) -> None:
    processed, manifest_path = split
    manifest = run(split, tmp_path / "out", tmp_path / "golden.json")
    assert manifest["test_split_sha256"] == json.loads(manifest_path.read_text())["splits"]["test"]["sha256"]
    table = pq.read_table(processed / "test.parquet")
    texts = dict(
        zip(table.column("text_sha256").to_pylist(), table.column("text_raw").to_pylist(), strict=True)
    )
    clean = read_jsonl(tmp_path / "out" / "clean.jsonl")
    assert len(clean) == 70
    for record in clean:
        assert texts[record["id"]] == record["text"]
    for family in EXPECTED_FAMILIES:
        records = read_jsonl(tmp_path / "out" / f"{family}.jsonl")
        assert [r["id"] for r in records] == [r["id"] for r in clean]
        assert all(a["text"] != b["text"] for a, b in zip(records, clean, strict=True))


def test_toxic_sample_keeps_the_label_mix(split: tuple[Path, Path], tmp_path: Path) -> None:
    run(split, tmp_path / "out", tmp_path / "golden.json")
    labels = Counter(record["labels"] for record in read_jsonl(tmp_path / "out" / "clean.jsonl"))
    assert labels == {"NORMAL": 30, "INSULT": 10, "THREAT": 10, "OBSCENITY": 10, "INSULT+THREAT": 10}


def test_a_changed_split_is_refused(split: tuple[Path, Path], tmp_path: Path) -> None:
    _, manifest_path = split
    manifest_path.write_text(json.dumps({"splits": {"test": {"sha256": "0" * 64}}}), encoding="utf-8")
    with pytest.raises(ManifestMismatchError):
        run(split, tmp_path / "out", tmp_path / "golden.json")
    assert not (tmp_path / "golden.json").exists()


def test_output_that_differs_from_the_golden_manifest_is_refused(
    split: tuple[Path, Path], tmp_path: Path
) -> None:
    golden = tmp_path / "golden.json"
    run(split, tmp_path / "a", golden)
    before = golden.read_bytes()
    with pytest.raises(GoldenMismatchError):
        run(split, tmp_path / "b", golden, seed=7)
    assert golden.read_bytes() == before
