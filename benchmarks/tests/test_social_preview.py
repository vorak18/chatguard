from pathlib import Path

import pytest
from PIL import Image, ImageFont

from benchmarks.plots.social_preview import (
    HEIGHT,
    WIDTH,
    contrast_ratio,
    cover_resize,
    render,
    save_png,
)


def font(size: int) -> ImageFont.FreeTypeFont:
    loaded = ImageFont.load_default(size)
    assert isinstance(loaded, ImageFont.FreeTypeFont)
    return loaded


def test_contrast_ratio_of_black_and_white_is_21() -> None:
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert contrast_ratio((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0)


def test_cover_resize_gives_exact_size_from_any_aspect() -> None:
    for size in ((3000, 1000), (800, 800), (1280, 640), (2048, 1024)):
        assert cover_resize(Image.new("RGB", size), WIDTH, HEIGHT).size == (WIDTH, HEIGHT)


def test_render_reports_contrast_against_the_brightest_pixel_under_text() -> None:
    background = Image.new("RGB", (WIDTH, HEIGHT), (14, 17, 22))
    image, ratios = render(background, font(84), font(30))
    assert image.size == (WIDTH, HEIGHT)
    assert len(ratios) == 2
    assert all(ratio >= 4.5 for ratio in ratios)


def test_render_refuses_a_background_too_bright_for_the_text() -> None:
    background = Image.new("RGB", (WIDTH, HEIGHT), (200, 200, 200))
    with pytest.raises(ValueError, match="contrast"):
        render(background, font(84), font(30))


def test_save_png_stays_under_the_size_limit(tmp_path: Path) -> None:
    image = Image.effect_noise((WIDTH, HEIGHT), 80).convert("RGB")
    out = tmp_path / "preview.png"
    save_png(image, out, limit=1_000_000)
    assert out.stat().st_size < 1_000_000
    assert Image.open(out).size == (WIDTH, HEIGHT)
