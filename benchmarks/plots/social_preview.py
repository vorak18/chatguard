"""`python -m benchmarks.plots.social_preview`: crops a background to 1280x640 and sets the title on it.

GitHub shows the repository card at 2:1; the PNG must stay under 1 MB. The background comes from
outside the repository, the text is set here, so the contrast of the text is measured, not assumed.
"""

import argparse
import logging
from pathlib import Path
from typing import cast

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 640
MARGIN = 72
TITLE = "ChatGuard"
SUBTITLE = ("Context-aware chat moderation for GTA RP", "Go · gRPC · rubert-tiny2")
TITLE_COLOR = (240, 246, 252)
SUBTITLE_COLOR = (201, 209, 217)
MIN_CONTRAST = 4.5
SIZE_LIMIT = 1_000_000
TITLE_TOP = 214
SUBTITLE_TOP = 330
SUBTITLE_STEP = 46

Color = tuple[int, int, int]
Box = tuple[float, float, float, float]
log = logging.getLogger("benchmarks.plots.social_preview")


def _linear(channel: int) -> float:
    value = channel / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _luminance(color: Color) -> float:
    red, green, blue = (_linear(channel) for channel in color)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: Color, second: Color) -> float:
    """WCAG 2.x contrast ratio, from 1 to 21."""
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def cover_resize(image: Image.Image, width: int, height: int) -> Image.Image:
    """Scales until both sides cover the target, then crops the centre."""
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _brightest(image: Image.Image, box: Box) -> Color:
    """The pixel under the text that lowers the contrast most is the one with the highest luminance."""
    region = image.crop(box)
    pixels = cast(list[Color], list(region.get_flattened_data()))
    return max(pixels, key=_luminance)


def render(
    background: Image.Image, title_font: ImageFont.FreeTypeFont, body_font: ImageFont.FreeTypeFont
) -> tuple[Image.Image, list[float]]:
    """Returns the card and the worst-case contrast of the title and of the subtitle.

    Raises ValueError when either contrast is below 4.5:1.
    """
    card = cover_resize(background.convert("RGB"), WIDTH, HEIGHT)
    draw = ImageDraw.Draw(card)
    lines: list[tuple[str, int, ImageFont.FreeTypeFont, Color]] = [
        (TITLE, TITLE_TOP, title_font, TITLE_COLOR)
    ]
    lines += [
        (line, SUBTITLE_TOP + index * SUBTITLE_STEP, body_font, SUBTITLE_COLOR)
        for index, line in enumerate(SUBTITLE)
    ]
    worst: dict[Color, float] = {}
    for text, top, font, color in lines:
        left, upper, right, lower = draw.textbbox((MARGIN, top), text, font=font)
        under = _brightest(card, (left, upper, right, lower))
        worst[color] = min(worst.get(color, float("inf")), contrast_ratio(color, under))
    ratios = [worst[TITLE_COLOR], worst[SUBTITLE_COLOR]]
    if min(ratios) < MIN_CONTRAST:
        raise ValueError(f"text contrast {min(ratios):.2f}:1 is below {MIN_CONTRAST}:1")
    for text, top, font, color in lines:
        draw.text((MARGIN, top), text, font=font, fill=color)
    return card, ratios


def save_png(image: Image.Image, out: Path, limit: int = SIZE_LIMIT) -> None:
    """Saves with PNG optimisation; falls back to a 256-colour palette when the file is over the limit.

    Raises ValueError when even the palette version does not fit.
    """
    image.save(out, format="PNG", optimize=True)
    if out.stat().st_size < limit:
        return
    image.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out, format="PNG", optimize=True)
    if out.stat().st_size >= limit:
        raise ValueError(f"{out} is {out.stat().st_size} bytes, the limit is {limit}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.plots.social_preview", description=__doc__)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--font-bold", type=Path, required=True)
    parser.add_argument("--font-regular", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/img/social-preview.png"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with Image.open(args.background) as background:
        card, ratios = render(
            background,
            ImageFont.truetype(str(args.font_bold), 84),
            ImageFont.truetype(str(args.font_regular), 30),
        )
    save_png(card, args.out)
    log.info("title contrast %.2f:1, subtitle contrast %.2f:1", *ratios)
    log.info("wrote %s, %d bytes", args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
