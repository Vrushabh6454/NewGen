"""Generate packaging/newgen.ico: a #7C9CFF rounded square with a white "N" (multi-size).

Run with the project venv:  .venv\\Scripts\\python.exe packaging\\make_icon.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "newgen.ico"
SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]
BG = (0x7C, 0x9C, 0xFF, 255)
FG = (255, 255, 255, 255)


def _font(px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("segoeuib.ttf", "arialbd.ttf", "seguisb.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def render(size: int = 1024) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = round(size * 0.04)
    draw.rounded_rectangle((pad, pad, size - pad, size - pad), radius=round(size * 0.22), fill=BG)
    font = _font(round(size * 0.66))
    box = draw.textbbox((0, 0), "N", font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.text(((size - w) / 2 - box[0], (size - h) / 2 - box[1]), "N", font=font, fill=FG)
    return img


def main() -> None:
    big = render()
    big.save(OUT, format="ICO", sizes=[(s, s) for s in SIZES])
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
