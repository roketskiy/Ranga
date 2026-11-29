"""Generate a deterministic 2-page Japanese manga fixture (.png, .cbz, .zip) for E2E testing."""

from pathlib import Path
import zipfile
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("artifacts/fixtures")
FONT_PATH = Path("C:/Windows/Fonts/YuGothB.ttc")


def draw_vertical_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    line_step: int,
    fill: tuple[int, int, int] = (15, 15, 15),
    stroke_fill: tuple[int, int, int] | None = None,
) -> None:
    cur_y = y
    for ch in text:
        if stroke_fill is not None:
            draw.text((x, cur_y), ch, font=font, fill=fill, stroke_width=3, stroke_fill=stroke_fill)
        else:
            draw.text((x, cur_y), ch, font=font, fill=fill)
        cur_y += line_step


def draw_screentone(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(228, 228, 232), outline=(20, 20, 20), width=4)
    for gy in range(y0 + 10, y1 - 8, 12):
        for gx in range(x0 + 10, x1 - 8, 12):
            draw.ellipse((gx, gy, gx + 3, gy + 3), fill=(155, 155, 165))


def build_page_1(font_dialogue: ImageFont.FreeTypeFont, font_sfx: ImageFont.FreeTypeFont) -> Image.Image:
    img = Image.new("RGB", (900, 1280), (248, 248, 248))
    draw = ImageDraw.Draw(img)

    # Top panel (manga right-to-left)
    draw_screentone(draw, (30, 30, 870, 610))
    # Character silhouette placeholder
    draw.ellipse((350, 210, 560, 480), fill=(190, 190, 200), outline=(25, 25, 25), width=3)

    # Right speech bubble (reading order 1)
    draw.ellipse((600, 65, 845, 415), fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    draw_vertical_text(draw, 748, 100, "おはようございます", font_dialogue, 28)
    draw_vertical_text(draw, 682, 105, "今日はいい天気ですね", font_dialogue, 27)

    # Left speech bubble (reading order 2)
    draw.ellipse((65, 120, 305, 430), fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    draw_vertical_text(draw, 210, 165, "本当にそうだね", font_dialogue, 32)
    draw_vertical_text(draw, 145, 175, "さあ学校へ行こう", font_dialogue, 32)

    # Bottom panel
    draw_screentone(draw, (30, 640, 870, 1240))
    # Free-text SFX over screentone
    draw_vertical_text(
        draw,
        660,
        740,
        "ドキドキ",
        font_sfx,
        54,
        fill=(20, 20, 20),
        stroke_fill=(255, 255, 255),
    )

    # Narration box (reading order 4)
    draw.rectangle((70, 720, 290, 1140), fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    draw_vertical_text(draw, 205, 760, "こうして二人の", font_dialogue, 32)
    draw_vertical_text(draw, 140, 760, "新しい毎日が始まる", font_dialogue, 32)
    return img


def build_page_2(font_dialogue: ImageFont.FreeTypeFont) -> Image.Image:
    img = Image.new("RGB", (900, 1280), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw_screentone(draw, (30, 30, 870, 1240))
    draw.ellipse((520, 100, 820, 500), fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    draw_vertical_text(draw, 700, 160, "待ってくれ！", font_dialogue, 34)
    draw_vertical_text(draw, 625, 170, "忘れ物があるぞ", font_dialogue, 34)

    draw.ellipse((90, 680, 410, 1080), fill=(255, 255, 255), outline=(10, 10, 10), width=4)
    draw_vertical_text(draw, 280, 740, "ありがとう", font_dialogue, 34)
    draw_vertical_text(draw, 205, 750, "助かったよ！", font_dialogue, 34)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font_dialogue = ImageFont.truetype(str(FONT_PATH), 28)
    font_sfx = ImageFont.truetype(str(FONT_PATH), 46)

    p1 = OUT_DIR / "page_001.png"
    p2 = OUT_DIR / "page_002.png"
    build_page_1(font_dialogue, font_sfx).save(p1)
    build_page_2(font_dialogue).save(p2)

    for ext in ("cbz", "zip"):
        archive_path = OUT_DIR / f"sample_manga.{ext}"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(p1, arcname="01.png")
            zf.write(p2, arcname="02.png")
    print(f"Generated fixtures in {OUT_DIR}")


if __name__ == "__main__":
    main()
