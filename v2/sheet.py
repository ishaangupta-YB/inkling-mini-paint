"""Contact sheets: sheet(rows, file) where rows = [(label, [path or None, ...]), ...] or grid(cells, columns, file) with captions."""
from PIL import Image, ImageDraw


def _font():
    from PIL import ImageFont

    return ImageFont.load_default(13)


def grid(cells, columns, file, size=230):
    """cells = [(caption, path or None)]"""
    import textwrap

    rows = -(-len(cells) // columns)
    page = Image.new("RGB", (columns * (size + 6), rows * (size + 40)), "white")
    draw = ImageDraw.Draw(page)
    for i, (caption, path) in enumerate(cells):
        x, y = (i % columns) * (size + 6), (i // columns) * (size + 40)
        draw.text((x + 2, y + 1), "\n".join(textwrap.wrap(caption, size // 7)[:2]), fill="black", font=_font(), spacing=1)
        page.paste(Image.open(path).convert("RGB").resize((size, size)) if path else Image.new("RGB", (size, size), "#ddd"), (x, y + 34))
    page.save(file, quality=88)
