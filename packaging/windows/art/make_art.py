"""The installer's dialog pictures (WiX's sizes): the banner at the top of most pages, the panel of the first and
last page.  Drawn from the program's icon."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

icons, out = Path(sys.argv[1]), Path(sys.argv[2])
font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
panel_colour, accent = (35, 58, 87), (77, 112, 156)

banner = Image.new("RGB", (493, 58), "white")
icon48 = Image.open(icons / "icon-48.png").convert("RGBA")
banner.paste(icon48, (493 - 48 - 8, 5), icon48)
ImageDraw.Draw(banner).line([(0, 57), (493, 57)], fill=(220, 224, 230))
banner.save(out / "banner.bmp")

dialog = Image.new("RGB", (493, 312), "white")
draw = ImageDraw.Draw(dialog)
draw.rectangle([0, 0, 163, 311], fill=panel_colour)
icon96 = Image.open(icons / "icon-96.png").convert("RGBA")
dialog.paste(icon96, ((164 - 96) // 2, 48), icon96)
font = ImageFont.truetype(font_path, 17)
text = "Sportstrack"
w = draw.textlength(text, font=font)
draw.text(((164 - w) / 2, 160), text, fill="white", font=font)
small = ImageFont.truetype(font_path.replace("-Bold", ""), 10)
for i, line in enumerate(("Multi-camera", "sports tracking")):
    w = draw.textlength(line, font=small)
    draw.text(((164 - w) / 2, 190 + i * 14), line, fill=(200, 212, 228), font=small)
draw.line([(0, 300), (163, 300)], fill=accent, width=3)
dialog.save(out / "dialog.bmp")
print("wrote", out / "banner.bmp", out / "dialog.bmp")
