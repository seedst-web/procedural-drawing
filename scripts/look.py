#!/usr/bin/env python
"""Set the photo and the drawings made from it side by side, to check them before showing them.

  python look.py OUT NAME                       -> OUT/NAME_sheet.jpg            the photo and every drawing of it, whole
  python look.py OUT NAME x0,y0,x1,y1 [ZOOM]    -> OUT/NAME_crop_<box>.jpg       the same part of each, enlarged (default 2)
                                                   (several names: OUT/NAME1+NAME2_crop_<box>.jpg)
  python look.py OUT NAME tone x0,y0,x1,y1      prints how light the photo is there and how dark each drawing came out

OUT and NAME are the --out and --name (or the photo's stem) given to draw.py. NAME may be several names with commas
between them (pencil drawn under one name, watercolour under another): the photo is taken from the first.
The box is in 0..1 of the (cropped) photo - the coordinates --grid shows. A face, an edge, a patch that looks wrong:
look at it at this size, beside the photo; the reduced sheet does not show it. And before calling a passage "too
dark", measure it with `tone`: a saturated yellow or red looks light and is a middle grey.
"""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ORDER = ["pencil", "charcoal", "oil", "pastel", "watercolor", "sumi"]


def gather(out, names):
    files = []
    for k, name in enumerate(names):
        info = json.loads((out / f"{name}_scene.json").read_text())
        if k == 0:
            files.append(("photo", out / f"{name}_photo.jpg", info["inside"]))
        for m in ORDER:
            f = out / f"{name}_{m}.png"
            if m in info["media"] and f.exists():
                files.append((m if len(names) == 1 else f"{name} {m}", f, info["media"][m]))
    return files


def part(f, inside, box):
    im = Image.open(f).convert("RGB")
    if not box:
        return im
    w, h = im.size
    ix0, iy0, ix1, iy1 = inside
    x0, x1 = ix0 + box[0] * (ix1 - ix0), ix0 + box[2] * (ix1 - ix0)
    y0, y1 = iy0 + box[1] * (iy1 - iy0), iy0 + box[3] * (iy1 - iy0)
    return im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def main():
    out, names = Path(sys.argv[1]), sys.argv[2].split(",")
    rest = sys.argv[3:]
    files = gather(out, names)
    if rest and rest[0] == "tone":
        box = tuple(float(v) for v in rest[1].split(","))
        paper = None
        for label, f, inside in files:
            mean = float(np.asarray(part(f, inside, box).convert("L"), np.float32).mean()) / 255
            if label == "photo":
                print(f"photo: lightness {mean:.2f} (darkness {1 - mean:.2f})")
            else:
                paper = float(np.percentile(np.asarray(Image.open(f).convert("L").resize((200, 200))), 99)) / 255
                print(f"{label}: darkness {1 - mean / paper:.2f} (the paper counted as 0)")
        return
    box = tuple(float(v) for v in rest[0].split(",")) if rest else None
    zoom = float(rest[1]) if len(rest) > 1 else 2.0
    tiles = []
    for label, f, inside in files:
        im = part(f, inside, box)
        if box:
            im = im.resize((round(im.size[0] * zoom), round(im.size[1] * zoom)), Image.LANCZOS)
        tiles.append(im)
    hgt = min(t.size[1] for t in tiles) if box else 520
    tiles = [t.resize((round(t.size[0] * hgt / t.size[1]), hgt), Image.LANCZOS) for t in tiles]
    sheet = Image.new("RGB", (sum(t.size[0] + 6 for t in tiles) - 6, hgt), "white")
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.size[0] + 6
    tag = "_crop_" + "-".join(f"{round(v * 100):02d}" for v in box) if box else "_sheet"
    dst = out / f"{'+'.join(names)}{tag}.jpg"
    sheet.save(dst, quality=90)
    print("wrote", dst, sheet.size, "(left to right:", ", ".join(label for label, _, _ in files) + ")")


if __name__ == "__main__":
    main()
