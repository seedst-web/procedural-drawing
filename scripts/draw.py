#!/usr/bin/env python
"""Draw a photograph in traditional media.

  python draw.py PHOTO [--media pencil,charcoal,...|all] [--out DIR] [--long 1200]
                       [--bg auto|paper|keep] [--focus x,y[,r[,ry]]]... [--accent x,y,rx,ry]...
                       [--view auto|close|middle|far] [--crop x0,y0,x1,y1] [--margin M] [--mark 1.0]
                       [--face auto|person|animal] [--coat auto|curly] [--key auto|photo] [--seed N] [--name NAME]
                       [--preview [x0,y0,x1,y1]] [--grid [x0,y0,x1,y1]]

Coordinates are 0..1 of the (cropped) photo; radii of --focus are in units of its long side.
--focus x,y,r: full detail within a quarter of r of the centre, falling to none at r - so r is about twice the
radius of what is to be drawn in detail (0.15 at the least: a smaller one comes out distorted).
--mark: the size of every mark relative to the sheet (default 1). 0.7 draws finer, as on a larger sheet - for a
subject that is small in the picture. (--long only adds pixels; it does not make the marks finer.)
--margin: paper left round the photo, as a share of the long side. Default 0.04, and 0 for oil (painted to the edge).
--name: the stem of the files written (default: the photo's). Give one per trial, or each run overwrites the last.
--preview writes <name>_analysis.jpg and draws nothing: look at it first, then set --bg / --focus / --accent. With a
box, it shows that part enlarged (to see whether the blue marks sit on the eyes).
Drawing also writes <name>_photo.jpg (the photo laid on the sheet as the drawings are) and <name>_scene.json, which
look.py uses to set photo and drawings side by side.
--face says whose eyes --accent marks. A person's skin is told by its colour; in a black-and-white photograph say
"person", and for an animal whose coat is taken for skin (a brown dog) say "animal".
--coat curly: the creature --accent marks has a curly or woolly coat (a poodle, a sheep). Pencil then draws the
whole coat in short bowed strokes, lock by lock; without it a coat is drawn in long lines along its lie.
--key photo: keep the tones of the photograph (pencil, charcoal, ink). A picture that is light all over is otherwise
given more middle tone; where the light is the ground behind or under the subject (a small animal on a pale road,
a wall filling the sheet), that turns the ground grey and a mid-toned subject black. Say it when the first drawing
comes out much darker than the photograph.
--grid writes <name>_grid.jpg - the (cropped) photo ruled in tenths and labelled with the very coordinates --focus,
--accent and --crop take - and draws nothing. With a box, it shows that part enlarged (to read off the eyes).
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paintkit import MEDIA, scene as S_
from paintkit.core import C, save, set_canvas


def floats(s):
    return tuple(float(v) for v in s.split(","))


def grid(photo, crop, box, path, size=1100):
    from PIL import Image, ImageDraw
    im = Image.open(photo)
    im.draft("RGB", (size * 4, size * 4))
    im = im.convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    x0, y0, x1, y1 = box or (0.0, 0.0, 1.0, 1.0)
    w, h = im.size
    im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    k = size / max(im.size)
    im = im.resize((round(im.size[0] * k), round(im.size[1] * k)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    W, H = im.size
    for i in range(1, 10):
        for xy, val, at in (((W * i / 10, 0, W * i / 10, H), x0 + (x1 - x0) * i / 10, (W * i / 10 + 3, 3)),
                            ((0, H * i / 10, W, H * i / 10), y0 + (y1 - y0) * i / 10, (3, H * i / 10 + 3))):
            d.line(xy, fill=(255, 235, 0), width=1)
            d.text((at[0] + 1, at[1] + 1), f"{val:.3f}".rstrip("0").rstrip("."), fill=(0, 0, 0))
            d.text(at, f"{val:.3f}".rstrip("0").rstrip("."), fill=(255, 255, 255))
    im.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--media", default="pencil")
    ap.add_argument("--out", default="out")
    ap.add_argument("--long", type=int, default=1200)
    ap.add_argument("--bg", default="auto", choices=["auto", "paper", "keep"])
    ap.add_argument("--focus", action="append", type=floats)
    ap.add_argument("--accent", action="append", type=floats)
    ap.add_argument("--crop", type=floats)
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--mark", type=float, default=1.0)
    ap.add_argument("--bg-tol", type=float, default=0.085)
    ap.add_argument("--view", default="auto", choices=["auto", "close", "middle", "far"])
    ap.add_argument("--face", default="auto", choices=["auto", "person", "animal"])
    ap.add_argument("--coat", default="auto", choices=["auto", "curly"])
    ap.add_argument("--key", default="auto", choices=["auto", "photo"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--preview", nargs="?", const="", default=None)
    ap.add_argument("--grid", nargs="?", const="", default=None)
    a = ap.parse_args()

    for f in a.focus or []:
        if len(f) not in (2, 3, 4) or not all(v == v and abs(v) < 1e6 for v in f) or any(v <= 0 for v in f[2:]):
            ap.error(f"--focus takes x,y[,r[,ry]] with radii above 0: got {','.join(map(str, f))}")
    for f in a.accent or []:
        if len(f) != 4 or not all(v == v and abs(v) < 1e6 for v in f) or f[2] <= 0 or f[3] <= 0:
            ap.error(f"--accent takes x,y,rx,ry with radii above 0: got {','.join(map(str, f))}")
    if a.crop and (len(a.crop) != 4 or not (0 <= a.crop[0] < a.crop[2] <= 1 and 0 <= a.crop[1] < a.crop[3] <= 1)):
        ap.error(f"--crop takes x0,y0,x1,y1 within 0..1, with x0 < x1 and y0 < y1: got {','.join(map(str, a.crop))}")
    if a.margin is not None and not 0 <= a.margin < 0.4:
        ap.error(f"--margin is a share of the long side, 0 up to 0.4: got {a.margin}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.grid is not None:
        dst = out / f"{a.name or Path(a.photo).stem}_grid.jpg"
        grid(a.photo, a.crop, floats(a.grid) if a.grid else None, dst)
        print("wrote", dst)
        return
    def margin_for(medium):
        return a.margin if a.margin is not None else (0.0 if medium == "oil" else 0.04)

    def scene(margin):
        t = time.time()
        sc = S_.from_photo(a.photo, long_side=a.long, mark=a.mark, crop=a.crop, margin=margin, bg=a.bg,
                           focus=a.focus, accents=a.accent, bg_tol=a.bg_tol, view=a.view, face=a.face, coat=a.coat, key=a.key)
        print(f"scene {time.time() - t:.1f}s  {sc.info}")
        return sc

    name = a.name or Path(a.photo).stem
    media = MEDIA if a.media == "all" else a.media.split(",")
    if a.preview is not None:
        sc = scene(margin_for(media[0]))
        S_.preview(sc, out / f"{name}_analysis.jpg", floats(a.preview) if a.preview else None)
        print("wrote", out / f"{name}_analysis.jpg")
        return
    import json
    info = {"photo": str(a.photo), "crop": a.crop, "media": {}}
    scenes = {}
    canvas = {}
    for m in media:
        mg = margin_for(m)
        fresh = mg not in scenes
        sc = scenes.setdefault(mg, None) or scene(mg)
        if fresh:
            canvas[mg] = (C.OW, C.OH, C.SS, a.mark)
        set_canvas(*canvas[mg])
        if fresh:
            from paintkit.faces import person, small_face
            if sc.accent.max() > 0:
                kind = ("a person's face, close (skin blended, hair in lines)" if person(sc).max() > 0 else
                        "small faces (figures seen whole, a group)" if small_face(sc).max() > 0 else
                        "not a person's face (an animal, or skin not recognised: see --face)")
                print(f"faces: --face {a.face} -> {kind}")
        scenes[mg] = sc
        inside = [sc.inside[0] / sc.lum.shape[1], sc.inside[1] / sc.lum.shape[0], sc.inside[2] / sc.lum.shape[1], sc.inside[3] / sc.lum.shape[0]]
        if "inside" not in info:
            import numpy as np
            sheet = np.full_like(sc.rgb, 0.96)
            x0, y0, x1, y1 = sc.inside
            sheet[y0:y1, x0:x1] = sc.rgb[y0:y1, x0:x1]
            save(sheet, out / f"{name}_photo.jpg")
            info["inside"] = inside
            info["photo_margin"] = mg
        t = time.time()
        mod = importlib.import_module(f"paintkit.{m}")
        kw = {} if a.seed is None else {"seed": a.seed}
        save(mod.render(sc, **kw), out / f"{name}_{m}.png")
        info["media"][m] = inside
        prev = out / f"{name}_scene.json"
        if prev.exists():
            try:
                old = json.loads(prev.read_text())
                if old.get("photo") == info["photo"] and old.get("crop") == (list(a.crop) if a.crop else None):
                    info["media"] = {**old.get("media", {}), **info["media"]}
            except (ValueError, OSError):
                pass
        prev.write_text(json.dumps(info, indent=1))
        print(f"{m} {time.time() - t:.1f}s -> {out / f'{name}_{m}.png'}")


if __name__ == "__main__":
    main()
