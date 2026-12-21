import importlib
import sys
import time
from pathlib import Path

from paint import scene
from paint.common import save

MEDIA = ["pencil", "charcoal", "oil", "pastel", "sumi", "watercolor"]
OUT_DIR = Path(__file__).parent / "out"


def main():
    global OUT_DIR
    args = sys.argv[1:]
    if "--out" in args:
        i = args.index("--out")
        OUT_DIR = Path(args[i + 1])
        args = args[:i] + args[i + 2:]
    names = args or MEDIA
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t = time.time()
    sc = scene.build()
    print(f"scene {time.time() - t:.1f}s")
    for n in names:
        t = time.time()
        if n == "reference":
            save(sc["rgb"], OUT_DIR / "reference.png")
        else:
            mod = importlib.import_module(f"paint.{n}")
            save(mod.render(sc), OUT_DIR / f"{n}.png")
        print(f"{n} {time.time() - t:.1f}s")
    sheet()


def sheet(cell=480, cols=3):
    from PIL import Image
    files = [OUT_DIR / f"{m}.png" for m in MEDIA if (OUT_DIR / f"{m}.png").exists()]
    if not files:
        return
    rows = -(-len(files) // cols)
    im = Image.new("RGB", (cell * min(cols, len(files)), cell * rows), (255, 255, 255))
    for i, f in enumerate(files):
        im.paste(Image.open(f).resize((cell, cell), Image.LANCZOS), ((i % cols) * cell, (i // cols) * cell))
    im.save(OUT_DIR / "sheet.png")


if __name__ == "__main__":
    main()
