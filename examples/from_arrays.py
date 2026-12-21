#!/usr/bin/env python
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paintkit import MEDIA, scene as S
from paintkit.core import C, set_canvas, save, smoothstep


def still_life(size=900):
    set_canvas(size, size)
    H, W = C.H, C.W
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy, R = 0.50 * W, 0.50 * H, 0.25 * W
    x, y = (xx - cx) / R, (yy - cy) / R
    d = np.hypot(x, y)
    ball = smoothstep(1.0, 1.0 - 2.0 / R, d)
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    light = np.array([-0.55, -0.62, 0.56])
    light /= np.linalg.norm(light)
    ndl = x * light[0] + y * light[1] + z * light[2]
    lit = np.clip(ndl, 0, 1)
    bounce = 0.16 * np.clip(y, 0, 1) * np.clip(-ndl + 0.3, 0, 1)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    spec = np.clip(x * half[0] + y * half[1] + z * half[2], 0, 1) ** 60
    peel = np.array([0.95, 0.52, 0.10])
    orange = peel * (0.10 + 0.90 * lit + bounce)[..., None] + 0.55 * spec[..., None]

    wall, table = np.array([0.93, 0.92, 0.90]), np.array([0.84, 0.80, 0.74])
    back = np.where((yy > cy + 0.62 * R)[..., None], table, wall)
    sx, sy = (xx - (cx + 0.55 * R)) / (1.25 * R), (yy - (cy + 0.92 * R)) / (0.26 * R)
    shadow = smoothstep(1.0, 0.35, np.hypot(sx, sy)) * (1 - ball)
    back = back * (1 - 0.62 * shadow)[..., None]
    rgb = back * (1 - ball)[..., None] + orange * ball[..., None]
    fg = np.clip(ball + smoothstep(0.15, 0.6, shadow), 0, 1)
    return np.clip(rgb, 0, 1), fg


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    media = MEDIA
    if "--media" in sys.argv:
        media = sys.argv[sys.argv.index("--media") + 1].split(",")
        args = [a for a in args if a != sys.argv[sys.argv.index("--media") + 1]]
    out = Path(args[0] if args else "out")
    out.mkdir(parents=True, exist_ok=True)
    rgb, fg = still_life()
    sc = S.from_arrays(rgb, fg=fg, view="close", focus=[(0.5, 0.5, 0.5)], name="orange")
    print(sc.info)
    save(rgb, out / "orange_computed.png")
    for m in media:
        save(importlib.import_module(f"paintkit.{m}").render(sc), out / f"orange_{m}.png")
        print("wrote", out / f"orange_{m}.png")


if __name__ == "__main__":
    main()
