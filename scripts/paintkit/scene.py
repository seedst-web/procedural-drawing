from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .core import C, set_canvas, rng, znoise, uni, smoothstep, lerp, blur, luma, small_features


class Scene:

    def __init__(self, **kw):
        self.tone = None
        self.face = "auto"
        self.coat = "auto"
        self.key = "auto"
        self.name = "scene"
        self.__dict__.update(kw)


def structure(L, sigma):
    gx, gy = ndi.sobel(L, 1), ndi.sobel(L, 0)
    jxx, jyy, jxy = blur(gx * gx, sigma), blur(gy * gy, sigma), blur(gx * gy, sigma)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return (ang + np.pi / 2).astype(np.float32), coh.astype(np.float32)


def border_background(rgb, tex, tol=0.085, tex_max=0.020):
    U = C.U
    h, w = tex.shape
    sm = blur(rgb, 1.5 * U)
    b = max(2, int(0.012 * max(h, w)))
    strip = np.concatenate([sm[:b].reshape(-1, 3), sm[-b:].reshape(-1, 3), sm[:, :b].reshape(-1, 3), sm[:, -b:].reshape(-1, 3)])
    strip = strip[:: max(1, len(strip) // 6000)]
    cen = strip[np.linspace(0, len(strip) - 1, 5).astype(int)].copy()
    for _ in range(8):
        lab_ = np.argmin(((strip[:, None] - cen[None]) ** 2).sum(-1), 1)
        for k_ in range(len(cen)):
            if (lab_ == k_).any():
                cen[k_] = strip[lab_ == k_].mean(0)
    counts = np.bincount(lab_, minlength=len(cen))
    main = cen[np.argmax(counts)]
    cols = [c for c, n_ in zip(cen, counts) if n_ > 0 and np.sqrt(((c - main) ** 2).sum()) < 0.14]
    dist = np.min([np.sqrt(((sm - c) ** 2).sum(-1)) for c in cols], 0)
    calm = tex < tex_max

    def from_border(cand):
        lab, _ = ndi.label(cand)
        ids = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        return np.isin(lab, ids[ids > 0])

    bg = from_border((dist < tol) & calm)
    for _ in range(3):
        if bg.mean() < 0.01:
            break
        wgt = blur(bg.astype(np.float32), 40 * U)
        field = blur(sm * bg[..., None], 40 * U) / (wgt[..., None] + 1e-4)
        near = np.sqrt(((sm - field) ** 2).sum(-1)) < tol * 0.9
        bg = from_border(bg | (near & calm & (wgt > 0.03)))
    if bg.mean() > 0.01:
        wgt = blur(bg.astype(np.float32), 12 * U)
        field = blur(sm * bg[..., None], 12 * U) / (wgt[..., None] + 1e-4)
        fringe = (np.sqrt(((sm - field) ** 2).sum(-1)) < tol * 1.5) & (wgt > 0.08)
        bg = from_border(bg | fringe)
        sharp = (np.sqrt(((rgb - field) ** 2).sum(-1)) < tol * 1.5) & (wgt > 0.08)
        bg = from_border(bg | sharp)
    n = max(1, int(3 * U))
    bg = ndi.binary_closing(np.pad(bg, n, mode="edge"), iterations=n)[n:-n, n:-n]
    edge = np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])
    return bg.astype(np.float32), float(bg.mean()), float(edge.mean())


def highlights(L, fgm, near=1.0):
    U = C.U
    Lf = blur(L, 0.6 * U)
    hat = small_features(Lf, (6 + 10 * near) * U)
    hl = smoothstep(0.78, 0.88, Lf) * smoothstep(0.07, 0.16, hat) * fgm
    return smoothstep(0.3, 0.6, blur(hl, 0.5 * U))


def focus_map(points, fg, L, r):
    U = C.U
    h, w = L.shape
    ls = float(max(h, w))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if not points:
        det = np.abs(blur(L, 0.7 * U) - blur(L, 4 * U)) * fg + 1e-6
        cx, cy = float((xx * det).sum() / det.sum()), float((yy * det).sum() / det.sum())
        rms = float(np.sqrt((((xx - cx) ** 2 + (yy - cy) ** 2) * det).sum() / det.sum())) / ls
        points = [(cx / w, cy / h, float(np.clip(2.3 * rms, 0.32, 0.80)))]
    wob = 0.035 * znoise(60 * U, r)
    out = np.zeros((h, w), np.float32)
    for p in points:
        p = list(p) + [0.47] * (3 - len(p)) if len(p) < 3 else list(p)
        x, y, rx = p[:3]
        ry = p[3] if len(p) > 3 else rx
        d = np.hypot((xx - x * w) / (rx * ls), (yy - y * h) / (ry * ls)) + wob / max(rx, 0.20)
        out = np.maximum(out, smoothstep(1.0, 0.25, d))
    return out, points


def plain_areas(rgb, tex):
    U = C.U
    sm = blur(rgb, 1.5 * U)
    change = np.abs(sm - blur(sm, 6 * U)).sum(-1)
    busy = blur(change, 3.5 * U) + 2.0 * blur(tex, 4 * U)
    calm = smoothstep(0.060, 0.024, busy)
    wide = smoothstep(0.50, 0.90, blur(calm, 8 * U)) * calm
    tight = blur(np.abs(sm - blur(sm, 2.5 * U)).sum(-1), 1.5 * U) + 2.0 * blur(tex, 2 * U)
    grown = smoothstep(0.04, 0.30, blur(wide, 9 * U)) * smoothstep(0.075, 0.035, tight)
    return np.maximum(wide, grown).astype(np.float32), busy


def specks_stay_plain(flat, hl):
    U = C.U
    holes, n = ndi.label(flat < 0.5)
    if not n:
        return flat, np.zeros_like(flat)
    idx = np.arange(1, n + 1)
    area = ndi.sum(np.ones_like(flat), holes, idx) / (U * U)
    lit = ndi.maximum(hl, holes, idx)
    fill = np.zeros(flat.shape, bool)
    H, W = flat.shape
    for i, s in enumerate(ndi.find_objects(holes)):
        if area[i] > 1600 or lit[i] < 0.5 or max(s[0].stop - s[0].start, s[1].stop - s[1].start) > 55 * U:
            continue
        if s[0].start == 0 or s[1].start == 0 or s[0].stop == H or s[1].stop == W:
            continue
        fill[s] |= holes[s] == i + 1
    if not fill.any():
        return flat, np.zeros_like(flat)
    grown = ndi.binary_dilation(fill, iterations=max(1, int(3 * U))).astype(np.float32)
    return np.maximum(flat, blur(grown, 1.5 * U)).astype(np.float32), (hl * fill).astype(np.float32)


VIEWS = {"far": 0.0, "middle": 0.5, "close": 1.0}


def view_scale(L, where):
    U = C.U
    scales = [1, 2, 4, 8, 16, 32, 64]
    bl = [L] + [blur(L, s * U) for s in scales]
    e = np.array([float(np.abs(bl[i] - bl[i + 1])[where].mean()) for i in range(len(scales))])
    cen = float((np.log2(scales) * e).sum() / (e.sum() + 1e-9))
    return float(np.clip((cen - 3.65) / 0.75, 0, 1)), cen


def worked_area(L, tex, fgm, mode, d_edge, r, focus):
    U = C.U
    e = blur(np.abs(L - blur(L, 8 * U)), 16 * U) + 2.0 * blur(tex, 16 * U)
    inside = d_edge > 0
    ref = float(np.percentile(e[inside], 75)) + 1e-4
    interest = smoothstep(0.25 * ref, 1.0 * ref, e)
    if mode == "paper":
        interest = np.maximum(interest, smoothstep(0.1, 0.6, blur(fgm, 6 * U)))
    width = lerp(0.14, 0.065, blur(interest, 22 * U))
    width = width * (1 - 0.5 * blur(np.clip(focus, 0, 1), 20 * U))
    wander = 0.010 * znoise(90 * U, r) + 0.005 * znoise(25 * U, r)
    fade = smoothstep(0.0, 1.0, (d_edge + wander) / width) * inside
    return fade.astype(np.float32), interest.astype(np.float32)


def from_arrays(rgb, fg=None, bg="auto", focus=None, accents=None, flow=None, tone=None, seed=5,
                bg_tol=0.085, name="scene", inside=None, view="auto", face="auto", coat="auto", key="auto"):
    U = C.U
    r = rng(seed)
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    h, w = rgb.shape[:2]
    assert (h, w) == (C.H, C.W), "set_canvas() must match the array size"
    L = luma(rgb)
    Ls = blur(L, 2 * U)
    tex = blur(np.abs(L - Ls), 4 * U)
    fl, coh = structure(L, 6 * U)
    if flow is not None:
        fl, coh = flow.astype(np.float32), np.ones_like(L)

    info = {}
    if fg is not None:
        fgm = np.clip(fg, 0, 1).astype(np.float32)
        mode = "paper" if bg == "auto" else bg
    else:
        bgm, share, on_border = border_background(rgb, tex, bg_tol)
        info.update(bg_share=round(share, 3), bg_on_border=round(on_border, 3))
        mode = bg if bg != "auto" else ("paper" if (share > 0.18 and on_border > 0.55) else "keep")
        fgm = np.clip(1 - blur(bgm, 2.5 * U), 0, 1) if mode == "paper" else np.ones_like(L)
        if mode == "paper":
            sub = np.asarray(bgm) < 0.5
            s1 = ndi.binary_erosion(sub, iterations=1)
            s2 = ndi.binary_erosion(sub, iterations=max(1, int(round(2 * U))))
            if s1.any():
                d1, i1 = ndi.distance_transform_edt(~s1, return_indices=True)
                src = rgb[i1[0], i1[1]]
                if s2.any():
                    d2, i2 = ndi.distance_transform_edt(~s2, return_indices=True)
                    src = np.where((d2 < 5 * U)[..., None], rgb[i2[0], i2[1]], src)
                rim = (~s1) & (fgm > 0.01)
                L = luma(np.where(rim[..., None], src, rgb).astype(np.float32))

    fin, pts = focus_map(focus, fgm, L, r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x0, y0, x1, y1 = inside or (0, 0, w, h)
    d_edge = np.minimum(np.minimum(xx - x0, x1 - xx), np.minimum(yy - y0, y1 - yy)) / max(h, w)
    if mode == "keep":
        fgm = fgm * (d_edge > 0)
    fade, interest = worked_area(L, tex, fgm, mode, d_edge, r, fin)
    if not ((fgm > 0.5) & (d_edge > 0)).any():
        raise ValueError("nothing is left to draw: the whole picture was taken for background (bg='paper'). "
                         "Draw the whole picture with bg='keep' (--bg keep), or lower bg_tol (--bg-tol), or check the crop.")
    guess, cen = view_scale(L, (fgm > 0.5) & (d_edge > 0))
    near = guess if view in (None, "auto") else (VIEWS[view] if isinstance(view, str) else float(view))
    info.update(view=("auto %.2f" % near) if view in (None, "auto") else view, form_scale=round(cen, 2))
    hl = highlights(L, fgm, near)


    acc = np.zeros_like(L)
    for (x, y, rx, ry) in (accents or []):
        acc = np.maximum(acc, np.exp(-(((xx - x * w) / (rx * w)) ** 2 + ((yy - y * h) / (ry * h)) ** 2)))

    smooth = smoothstep(0.030, 0.012, tex)
    flat, _ = plain_areas(rgb, tex)
    flat, speck = specks_stay_plain(flat, hl)
    info.update(bg_mode=mode, focus=[tuple(round(float(v), 3) for v in p) for p in pts])
    return Scene(rgb=rgb, lum=L, fg=fgm, bg_mode=mode, flow=fl, coh=coh, texture=tex, smooth=smooth,
                 focus=fin.astype(np.float32), fade=fade.astype(np.float32), hl=hl.astype(np.float32),
                 accent=acc.astype(np.float32), tone=tone, name=name, info=info, seed=seed, flat=flat, speck=speck,
                 inside=(x0, y0, x1, y1), d_edge=d_edge.astype(np.float32), interest=interest,
                 near=float(near), reach=float(0.70 + 0.30 * near), face=face, coat=coat, key=key)


def from_photo(path, long_side=1200, ss=2, mark=1.0, crop=None, margin=0.0, **kw):
    im = Image.open(path)
    im.draft("RGB", (long_side * ss * 2, long_side * ss * 2))
    im = im.convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    w, h = im.size
    mo = margin * long_side
    k = (long_side - 2 * mo) / max(w, h)
    set_canvas(round(w * k + 2 * mo), round(h * k + 2 * mo), ss, mark)
    m = int(round(margin * max(C.W, C.H)))
    pw, ph = C.W - 2 * m, C.H - 2 * m
    rgb = np.asarray(im.resize((pw, ph), Image.LANCZOS), np.float32) / 255
    if m:
        rgb = np.pad(rgb, ((m, m), (m, m), (0, 0)), mode="edge")
        fx, fy = pw / C.W, ph / C.H
        ox, oy = m / C.W, m / C.H
        if kw.get("focus"):
            kw["focus"] = [(ox + p[0] * fx, oy + p[1] * fy) + tuple(v * max(pw, ph) / max(C.W, C.H) for v in p[2:]) for p in kw["focus"]]
        if kw.get("accents"):
            kw["accents"] = [(ox + a[0] * fx, oy + a[1] * fy, a[2] * fx, a[3] * fy) for a in kw["accents"]]
    return from_arrays(rgb, name=Path(path).stem, inside=(m, m, C.W - m, C.H - m), **kw)


def preview(scene, path, box=None):
    from PIL import ImageDraw

    def g(a):
        return np.repeat(np.clip(a, 0, 1)[..., None], 3, -1)
    x0, y0, x1, y1 = scene.inside
    paper = np.ones(scene.lum.shape, bool)
    paper[y0:y1, x0:x1] = False
    rgb = np.where(paper[..., None], 0.5, scene.rgb)
    subject = np.where(paper[..., None], 0.5, scene.rgb * (0.25 + 0.75 * scene.fg[..., None]))
    out_ = (1 - scene.fade)[..., None]
    grey = g(0.25 + 0.75 * scene.lum) * (1 - 0.75 * out_) + 0.75 * out_ * np.array([0.55, 0.15, 0.75])
    marks = grey * (1 - 0.45 * scene.focus[..., None]) + 0.45 * scene.focus[..., None] * np.array([1.0, 0.9, 0.2])
    marks = np.where(scene.hl[..., None] > 0.5, np.array([1.0, 0.1, 0.1]), marks)
    marks = lerp(marks, np.array([0.1, 0.35, 1.0]), np.clip(1.6 * scene.accent, 0, 1)[..., None] * 0.8)
    plain = g(scene.smooth * 0.6)
    plain[..., 1] = np.maximum(plain[..., 1], scene.flat)
    plain = np.where(paper[..., None], 0.5, plain)
    marks = np.where(paper[..., None], 0.5, marks)
    panels = [(rgb, "photo"), (subject, "subject (dark = left as bare paper)"),
              (marks, "violet = fades out to paper; yellow = focus; red = highlights; blue = accents"),
              (plain, "plain passages (green), smooth (grey)")]
    if box:
        bx0, by0 = x0 + box[0] * (x1 - x0), y0 + box[1] * (y1 - y0)
        bx1, by1 = x0 + box[2] * (x1 - x0), y0 + box[3] * (y1 - y0)
        panels = [(p[int(by0):int(by1), int(bx0):int(bx1)], t) for p, t in panels]
    tiles = []
    for p, t in panels:
        im = Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8))
        k = 800 / max(im.size)
        im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, im.size[0], 13), fill=(0, 0, 0))
        d.text((3, 1), t, fill=(255, 255, 255))
        tiles.append(im)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (2 * w + 4, 2 * h + 4), (128, 128, 128))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 2) * (w + 4), (i // 2) * (h + 4)))
    sheet.save(path, quality=88)
