import math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from .common import S, U, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure


def ink_stroke(pts, wmax, r, tone=0.6, grad=(1.0, 0.4), dry=0.1, wet=0.5, profile=None, streak=0.06):
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    L = seg.sum()
    n = max(8, int(L / (3.0 * U)))
    t0 = np.concatenate([[0], np.cumsum(seg)]) / L
    tt = np.linspace(0, 1, n + 1)
    px, py = np.interp(tt, t0, pts[:, 0]), np.interp(tt, t0, pts[:, 1])
    px, py = ndi.gaussian_filter1d(px, 3, mode="nearest"), ndi.gaussian_filter1d(py, 3, mode="nearest")
    tx, ty = np.gradient(px), np.gradient(py)
    nrm = np.hypot(tx, ty) + 1e-9
    nxv, nyv = -ty / nrm, tx / nrm
    if profile is None:
        profile = lambda t: smoothstep(0.0, 0.10, t) ** 0.6 * (1 - 0.55 * smoothstep(0.6, 1.0, t))
    wid = wmax * profile(tt)
    B = max(6, int(wmax / (1.5 * U)))
    v = np.linspace(-0.5, 0.5, B)
    hair = ndi.gaussian_filter1d(r.standard_normal(B), 2.0, mode="nearest")
    load = lerp(grad[0], grad[1], v + 0.5) * (1 + streak * hair / (hair.std() + 1e-9))
    kas = ndi.gaussian_filter(r.standard_normal((B, n + 1)), (1.3, max(2.0, n * 0.10)))
    kas = uni((kas - kas.mean()) / kas.std())
    dryness = np.clip(dry * (0.10 + 1.15 * tt[None, :] ** 1.3) + 0.35 * dry * (2 * np.abs(v[:, None])) ** 2, 0, 0.97)
    on = kas > dryness
    jj = np.arange(n + 1)[None, :]
    on &= (jj >= (n * r.uniform(0, 0.03, B)).astype(int)[:, None]) & (jj <= n - (n * r.uniform(0, 0.08, B)).astype(int)[:, None])
    alpha = np.clip(tone * load[:, None] * (1 - 0.30 * (0.3 + dry) * tt[None, :]), 0.02, 1)

    cov_im, tone_im, foot_im = (Image.new("L", (S, S), 0) for _ in range(3))
    dcov, dtone, dfoot = ImageDraw.Draw(cov_im), ImageDraw.Draw(tone_im), ImageDraw.Draw(foot_im)
    bw = max(2, int(round(2.4 * U)))
    X = px[None, :] + nxv[None, :] * v[:, None] * wid[None, :]
    Y = py[None, :] + nyv[None, :] * v[:, None] * wid[None, :]
    for b in range(B):
        xb, yb, ob, ab = X[b].tolist(), Y[b].tolist(), on[b], alpha[b]
        dfoot.line(list(zip(xb, yb)), fill=255, width=bw)
        for j in range(n):
            if ob[j]:
                seg_ = [(xb[j], yb[j]), (xb[j + 1], yb[j + 1])]
                dcov.line(seg_, fill=255, width=bw)
                dtone.line(seg_, fill=int(255 * ab[j]), width=bw)
    C = np.asarray(cov_im, np.float32) / 255
    Tn = np.asarray(tone_im, np.float32) / 255
    out = np.zeros_like(C)
    ys, xs = np.nonzero(C > 0)
    if len(xs) == 0:
        return out
    pad = int(50 * U)
    x0, x1 = max(0, xs.min() - pad), min(S, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(S, ys.max() + pad)
    C, Tn = C[y0:y1, x0:x1], Tn[y0:y1, x0:x1]
    F = np.asarray(foot_im, np.float32)[y0:y1, x0:x1] / 255
    h, w = C.shape
    m = max(h, w)
    near = blur(Tn, 4 * U) / (blur(C, 4 * U) + 1e-3)
    fine = blur(Tn, 1.0 * U) / (blur(C, 1.0 * U) + 1e-3)
    far = blur(Tn, 14 * U) / (blur(C, 14 * U) + 1e-3)
    k = smoothstep(0.03, 0.25, blur(C, 4 * U))
    tone_f = lerp(far, lerp(near, fine, 0.18), k)
    Fb = blur(F, 1.0 * U)
    gaps = np.clip(blur(C, 0.8 * U) / (blur(F, 0.8 * U) + 1e-3), 0, 1)
    gaps = np.maximum(gaps, wet * 0.55 * blur(gaps, 3 * U))
    M = Fb
    if wet > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = wet * U * (1.3 * znoise(3 * U, r, m)[:h, :w] + 4.0 * znoise(22 * U, r, m)[:h, :w])
        dy = wet * U * (1.3 * znoise(3 * U, r, m)[:h, :w] + 4.0 * znoise(22 * U, r, m)[:h, :w])
        Mw = ndi.map_coordinates(M, [yy + dy, xx + dx], order=1, mode="nearest")
        core = blur(Mw, wet * 1.8 * U)
        fib = uni(znoise(2.0 * U, r, m)[:h, :w])
        halo = smoothstep(0.06, 0.45, blur(Mw, wet * 9 * U) * (0.6 + 0.8 * fib))
        pool = np.clip(core - blur(core, 5 * U), 0, 1)
        M = np.maximum(core, 0.40 * wet * halo) + 0.55 * wet * pool
    out[y0:y1, x0:x1] = tone_f * M * gaps
    return out


def arc(cx, cy, rx, ry, a0, a1, n=60):
    t = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def washi(r):
    cloud = 1 + 0.018 * znoise(180 * U, r) + 0.010 * znoise(40 * U, r)
    tooth = 1 + 0.012 * fbm([0.7 * U, 2 * U], [1, 0.7], r)
    P = Pressure()
    for _ in range(520):
        x, y = r.uniform(0, S, 2)
        ang = r.uniform(0, math.pi)
        L = r.uniform(25, 110) * U
        c = r.normal(0, 0.25) * L
        ts = np.linspace(-1, 1, 6)
        px = x + ts * math.cos(ang) * L / 2 - math.sin(ang) * c * (1 - ts ** 2)
        py = y + ts * math.sin(ang) * L / 2 + math.cos(ang) * c * (1 - ts ** 2)
        P.line(list(zip(px.tolist(), py.tolist())), r.uniform(0.02, 0.07), r.uniform(0.8, 1.6) * U)
    fibres = P.array()
    base = np.array([0.948, 0.928, 0.872])
    paper = base * (cloud * tooth)[..., None]
    return paper * (1 - fibres[..., None] * np.array([0.55, 0.6, 0.8]))


def render(sc, seed=53):
    r = rng(seed)
    cx, cy, R = sc["cx"], sc["cy"] + 0.02 * S, sc["R"]
    D = np.zeros((S, S), np.float32)

    gy = cy + 0.93 * R
    D += ink_stroke([(cx - 0.50 * R, gy + 0.02 * R), (cx + 0.4 * R, gy + 0.05 * R), (cx + 1.80 * R, gy - 0.01 * R)], 0.24 * R, r,
                    tone=0.20, grad=(0.5, 1.0), dry=0.55, wet=0.9)
    D += ink_stroke([(cx + 0.10 * R, gy + 0.11 * R), (cx + 0.9 * R, gy + 0.13 * R), (cx + 1.30 * R, gy + 0.10 * R)], 0.10 * R, r,
                    tone=0.36, grad=(1.0, 0.5), dry=0.80, wet=0.5)

    body = lambda t: (0.05 + 0.95 * smoothstep(0.0, 0.20, t)) * (1 - 0.60 * smoothstep(0.65, 1.0, t))
    D += ink_stroke(arc(cx - 0.02 * R, cy + 0.03 * R, 0.62 * R, 0.56 * R, -90, -272), 0.60 * R, r,
                    tone=0.42, grad=(0.22, 1.0), dry=0.45, wet=0.8, profile=body)
    D += ink_stroke(arc(cx + 0.03 * R, cy + 0.03 * R, 0.52 * R, 0.50 * R, -100, 112), 0.86 * R, r,
                    tone=0.82, grad=(1.0, 0.24), dry=0.28, wet=0.75, profile=body)
    cavx, cavy = cx + 0.01 * R, cy - 0.66 * R
    D += ink_stroke(arc(cavx, cavy - 0.07 * R, 0.20 * R, 0.10 * R, 168, 12), 0.055 * R, r,
                    tone=0.95, grad=(1.0, 0.8), dry=0.30, wet=0.40,
                    profile=lambda t: np.sin(np.pi * np.clip(t, 0, 1)) ** 0.7 + 0.05)
    stem = [(cavx + 0.00 * R, cavy + 0.03 * R), (cavx + 0.00 * R, cavy - 0.20 * R), (cavx + 0.06 * R, cavy - 0.40 * R),
            (cavx + 0.16 * R, cavy - 0.56 * R)]
    D += ink_stroke(stem, 0.075 * R, r, tone=1.0, grad=(1.0, 0.9), dry=0.55, wet=0.2,
                    profile=lambda t: 0.55 + 0.45 * smoothstep(0.75, 1.0, t) + 0.3 * smoothstep(0.12, 0.0, t))
    lx, ly = cavx + 0.14 * R, cavy - 0.50 * R
    leaf = [(lx, ly), (lx + 0.20 * R, ly - 0.14 * R), (lx + 0.46 * R, ly - 0.16 * R), (lx + 0.70 * R, ly - 0.04 * R)]
    D += ink_stroke(leaf, 0.27 * R, r, tone=0.60, grad=(0.40, 1.0), dry=0.40, wet=0.6,
                    profile=lambda t: np.sin(np.pi * np.clip(t, 0, 1) ** 0.75) ** 0.9 + 0.02)
    vein = [(lx + 0.04 * R, ly - 0.03 * R), (lx + 0.24 * R, ly - 0.13 * R), (lx + 0.46 * R, ly - 0.14 * R), (lx + 0.62 * R, ly - 0.07 * R)]
    D += ink_stroke(vein, 0.016 * R, r, tone=0.85, grad=(1, 1), dry=0.55, wet=0.2, profile=lambda t: 1 - 0.7 * t)

    P = Pressure()
    for _ in range(5):
        x, y = cx + r.normal(1.15 * R, 0.4 * R), cy + r.normal(1.10 * R, 0.08 * R)
        P.dot(x, y, r.uniform(1.0, 3.2) * U, r.uniform(0.4, 0.85))
    D += blur(P.array(), 1.0 * U)

    paper = washi(r)
    resist = 1 - 0.10 * uni(znoise(1.0 * U, r)) ** 3
    k = 3.1 * D[..., None] * resist[..., None] * np.array([1.0, 0.985, 0.94])
    out = paper * np.exp(-k)
    return np.clip(out, 0, 1)
