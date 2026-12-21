import math
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from scipy import ndimage as ndi
from .common import S, U, rng, znoise, fbm, uni, smoothstep, lerp, blur, to_img, sample
from .oil import saturate

STICKS = np.array([
    (0.80, 0.10, 0.12), (0.65, 0.06, 0.10), (0.45, 0.05, 0.10), (0.92, 0.25, 0.18), (0.95, 0.42, 0.30), (0.98, 0.62, 0.50),
    (0.95, 0.55, 0.15), (0.98, 0.75, 0.25), (0.97, 0.88, 0.50), (0.99, 0.95, 0.78),
    (0.60, 0.70, 0.25), (0.75, 0.80, 0.40), (0.35, 0.50, 0.30),
    (0.35, 0.15, 0.35), (0.25, 0.12, 0.30), (0.40, 0.30, 0.55), (0.30, 0.35, 0.60), (0.20, 0.25, 0.45), (0.55, 0.60, 0.80),
    (0.45, 0.65, 0.68), (0.62, 0.78, 0.78), (0.30, 0.48, 0.52), (0.78, 0.86, 0.82), (0.22, 0.36, 0.42),
    (0.85, 0.72, 0.50), (0.93, 0.85, 0.66), (0.70, 0.55, 0.35), (0.50, 0.36, 0.24), (0.30, 0.20, 0.15), (0.97, 0.94, 0.86),
    (0.85, 0.85, 0.85), (0.60, 0.60, 0.62), (1.0, 1.0, 1.0),
], np.float32)


def stick(col, r, tau=0.06):
    d = np.sqrt(((STICKS - col) ** 2).sum(1))
    p = np.exp(-((d - d.min()) / tau) ** 2)
    return STICKS[r.choice(len(STICKS), p=p / p.sum())]


def paper_texture(r):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    p = 3.3 * U
    k = 2 * np.pi / p
    wob = 1.2 * U * znoise(40 * U, r)
    hexg = sum(np.cos(k * ((xx + wob) * math.cos(t) + (yy - wob) * math.sin(t))) for t in (0.0, math.pi / 3, 2 * math.pi / 3))
    z = hexg / 1.5 + 0.9 * fbm([0.7 * U, 1.8 * U], [1.0, 0.6], r)
    return uni((z - z.mean()) / z.std())


def soft_stroke(im, mk, px, py, widths, press, col):
    wmax = float(max(widths))
    pad = int(wmax * 0.9) + 3
    x0, y0 = max(0, int(min(px) - pad)), max(0, int(min(py) - pad))
    x1, y1 = min(S, int(max(px) + pad) + 1), min(S, int(max(py) + pad) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    small = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(small)
    n = len(px) - 1
    for j in range(n + 1):
        v = int(255 * min(1.0, press[j]))
        rad = widths[j] / 2
        d.ellipse([px[j] - x0 - rad, py[j] - y0 - rad, px[j] - x0 + rad, py[j] - y0 + rad], fill=v)
        if j < n:
            vm = int(255 * min(1.0, 0.5 * (press[j] + press[j + 1])))
            d.line([(px[j] - x0, py[j] - y0), (px[j + 1] - x0, py[j + 1] - y0)], fill=vm,
                   width=max(1, int(0.5 * (widths[j] + widths[j + 1]))))
    small = small.filter(ImageFilter.GaussianBlur(max(0.8, 0.10 * wmax)))
    box = (x0, y0, x1, y1)
    mk.paste(ImageChops.lighter(mk.crop(box), small), box)
    im.paste(tuple(int(v * 255) for v in col), box, small.point(lambda v: min(255, int(v * 1.8))))


def stroke_shape(r, L, w, pressure, n=12, flick=None):
    t = np.linspace(0, 1, n + 1)
    flick = r.uniform() < 0.7 if flick is None else flick
    if flick:
        t_in, t_out = r.uniform(0.08, 0.20), r.uniform(0.40, 0.62)
    else:
        t_in, t_out = r.uniform(0.20, 0.35), r.uniform(0.62, 0.78)
    env = smoothstep(0.0, t_in, t) ** 0.8 * (1 - smoothstep(t_out, 1.0, t)) ** 1.2
    press = pressure * (0.10 + 0.90 * env) * (1 + 0.10 * np.sin(t * r.uniform(6, 14) + r.uniform(0, 6)))
    widths = w * (0.50 + 0.50 * smoothstep(0.0, t_in * 0.8, t)) * (1 - 0.45 * smoothstep(t_out, 1.0, t))
    return t, press, np.maximum(widths, 2.0)


def pass_strokes(canvas, grain, ref, dens, region, ang_fn, r, width, length, spacing, pressure, soft, jit, accent=None):
    im = to_img(canvas)
    mk = Image.new("L", (S, S), 0)
    lmean = 0.5 * (length[0] + length[1])
    g = math.sqrt(lmean * spacing)
    m = int(S / g) + 1
    idx = r.permutation(m * m)
    lum = ref @ np.array([0.30, 0.59, 0.11], np.float32)
    for i in idx:
        x, y = (i % m + r.uniform()) * g, (i // m + r.uniform()) * g
        if x >= S or y >= S:
            continue
        xi, yi = int(x), int(y)
        if r.uniform() > dens[yi, xi]:
            continue
        col = ref[yi, xi] + r.normal(0, jit, 3)
        if accent is not None:
            col = accent(col, lum[yi, xi], region[yi, xi], r)
        col = stick(col, r)
        ang = ang_fn(x, y, region[yi, xi]) + r.normal(0, 0.13)
        if r.uniform() < 0.25:
            ang += math.pi
        L = r.uniform(*length) * 1.25
        ux, uy = math.cos(ang), math.sin(ang)
        for _ in range(3):
            xa, ya, xb, yb = x - ux * L / 2, y - uy * L / 2, x + ux * L / 2, y + uy * L / 2
            ok = (sample(region, xa, ya) == region[yi, xi]) and (sample(region, xb, yb) == region[yi, xi])
            if ok:
                break
            L *= 0.6
        t, press, widths = stroke_shape(r, L, width * r.uniform(0.7, 1.25), pressure * r.uniform(0.75, 1.2))
        c = r.normal(0, 0.07) * L
        ts = 2 * t - 1
        px = x + ts * ux * L / 2 - uy * c * (1 - ts ** 2)
        py = y + ts * uy * L / 2 + ux * c * (1 - ts ** 2)
        soft_stroke(im, mk, px.tolist(), py.tolist(), widths.tolist(), press.tolist(), col)
    drawn = np.asarray(im, np.float32) / 255
    P = np.asarray(mk, np.float32) / 255
    dep = smoothstep(1 - P - soft, 1 - P + soft, grain) * smoothstep(0.0, 0.08, P)
    return lerp(canvas, drawn, dep[..., None])


def render(sc, seed=41):
    r = rng(seed)
    a, table, shadow = sc["amask"], sc["table"], sc["shadow"]
    xx, yy = sc["xx"], sc["yy"]
    grain = paper_texture(r)
    paper = np.array([0.40, 0.42, 0.45]) * (1 + 0.10 * (grain[..., None] - 0.5)) * (1 + 0.02 * znoise(150 * U, r)[..., None])

    lum = sc["lum"]
    wt = np.clip((lum - 0.28) / 0.32, 0, 1)[..., None]
    wall = lerp(np.array([0.24, 0.42, 0.48]), np.array([0.66, 0.82, 0.80]), wt)
    tt = np.clip((lum - 0.25) / 0.5, 0, 1)[..., None]
    tab = lerp(np.array([0.78, 0.62, 0.40]), np.array([0.98, 0.92, 0.74]), tt)
    tab = lerp(tab, np.array([0.27, 0.17, 0.40]), np.clip(shadow * 1.15, 0, 1)[..., None])
    ap = saturate(sc["rgb"], 1.3) ** 0.80
    sh = smoothstep(0.55, 0.15, sc["shade"])[..., None]
    ap = lerp(ap, np.array([0.36, 0.07, 0.26]), 0.55 * sh)
    ref = lerp(wall, tab, table[..., None])
    ref = lerp(ref, ap, a[..., None]).astype(np.float32)
    ref = lerp(ref, np.array([0.25, 0.16, 0.10], np.float32), sc["stem"][..., None]).astype(np.float32)

    region = np.zeros((S, S), np.int8)
    region[table > 0.5] = 1
    region[a > 0.5] = 2

    dist = np.hypot((xx - 0.5) / 0.52, (yy - 0.52) / 0.50) + 0.10 * znoise(70 * U, r)
    cover = np.clip(smoothstep(1.0, 0.62, dist) + a + shadow, 0, 1).astype(np.float32)

    lat = sc["meridian"] + np.pi / 2
    diag = -0.95

    def ang_fn(x, y, reg):
        if reg == 2:
            fa = float(sample(lat, x, y))
            return diag + 0.55 * math.atan2(math.sin(2 * (fa - diag)), math.cos(2 * (fa - diag))) / 2
        if reg == 1:
            return 0.12 if sample(shadow, x, y) > 0.2 else -0.25
        return diag

    def accent(col, l, reg, r_):
        u = r_.uniform()
        if reg == 2:
            if l < 0.22 and u < 0.30:
                return lerp(col, np.array([0.28, 0.22, 0.58]), 0.6)
            if l > 0.38 and u < 0.22:
                return lerp(col, np.array([0.98, 0.60, 0.22]), 0.55)
            if l > 0.30 and u > 0.90:
                return lerp(col, np.array([0.97, 0.55, 0.50]), 0.5)
        elif reg == 0 and u < 0.18:
            return lerp(col, np.array([0.50, 0.52, 0.80]), 0.5)
        elif reg == 1 and u < 0.15:
            return lerp(col, np.array([0.98, 0.76, 0.60]), 0.5)
        return col

    canvas = paper.astype(np.float32)
    rub = blur(ref, 2.5 * U)
    rub_area = np.clip(a + 0.9 * smoothstep(0.15, 0.5, shadow) * (1 - a), 0, 1)
    k = 0.70 * rub_area * (0.45 + 0.60 * grain) * (0.75 + 0.35 * uni(znoise(50 * U, r)))
    canvas = lerp(canvas, rub, k[..., None])
    canvas = pass_strokes(canvas, grain, ref, np.clip(cover * (0.85 + 0.15 * a), 0, 1), region, ang_fn, r, 17 * U,
                          (55 * U, 130 * U), 10.5 * U, 0.80, 0.20, 0.05, accent)
    canvas = pass_strokes(canvas, grain, ref, cover * (0.50 + 0.5 * a), region, ang_fn, r, 8.0 * U, (40 * U, 105 * U), 7 * U,
                          0.82, 0.22, 0.07, accent)
    r_f = np.random.default_rng(seed + 2000)
    f2 = 2
    h2 = S // f2
    yy2, xx2 = np.mgrid[0:h2, 0:h2].astype(np.float32)

    def small(x):
        return np.ascontiguousarray(x[::f2, ::f2]).astype(np.float32)

    def big(x):
        return np.asarray(Image.fromarray(x.astype(np.float32)).resize((S, S), Image.BICUBIC))

    def drag(x, ang, length, steps=9):
        out = np.zeros_like(x)
        c_, s_ = np.cos(ang), np.sin(ang)
        for k_ in np.linspace(-length / 2, length / 2, steps):
            out += ndi.map_coordinates(x, [yy2 + s_ * k_, xx2 + c_ * k_], order=1, mode="nearest")
        return out / steps

    ang_f = np.where(small(table) > 0.5, 0.10, diag + 0.9) + 0.35 * small(znoise(180 * U, r_f))
    worked = smoothstep(0.35, 0.85, cover)
    bands = Image.new("L", (h2, h2), 0)
    db = ImageDraw.Draw(bands)
    for _ in range(1100):
        x0, y0 = r_f.uniform(0, h2), r_f.uniform(0, h2)
        if worked[min(S - 1, int(y0 * f2)), min(S - 1, int(x0 * f2))] < 0.5:
            continue
        an = float(ang_f[int(y0), int(x0)]) + r_f.normal(0, 0.15)
        Lb, wb = r_f.uniform(80, 210) * U / f2, r_f.uniform(20, 36) * U / f2
        db.line([(x0 - math.cos(an) * Lb / 2, y0 - math.sin(an) * Lb / 2), (x0 + math.cos(an) * Lb / 2, y0 + math.sin(an) * Lb / 2)],
                fill=int(r_f.uniform(150, 255)), width=int(wb))
    rubmap = big(np.asarray(bands.filter(ImageFilter.GaussianBlur(2.5 * U / f2)), np.float32) / 255)
    streak = drag(r_f.standard_normal((h2, h2)).astype(np.float32), ang_f, 46 * U / f2)
    streak = big(streak / (streak.std() + 1e-9))

    def finger(cv, strength, length, m):
        cov = (smoothstep(0.03, 0.15, np.abs(cv - paper).sum(-1)) * m).astype(np.float32)
        cs = small(cov)
        den = drag(cs, ang_f, length / f2) + 1e-3
        col = np.stack([big(drag(small(cv[..., i]) * cs, ang_f, length / f2) / den) for i in range(3)], -1)
        filled = np.clip(big(den) * 1.30 + 0.06, 0, 1) * (0.62 + 0.55 * grain)
        rubbed = lerp(paper, col, np.clip(filled, 0, 1)[..., None]) * (1 + 0.030 * streak[..., None])
        return lerp(cv, rubbed, (np.clip(rubmap, 0, 1) * strength * worked * m)[..., None])

    am_ = (a > 0.5).astype(np.float32)
    canvas = finger(canvas, 0.55, 26 * U, am_)
    canvas = finger(canvas, 0.90, 40 * U, 1 - am_)
    acc = (a * (smoothstep(0.5, 0.95, sc["shade"]) + smoothstep(0.35, 0.12, sc["shade"])) * 0.55).astype(np.float32)
    canvas = pass_strokes(canvas, grain, ref, acc, region, ang_fn, r, 4.5 * U, (30 * U, 80 * U), 7 * U, 0.95, 0.25, 0.05)

    im = to_img(canvas)
    mk = Image.new("L", (S, S), 0)

    def mark(pts, col, w, p, flick=False):
        pts = np.asarray(pts, float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        L = float(seg.sum())
        if L < 1:
            return
        t, press, widths = stroke_shape(r, L, w, p, n=max(6, int(L / (3 * U))), flick=flick)
        tq = np.concatenate([[0], np.cumsum(seg)]) / L
        soft_stroke(im, mk, np.interp(t, tq, pts[:, 0]).tolist(), np.interp(t, tq, pts[:, 1]).tolist(),
                    widths.tolist(), press.tolist(), col)

    hx, hy = sc["hl"]
    R = sc["R"]
    for _ in range(5):
        o = r.normal(0, 0.03 * R, 2)
        L = r.uniform(0.10, 0.20) * R
        fa = float(sample(lat, hx, hy)) + r.normal(0, 0.2)
        mark([(hx + o[0] - math.cos(fa) * L / 2, hy + o[1] - math.sin(fa) * L / 2),
              (hx + o[0] + math.cos(fa) * L / 2, hy + o[1] + math.sin(fa) * L / 2)], (1.0, 0.98, 0.90), 7 * U, 1.0)
    sp = sc["stem_pts"]
    mark(sp[::-3], (0.22, 0.14, 0.12), 9.5 * U, 1.0)
    mark(sp[-2:4:-3] + np.array([-2 * U, 0]), (0.62, 0.46, 0.26), 3.5 * U, 0.9)
    drawn = np.asarray(im, np.float32) / 255
    P = np.asarray(mk, np.float32) / 255
    dep = smoothstep(1 - P - 0.25, 1 - P + 0.25, grain) * smoothstep(0.0, 0.08, P)
    canvas = lerp(canvas, drawn, dep[..., None])
    return np.clip(canvas, 0, 1)
