import colorsys
import math
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from scipy import ndimage as ndi
from .core import C, rng, znoise, fbm, uni, smoothstep, lerp, blur, to_img, sample, saturate, luma, fold, grid, spot_stroke

HAND = -0.95


def box_of_sticks():
    cols = []
    for i in range(12):
        h = i / 12
        for l, s in [(0.24, 0.55), (0.37, 0.70), (0.51, 0.80), (0.65, 0.75), (0.79, 0.70), (0.90, 0.60),
                     (0.34, 0.25), (0.55, 0.25), (0.76, 0.30)]:
            cols.append(colorsys.hls_to_rgb(h, l, s))
    for v in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88, 0.94):
        cols += [(v, v, v), (min(1, v * 1.05), v, v * 0.93), (v * 0.94, v * 0.99, min(1, v * 1.06))]
    cols += [(1.0, 1.0, 1.0), (0.97, 0.94, 0.86), (0.93, 0.85, 0.66), (0.50, 0.36, 0.24), (0.30, 0.20, 0.15)]
    return np.clip(np.array(cols, np.float32), 0, 1)


STICKS = box_of_sticks()
_SL = STICKS @ np.array([0.30, 0.59, 0.11], np.float32)
_SC = STICKS - _SL[:, None]


def stick(col, r, tau=0.035):
    l = float(col @ np.array([0.30, 0.59, 0.11]))
    d = np.sqrt((_SL - l) ** 2 + 3.0 * ((_SC - (col - l)) ** 2).sum(1))
    p = np.exp(-((d - d.min()) / tau) ** 2)
    return STICKS[r.choice(len(STICKS), p=p / p.sum())]


def paper_texture(r):
    U = C.U
    yy, xx = np.mgrid[0:C.H, 0:C.W].astype(np.float32)
    k = 2 * np.pi / (3.3 * U)
    wob = 1.2 * U * znoise(40 * U, r)
    hexg = sum(np.cos(k * ((xx + wob) * math.cos(t) + (yy - wob) * math.sin(t))) for t in (0.0, math.pi / 3, 2 * math.pi / 3))
    z = hexg / 1.5 + 0.9 * fbm([0.7 * U, 1.8 * U], [1.0, 0.6], r)
    return uni((z - z.mean()) / z.std())


def soft_stroke(im, mk, px, py, widths, press, col):
    wmax = float(max(widths))
    pad = int(wmax * 0.9) + 3
    x0, y0 = max(0, int(min(px) - pad)), max(0, int(min(py) - pad))
    x1, y1 = min(C.W, int(max(px) + pad) + 1), min(C.H, int(max(py) + pad) + 1)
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


def stroke_shape(r, w, pressure, n=12, flick=None):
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


def broken_colour(col, l, r, cool=0.45):
    u = r.uniform()
    if l < 0.25 and u < 0.22:
        return lerp(col, np.array([0.28, 0.22, 0.58]), cool)
    if u > 0.80:
        h, li, s = colorsys.rgb_to_hls(*np.clip(col, 0, 1).tolist())
        if s > 0.18:
            return np.array(colorsys.hls_to_rgb((h + r.choice([-1, 1]) * r.uniform(0.02, 0.05)) % 1.0, li, min(1.0, s * 1.15)))
        return col + (np.array([0.03, 0.0, -0.03]) if r.uniform() < 0.5 else np.array([-0.03, 0.0, 0.03]))
    return col


def pass_strokes(canvas, grain, ref, lum, dens, region, ang_map, r, width, length, spacing, pressure, soft, jit, broken=True,
                 stretch=1.0, cool=0.45):
    im = to_img(canvas)
    mk = Image.new("L", (C.W, C.H), 0)
    xs, ys = grid(r, math.sqrt(0.5 * (length[0] + length[1]) * spacing))
    for x, y in zip(xs.tolist(), ys.tolist()):
        xi, yi = int(x), int(y)
        if r.uniform() > dens[yi, xi]:
            continue
        base = ref[yi, xi]
        col = base * (1 + r.normal(0, jit * 1.5)) + r.normal(0, jit * 0.3, 3)
        if broken:
            col = broken_colour(col, lum[yi, xi], r, cool)
        col = stick(col, r)
        ang = float(ang_map[yi, xi]) + r.normal(0, 0.13)
        if r.uniform() < 0.25:
            ang += math.pi
        L = r.uniform(*length) * stretch
        ux, uy = math.cos(ang), math.sin(ang)
        for _ in range(3):
            xa, ya, xb, yb = x - ux * L / 2, y - uy * L / 2, x + ux * L / 2, y + uy * L / 2
            same = sample(region, xa, ya) == region[yi, xi] == sample(region, xb, yb)
            near = max(np.abs(sample(ref, xa, ya) - base).sum(), np.abs(sample(ref, xb, yb) - base).sum()) < 0.24
            if same and near:
                break
            L *= 0.6
        t, press, widths = stroke_shape(r, width * r.uniform(0.7, 1.25), pressure * r.uniform(0.75, 1.2))
        c = r.normal(0, 0.07) * L
        ts = 2 * t - 1
        px = x + ts * ux * L / 2 - uy * c * (1 - ts ** 2)
        py = y + ts * uy * L / 2 + ux * c * (1 - ts ** 2)
        soft_stroke(im, mk, px.tolist(), py.tolist(), widths.tolist(), press.tolist(), col)
    drawn = np.asarray(im, np.float32) / 255
    P = np.asarray(mk, np.float32) / 255
    dep = smoothstep(1 - P - soft, 1 - P + soft, grain) * smoothstep(0.0, 0.08, P)
    return lerp(canvas, drawn, dep[..., None]), dep


class Rub:
    F = 2
    FINGER = ((20, 36), (80, 210))
    TIP = ((14, 24), (50, 130))
    HAND = ((45, 80), (160, 420))
    STUMP = ((6, 12), (24, 70))
    STREAK = 0.020

    def __init__(self, ref, grain, sheet, ang, apart, seed):
        U, f = C.U, self.F
        self.r = np.random.default_rng(seed)
        self.grain, self.sheet = grain, sheet
        g = [self.small(blur(ref, 1.5 * U))]
        if apart is not None:
            g.append(self.small(apart)[..., None])
        self.G = np.concatenate(g, -1)
        self.h, self.w = self.G.shape[:2]
        self.Gf = self.G.reshape(-1, self.G.shape[-1])
        self.ang = self.small(ang)
        self.yy, self.xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        nz = self.r.standard_normal((self.h, self.w)).astype(np.float32)
        nz = ndi.gaussian_filter(nz, 3.0 * U / f) * 3.0 + ndi.gaussian_filter(nz, 7.0 * U / f) * 7.0
        st = self.pull(nz[..., None], 34 * U / f, tol=None)[..., 0]
        self.streak = self.big(st / (st.std() + 1e-9))
        self.done = np.zeros((C.H, C.W), np.float32)

    def small(self, x):
        return np.ascontiguousarray(x[::self.F, ::self.F]).astype(np.float32)

    def big(self, x):
        if x.ndim == 3:
            return np.stack([self.big(x[..., i]) for i in range(x.shape[-1])], -1)
        return np.asarray(Image.fromarray(x.astype(np.float32)).resize((C.W, C.H), Image.BICUBIC))

    def pull(self, X, length, tol=0.28, turn=0.0):
        n = int(np.clip(round(length / 2.5), 7, 19)) | 1
        c, s = np.cos(self.ang + turn), np.sin(self.ang + turn)
        Xf = X.reshape(-1, X.shape[-1])
        out = np.zeros_like(Xf)
        ws = np.zeros(len(Xf), np.float32)
        for k in np.linspace(-length / 2, length / 2, n):
            yi = np.clip(np.rint(self.yy + s * k), 0, self.h - 1).astype(np.intp)
            xi = np.clip(np.rint(self.xx + c * k), 0, self.w - 1).astype(np.intp)
            idx = (yi * self.w + xi).ravel()
            if tol:
                wg = np.exp(-((self.Gf[idx] - self.Gf) ** 2).sum(-1) / (2 * tol * tol)).astype(np.float32)
                out += Xf[idx] * wg[:, None]
                ws += wg
            else:
                out += Xf[idx]
                ws += 1
        return (out / ws[:, None]).reshape(X.shape)

    def passes(self, where, tool, density, turn=0.0):
        U, f, r = C.U, self.F, self.r
        (w0, w1), (l0, l1) = tool
        pool = np.flatnonzero(self.small(where).ravel() > 0.25)
        im = Image.new("L", (self.w, self.h), 0)
        if len(pool):
            n = int(density * len(pool) * (f / U) ** 2 / (0.5 * (w0 + w1) * 0.5 * (l0 + l1)))
            d = ImageDraw.Draw(im)
            for i in r.choice(pool, n):
                y0, x0 = divmod(int(i), self.w)
                an = float(self.ang[y0, x0]) + turn + r.normal(0, 0.15)
                L, wb = r.uniform(l0, l1) * U / f, max(2.0, r.uniform(w0, w1) * U / f)
                dx, dy, v = math.cos(an) * L / 2, math.sin(an) * L / 2, int(r.uniform(150, 255))
                d.line([(x0 - dx, y0 - dy), (x0 + dx, y0 + dy)], fill=v, width=int(wb))
                for ex, ey in ((x0 - dx, y0 - dy), (x0 + dx, y0 + dy)):
                    d.ellipse([ex - wb / 2, ey - wb / 2, ex + wb / 2, ey + wb / 2], fill=v)
            im = im.filter(ImageFilter.GaussianBlur(0.09 * 0.5 * (w0 + w1) * U / f))
        return self.big(np.asarray(im, np.float32) / 255)

    def streaked(self, canvas):
        return canvas * (1 + self.STREAK * self.streak * self.done)[..., None]

    def rub(self, canvas, cov, where, length, tool, density=4.0, turn=0.0, tooth=0.55, tol=0.28):
        U, f = C.U, self.F
        X = np.concatenate([canvas - self.sheet * (1 - cov[..., None]), cov[..., None]], -1)
        X = self.small(np.stack([blur(X[..., i], 1.5 * U) for i in range(4)], -1))
        Y = self.pull(X, length * U / f, tol, turn)
        col = np.clip(self.big(Y[..., :3] / (Y[..., 3:] + 1e-3)), 0, 1)
        filled = np.clip((self.big(Y[..., 3]) * 1.30 + 0.06) * (1.17 - tooth * (1 - self.grain)), 0, 1)
        rubbed = lerp(self.sheet, col, filled[..., None])
        m = (np.clip(self.passes(where, tool, density, turn), 0, 1) * np.clip(where, 0, 1)).astype(np.float32)
        self.done = 1 - (1 - self.done) * (1 - m)
        return lerp(canvas, rubbed, m[..., None]).astype(np.float32), lerp(cov, filled, m).astype(np.float32)


def render(sc, seed=41, paper=(0.40, 0.42, 0.45), verbose=True):
    U = C.U
    r = rng(seed)
    fig = sc.fg
    paper_mode = sc.bg_mode == "paper"
    k = sc.reach
    grain = paper_texture(r)
    sheet = (np.array(paper) * (1 + 0.10 * (grain[..., None] - 0.5)) * (1 + 0.02 * znoise(150 * U, r)[..., None])).astype(np.float32)

    ref = (saturate(sc.rgb, 1.25) ** 0.88).astype(np.float32)
    lum = luma(ref)
    fin = sc.fade * (0.45 + 0.55 * sc.focus)
    if paper_mode:
        cover = np.clip(fig + 0.85 * smoothstep(0.02, 0.30, blur(fig, 75 * U)) * (1 - fig), 0, 1) * sc.fade ** 1.6
        region = (fig > 0.5).astype(np.int8)
        rub_area = fig * sc.fade
    else:
        cover = sc.fade ** 1.6 * (0.78 + 0.22 * smoothstep(0.0, 0.6, sc.focus))
        region = np.zeros((C.H, C.W), np.int8)
        rub_area = cover * 0.9
    cover = cover.astype(np.float32)
    ang_map = (HAND + 0.60 * smoothstep(0.06, 0.30, sc.coh) * (fold(sc.flow, HAND) - HAND)).astype(np.float32)
    core = smoothstep(0.55, 0.90, sc.focus) * sc.fade * (fig if paper_mode else 1.0)
    busy = smoothstep(0.010, 0.035, sc.texture)
    plain = (sc.flat * (1 - 0.6 * core * smoothstep(0.5, 1.0, sc.near))).astype(np.float32)
    quiet = 1 - 0.88 * plain
    still = 1 - 0.97 * plain

    canvas = sheet
    cov = (0.78 * rub_area * (0.45 + 0.60 * grain) * (0.75 + 0.35 * uni(znoise(50 * U, r)))).astype(np.float32)
    canvas = lerp(canvas, blur(ref, 2.5 * U), cov[..., None])

    ang_f = ang_map + 0.9 * (1 - smoothstep(0.06, 0.30, sc.coh)) + 0.35 * znoise(180 * U, np.random.default_rng(seed + 2001))
    hands = Rub(ref, grain, sheet, ang_f.astype(np.float32), fig if paper_mode else None, seed + 2000)

    cool = 0.45 * float(smoothstep(0.01, 0.03, float((sc.rgb.max(-1) - sc.rgb.min(-1)).mean())))

    def marks(dens, width, length, spacing, pressure, soft, jit, **kw):
        nonlocal canvas, cov
        kw.setdefault("cool", cool)
        canvas, dep = pass_strokes(canvas, grain, ref, lum, np.clip(dens, 0, 1).astype(np.float32), region, ang_map, r,
                                   width * U, (length[0] * U * k, length[1] * U * k), spacing * U, pressure, soft, jit, **kw)
        cov = 1 - (1 - cov) * (1 - dep)
        hands.done *= 1 - dep

    marks(cover * (0.85 + 0.15 * fig) * (1 - 0.65 * busy), 17, (55, 130), 10.5, 0.80, 0.20, 0.04, stretch=1.25)
    marks(cover * (0.50 + 0.5 * smoothstep(0.2, 0.7, fin)) * quiet, 8.0, (30, 85), 6, 0.84, 0.22, 0.05)
    blend = (smoothstep(0.25, 0.85, sc.fade) * np.clip(cover * 1.2, 0, 1) * (0.58 + 0.42 * sc.smooth) * (1 - 0.30 * busy)).astype(np.float32)
    canvas, cov = hands.rub(canvas, cov, blend, 26, Rub.FINGER, 4.4)
    canvas, cov = hands.rub(canvas, cov, (blend * sc.smooth).astype(np.float32), 40, Rub.FINGER, 3.0, turn=1.0)
    hand = (plain * np.clip(cover * 1.3, 0, 1) * smoothstep(0.10, 0.50, sc.fade)).astype(np.float32)
    canvas, cov = hands.rub(canvas, cov, hand, 40, Rub.HAND, 4.0, tooth=0.40)
    canvas, cov = hands.rub(canvas, cov, (hand * smoothstep(0.5, 0.9, blur(plain, 6 * U))).astype(np.float32), 70, Rub.HAND, 4.0,
                            turn=0.9, tooth=0.40)
    def miss(s, lo, hi):
        return smoothstep(lo, hi, np.abs(blur(canvas, s * U) - blur(ref, s * U)).sum(-1))

    crisp = 0.50 + 0.50 * core

    marks(cover * (0.10 + 0.90 * miss(4.0, 0.08, 0.30)) * (0.45 + 0.55 * busy) * quiet * crisp, 7.0, (26, 70), 6, 0.86, 0.22, 0.045)
    marks(cover * (0.06 + 0.94 * miss(2.5, 0.10, 0.32)) * smoothstep(0.10, 0.50, fin) * still * crisp, 5.0, (18, 50), 4.8, 0.90, 0.24, 0.035)
    acc = cover * (smoothstep(0.62, 0.85, lum) + smoothstep(0.30, 0.12, lum)) * 0.55 * smoothstep(0.2, 0.7, fin) * (1 - 0.75 * blend)
    marks(acc * quiet * crisp, 4.5, (24, 64), 7, 0.95, 0.25, 0.05, broken=False)
    soften = (0.50 * smoothstep(0.25, 0.85, sc.fade) * np.clip(cover * 1.2, 0, 1) * (1 - 0.55 * core)).astype(np.float32)
    canvas, cov = hands.rub(canvas, cov, soften, 18, Rub.TIP, 3.0)
    marks(core * (0.08 + 0.92 * miss(1.8, 0.10, 0.30)) * still, 3.0, (12, 34), 4.5, 0.95, 0.25, 0.03, broken=False)
    canvas, cov = hands.rub(canvas, cov, (0.55 * core * sc.smooth).astype(np.float32), 12, Rub.STUMP, 3.0)
    canvas, cov = hands.rub(canvas, cov, (0.8 * hand).astype(np.float32), 30, Rub.HAND, 3.0, turn=-0.5, tooth=0.40)
    small = np.clip(core + sc.accent * sc.fade, 0, 1) * still
    marks(small * miss(1.3, 0.10, 0.28), 2.2, (5, 14), 3.4, 0.95, 0.25, 0.025, broken=False)
    marks(small * miss(1.0, 0.12, 0.30) * 0.7, 1.7, (3, 9), 2.8, 0.98, 0.25, 0.02, broken=False)
    canvas, cov = hands.rub(canvas, cov, (0.28 * core).astype(np.float32), 8, Rub.STUMP, 2.5, turn=0.6)

    canvas = hands.streaked(canvas)
    im = to_img(canvas)
    mk = Image.new("L", (C.W, C.H), 0)
    lab, n = ndi.label(sc.hl > 0.5)
    if n:
        sizes = ndi.sum(np.ones_like(sc.hl), lab, index=np.arange(1, n + 1))
        spk = ndi.maximum(sc.speck, lab, index=np.arange(1, n + 1))
        order = np.argsort(-sizes)
        alone = [i for i in order[14:] if spk[i] > 0.3 and sizes[i] >= 6 * U * U][:40]
        for i in list(order[:14]) + alone:
            ys, xs = np.nonzero(lab == i + 1)
            ext = max(xs.max() - xs.min(), ys.max() - ys.min())
            if sizes[i] < 6 * U * U or ext > 45 * U:
                continue
            cx, cy = xs.mean(), ys.mean()
            pts, length, thick = spot_stroke(xs, ys)
            if length > 1.8 * thick:
                t, press, widths = stroke_shape(r, float(np.clip(thick * 1.3, 2.5 * U, 9 * U)), 1.0, n=8, flick=False)
                (ax, ay), (bx, by), (dx, dy) = pts
                qx, qy = 2 * bx - 0.5 * (ax + dx), 2 * by - 0.5 * (ay + dy)
                soft_stroke(im, mk, ((1 - t) ** 2 * ax + 2 * t * (1 - t) * qx + t ** 2 * dx).tolist(),
                            ((1 - t) ** 2 * ay + 2 * t * (1 - t) * qy + t ** 2 * dy).tolist(), widths.tolist(), press.tolist(),
                            (1.0, 0.98, 0.92))
                continue
            a = float(ang_map[int(cy), int(cx)])
            Ln = float(np.clip(ext, 8 * U, 22 * U))
            t, press, widths = stroke_shape(r, float(np.clip(ext * 0.5, 4 * U, 9 * U)), 1.0, n=8, flick=False)
            ts = 2 * t - 1
            soft_stroke(im, mk, (cx + ts * math.cos(a) * Ln / 2).tolist(), (cy + ts * math.sin(a) * Ln / 2).tolist(),
                        widths.tolist(), press.tolist(), (1.0, 0.98, 0.92))
    P = np.asarray(mk, np.float32) / 255
    dep = smoothstep(1 - P - 0.25, 1 - P + 0.25, grain) * smoothstep(0.0, 0.08, P)
    canvas = lerp(canvas, np.asarray(im, np.float32) / 255, dep[..., None])
    if verbose:
        m = cover > 0.8
        print("  pastel: mean |drawn-ref| %.3f where covered, blended over %.0f%% of the sheet, plain passages %.0f%%" % (
            float(np.abs(blur(canvas, 4 * U) - blur(ref, 4 * U))[m].mean()), 100 * float((blend > 0.4).mean()),
            100 * float((hand > 0.5).mean())))
    return np.clip(canvas, 0, 1)
