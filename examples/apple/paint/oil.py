import math
import numpy as np
from PIL import Image, ImageDraw
from .common import S, U, rng, znoise, uni, smoothstep, lerp, blur, to_img


def saturate(rgb, k):
    l = (rgb @ np.array([0.30, 0.59, 0.11], np.float32))[..., None]
    return np.clip(l + (rgb - l) * k, 0, 1)


def _ss(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Painter:
    def __init__(self, base, r):
        self.c = to_img(base)
        self.h = Image.new("L", (S, S), 0)
        self.dc = ImageDraw.Draw(self.c)
        self.dh = ImageDraw.Draw(self.h)
        self.r = r

    def stroke(self, pts, w, color, load=1.0, mix=0.30, taper=1.0):
        r = self.r
        pts = np.asarray(pts, float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        L = seg.sum()
        if L < 1:
            return
        n = max(7, int(L / (w * 0.20)))
        t = np.concatenate([[0], np.cumsum(seg)]) / L
        tt = np.linspace(0, 1, n + 1)
        px = np.interp(tt, t, pts[:, 0])
        py = np.interp(tt, t, pts[:, 1])
        tx, ty = np.gradient(px), np.gradient(py)
        nrm = np.hypot(tx, ty) + 1e-9
        nxv, nyv = (-ty / nrm).tolist(), (tx / nrm).tolist()
        px, py = px.tolist(), py.tolist()
        t_in, t_out = r.uniform(0.16, 0.28), r.uniform(0.50, 0.68)
        prof = ((1 - 0.70 * taper * (1 - _ss(0.0, t_in, tt))) * (1 - 0.72 * taper * _ss(t_out, 1.0, tt))).tolist()
        B = max(4, int(w / (2.3 * U)))
        bw = max(2, int(round(w / B * 1.9)))
        vs = (np.linspace(-0.5, 0.5, B) + r.normal(0, 0.25 / B, B)).tolist()
        val = r.normal(0, 0.045, B).tolist()
        hue = r.normal(0, 0.012, (B, 3)).tolist()
        hj = r.normal(0, 20, B).tolist()
        rnd = r.uniform(0, 1, (B, 3)).tolist()
        skip = r.uniform(0, 1, (B, n)).tolist()
        getpix = self.c.getpixel
        cr, cg, cb_ = (float(v) * 255 for v in color)
        for b in range(B):
            v = vs[b]
            edge = min(1.0, abs(v) * 2)
            k = 1 + val[b]
            br = min(255.0, max(0.0, cr * k + hue[b][0] * 255))
            bg = min(255.0, max(0.0, cg * k + hue[b][1] * 255))
            bb = min(255.0, max(0.0, cb_ * k + hue[b][2] * 255))
            t0 = 0.16 * edge * edge * (0.6 + 0.8 * rnd[b][0])
            t1 = 1.0 - (0.03 + 0.26 * edge ** 1.5) * (0.6 + 0.8 * rnd[b][1])
            td = 0.55 + 0.40 * rnd[b][2] - 0.15 * edge
            j0, j1 = int(t0 * n), max(int(t0 * n) + 1, int(t1 * n))
            hb = 88 + 60 * edge * edge + hj[b]
            pk = None
            o = v * w * prof[j0]
            x0, y0 = px[j0] + nxv[j0] * o, py[j0] + nyv[j0] * o
            for j in range(j0, j1):
                tj = (j + 1) / n
                o = v * w * prof[j + 1]
                x1, y1 = px[j + 1] + nxv[j + 1] * o, py[j + 1] + nyv[j + 1] * o
                dry = max(0.0, (tj - td) / max(1e-3, 1 - td))
                if skip[b][j] < 0.80 * dry:
                    x0, y0 = x1, y1
                    continue
                xm, ym = int((x0 + x1) / 2), int((y0 + y1) / 2)
                if 0 <= xm < S and 0 <= ym < S:
                    p = getpix((xm, ym))
                    pk = p if pk is None else (pk[0] * 0.5 + p[0] * 0.5, pk[1] * 0.5 + p[1] * 0.5, pk[2] * 0.5 + p[2] * 0.5)
                    m = min(0.85, mix * (0.30 + 0.70 * tj) + 0.55 * dry)
                    c = (int(br + (pk[0] - br) * m), int(bg + (pk[1] - bg) * m), int(bb + (pk[2] - bb) * m))
                else:
                    c = (int(br), int(bg), int(bb))
                blob = 38 * max(0.0, 1 - tj / 0.16)
                hh = int(min(255, max(0, (hb + blob - 55 * tj - 45 * dry) * load)))
                self.dc.line([(x0, y0), (x1, y1)], fill=c, width=bw)
                self.dh.line([(x0, y0), (x1, y1)], fill=hh, width=bw)
                x0, y0 = x1, y1


def paint_layer(pt, ref, A, region, w, grid, thr, r, maxsteps, first=False, jit=0.035):
    refb = blur(ref, w * 0.30)
    cur = np.asarray(pt.c, np.float32) / 255
    errb = blur(np.abs(cur - refb).sum(-1), grid * 0.5)
    m = int(S / grid) + 1
    cells = [(i, j) for i in range(m) for j in range(m)]
    r.shuffle(cells)
    count = 0
    for i, j in cells:
        x, y = (i + r.uniform(0.1, 0.9)) * grid, (j + r.uniform(0.1, 0.9)) * grid
        if x >= S or y >= S:
            continue
        xi, yi = int(x), int(y)
        if not first and errb[yi, xi] < thr:
            continue
        col = refb[yi, xi]
        reg0 = region[yi, xi]
        ang = float(A[yi, xi]) + r.normal(0, 0.18)
        if r.uniform() < 0.5:
            ang += math.pi
        step = w * 0.55

        def grow(x_, y_, ang_, steps):
            out = []
            for k in range(steps):
                nx_, ny_ = x_ + math.cos(ang_) * step, y_ + math.sin(ang_) * step
                if not (-1.5 * w <= nx_ < S + 1.5 * w and -1.5 * w <= ny_ < S + 1.5 * w):
                    break
                xj, yj = min(S - 1, max(0, int(nx_))), min(S - 1, max(0, int(ny_)))
                if not first and region[yj, xj] != reg0:
                    break
                rc = refb[yj, xj]
                if k >= 1 and np.abs(rc - col).sum() > np.abs(rc - cur[yj, xj]).sum() + 0.05:
                    break
                x_, y_ = nx_, ny_
                out.append((x_, y_))
                a2 = float(A[yj, xj])
                if math.cos(a2 - ang_) < 0:
                    a2 += math.pi
                ang_ = a2 + r.normal(0, 0.08)
            return out, ang_

        fwd, a_end = grow(x, y, ang, int(maxsteps))
        back, _ = grow(x, y, ang + math.pi, int(maxsteps * 0.6))
        pts = back[::-1] + [(x, y)] + fwd
        while len(pts) < 4:
            lx, ly = pts[-1]
            pts.append((lx + math.cos(a_end) * step * 0.8, ly + math.sin(a_end) * step * 0.8))
        c = np.clip(col * (1 + r.normal(0, jit)) + r.normal(0, jit * 0.6, 3), 0, 1)
        pt.stroke(pts, w * r.uniform(0.8, 1.15), c)
        count += 1
    return count


def render(sc, seed=31):
    r = rng(seed)
    a, table = sc["amask"], sc["table"]
    ref = saturate(sc["rgb"], 1.18)
    n1, n2 = znoise(140 * U, r)[..., None], znoise(90 * U, r)[..., None]
    drift = n1 * np.array([0.030, -0.004, -0.030]) + n2 * np.array([-0.015, 0.020, 0.012])
    ref = np.clip(ref + drift * (1 - 0.6 * a[..., None]), 0, 1).astype(np.float32)

    region = np.zeros((S, S), np.int8)
    region[table > 0.5] = 1
    region[a > 0.5] = 2

    A = np.where(a > 0.5, sc["meridian"] + 0.35 * znoise(60 * U, r),
                 np.where(table > 0.5, 0.0 + 0.22 * znoise(120 * U, r), -0.85 + 0.75 * znoise(220 * U, r)))
    A = np.where((sc["shadow"] > 0.25) & (a < 0.5), 0.05, A).astype(np.float32)

    ground = np.array([0.50, 0.33, 0.20]) * (1 + 0.06 * znoise(40 * U, r)[..., None])
    pt = Painter(ground, r)
    paint_layer(pt, ref, A, region, 66 * U, 66 * U * 0.55, 0, r, 7, first=True, jit=0.05)
    paint_layer(pt, ref, A, region, 38 * U, 38 * U * 0.60, 0.07, r, 6)
    paint_layer(pt, ref, A, region, 21 * U, 21 * U * 0.70, 0.09, r, 6)
    detail = np.where(a > 0.5, 2, region).astype(np.int8)
    paint_layer(pt, ref, A, detail, 11 * U, 11 * U * 0.75, 0.13, r, 5, jit=0.03)

    sp = sc["stem_pts"]
    pt.stroke(sp[::-4], 10 * U, (0.20, 0.12, 0.07), mix=0.15, taper=0.45)
    pt.stroke(sp[-3:8:-4] + np.array([-2.2 * U, 0]), 4.0 * U, (0.44, 0.30, 0.16), mix=0.35, taper=0.6)
    cavx, cavy = sc["cav"]
    ca, cb = sc["ca"], sc["cb"]
    pt.stroke([(cavx - 0.35 * ca, cavy + 0.1 * cb), (cavx + 0.05 * ca, cavy + 0.5 * cb)], 7 * U, (0.34, 0.13, 0.06), mix=0.6)
    hx, hy = sc["hl"]
    R = sc["R"]
    pt.stroke([(hx - 0.07 * R, hy + 0.03 * R), (hx + 0.02 * R, hy - 0.02 * R), (hx + 0.08 * R, hy - 0.03 * R)], 15 * U,
              (1.0, 0.93, 0.84), load=1.3, mix=0.22)
    pt.stroke([(hx - 0.03 * R, hy - 0.005 * R), (hx + 0.04 * R, hy - 0.02 * R)], 9 * U, (1.0, 0.99, 0.95), load=1.5, mix=0.08)

    col = np.asarray(pt.c, np.float32) / 255
    h = np.asarray(pt.h, np.float32) / 255
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    p = 3.6 * U
    weave = np.sin(xx * 2 * np.pi / p) * np.sin(yy * 2 * np.pi / p)
    h = blur(h, 1.3 * U) + 0.012 * weave * (1.1 - h)
    gy, gx = np.gradient(h)
    relief = (0.5 * gx + 0.62 * gy) * (2.4 * U)
    relief = np.clip(relief, -0.6, 0.6)
    out = col * (1 + 1.05 * relief[..., None])
    gloss = np.clip(relief - 0.16, 0, 1) * 0.9
    out = out + gloss[..., None] * np.array([1.0, 0.98, 0.94])
    return np.clip(out, 0, 1)
