import math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from .core import C, rng, znoise, uni, smoothstep, lerp, blur, to_img, saturate, fold, luma, spot_stroke


PRESENCE = 0.40


def _ss(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Painter:
    def __init__(self, base, r):
        self.c = to_img(base)
        self.h = Image.new("L", (C.W, C.H), 0)
        self.dc = ImageDraw.Draw(self.c)
        self.dh = ImageDraw.Draw(self.h)
        self.r = r

    def stroke(self, pts, w, color, load=1.0, mix=None, taper=1.0, flat=0.0):
        r, U, W, H = self.r, C.U, C.W, C.H
        mix = (0.30 + 0.22 * (1 - PRESENCE)) if mix is None else mix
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
        val = r.normal(0, (0.045 + 0.030 * flat) * (0.25 + 0.75 * PRESENCE), B).tolist()
        ends = 1.0 - 0.55 * flat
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
            t0 = ends * 0.16 * edge * edge * (0.6 + 0.8 * rnd[b][0]) + 0.05 * flat * rnd[b][0]
            t1 = 1.0 - ends * (0.03 + 0.26 * edge ** 1.5) * (0.6 + 0.8 * rnd[b][1]) - 0.07 * flat * rnd[b][1]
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
                if 0 <= xm < W and 0 <= ym < H:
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


def paint_layer(pt, ref, A, region, w, cell, thr, r, maxsteps, first=False, jit=0.035, gate=None, flat=0.0, taper=1.0,
                plain=None):
    W, H = C.W, C.H
    refb = blur(ref, w * 0.30)
    cur = np.asarray(pt.c, np.float32) / 255
    errb = blur(np.abs(cur - refb).sum(-1), cell * 0.5)
    if gate is not None:
        errb = errb * np.maximum(gate, smoothstep(0.24, 0.42, errb))
    nx, ny = int(W / cell) + 1, int(H / cell) + 1
    cells = [(i, j) for i in range(nx) for j in range(ny)]
    r.shuffle(cells)
    step = w * 0.55
    count = 0
    for i, j in cells:
        x, y = (i + r.uniform(0.1, 0.9)) * cell, (j + r.uniform(0.1, 0.9)) * cell
        if x >= W or y >= H:
            continue
        xi, yi = int(x), int(y)
        if not first and errb[yi, xi] < thr:
            continue
        col = refb[yi, xi]
        reg0 = region[yi, xi]
        pl = float(plain[yi, xi]) if plain is not None else 0.0
        if first and pl > 0.5 and r.uniform() < 0.45:
            continue
        ang = float(A[yi, xi]) + r.normal(0, (0.18 - 0.08 * flat) * (1 - 0.6 * pl))
        if r.uniform() < 0.5:
            ang += math.pi

        def grow(x_, y_, ang_, steps):
            out = []
            for k in range(steps):
                nx_, ny_ = x_ + math.cos(ang_) * step, y_ + math.sin(ang_) * step
                if not (-1.5 * w <= nx_ < W + 1.5 * w and -1.5 * w <= ny_ < H + 1.5 * w):
                    break
                xj, yj = min(W - 1, max(0, int(nx_))), min(H - 1, max(0, int(ny_)))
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
                ang_ = a2 + r.normal(0, 0.08 - 0.05 * flat)
            return out, ang_

        fwd, a_end = grow(x, y, ang, int(maxsteps * (1 + 0.9 * pl)))
        back, _ = grow(x, y, ang + math.pi, int(maxsteps * 0.6 * (1 + 0.9 * pl)))
        pts = back[::-1] + [(x, y)] + fwd
        while len(pts) < 4:
            lx, ly = pts[-1]
            pts.append((lx + math.cos(a_end) * step * 0.8, ly + math.sin(a_end) * step * 0.8))
        jt = jit * (1 - 0.55 * pl) * (0.25 + 0.75 * PRESENCE)
        c = np.clip(col * (1 + r.normal(0, jt)) + r.normal(0, jt * (0.6 - 0.4 * flat), 3), 0, 1)
        pt.stroke(pts, w * r.uniform(0.8, 1.15) * (1 + 0.55 * pl * first), c, flat=flat, taper=taper, load=1.0 - 0.55 * pl)
        count += 1
    return count


def render(sc, seed=31, verbose=True):
    U = C.U
    r = rng(seed)
    fig = sc.fg
    ref = saturate(sc.rgb, 1.08 + 0.08 * PRESENCE)
    if sc.bg_mode == "paper":
        bgw = (1 - fig).astype(np.float32)
        wsum = blur(bgw, 16 * U)
        back = np.where(wsum[..., None] > 0.02, blur(ref * bgw[..., None], 16 * U) / np.maximum(wsum, 1e-3)[..., None], blur(ref, 16 * U))
        ref = lerp(back, ref, smoothstep(0.3, 0.9, fig)[..., None])
    n1, n2 = znoise(140 * U, r)[..., None], znoise(90 * U, r)[..., None]
    drift = n1 * np.array([0.030, -0.004, -0.030]) + n2 * np.array([-0.015, 0.020, 0.012])
    quiet = sc.smooth * (1 - 0.6 * sc.focus)
    calm = 1 - 0.92 * smoothstep(0.70, 0.92, sc.lum)
    ref = np.clip(ref + 0.45 * PRESENCE * drift * ((0.35 + 0.65 * quiet) * calm)[..., None], 0, 1).astype(np.float32)

    region = (fig > 0.5).astype(np.int8)
    base = -0.85 + 0.75 * znoise(220 * U, r)
    A = (base + smoothstep(0.08, 0.35, sc.coh) * (fold(sc.flow, base) - base) + 0.25 * znoise(60 * U, r)).astype(np.float32)

    mean = ref.reshape(-1, 3).mean(0)
    ground = np.clip(0.55 * np.array([0.50, 0.33, 0.20]) + 0.45 * mean[::-1] * 0.8, 0, 1)
    pt = Painter(ground * (1 + 0.06 * znoise(40 * U, r)[..., None]), r)
    fin = np.clip(sc.focus, 0, 1)
    k = 0.75 + 0.25 * sc.reach

    def work(w_prev, w, lo, hi):
        d = np.abs(ref - blur(ref, 0.40 * w_prev)).sum(-1)
        return smoothstep(lo, hi, blur(d, 0.5 * w)).astype(np.float32)

    W1, W2, W3, W4, W5 = 70 * U, 40 * U, 22 * U * k, 11 * U * k, 6 * U * k
    q = 0.70 + 0.30 * PRESENCE
    plain = sc.flat.astype(np.float32)
    n = []
    n.append(paint_layer(pt, ref, A, region, W1, W1 * 0.55, 0, r, 6, first=True, jit=0.038, flat=1.0, taper=0.45, plain=plain))
    n.append(paint_layer(pt, ref, A, region, W2, W2 * 0.60, 0.07 * q, r, 6, jit=0.034, flat=0.8, taper=0.55,
                         gate=work(W1, W2, 0.035, 0.10) * (1 - 0.60 * plain), plain=plain))
    n.append(paint_layer(pt, ref, A, region, W3, W3 * 0.70, 0.09 * q, r, 6, flat=0.3, taper=0.85,
                         gate=work(W2, W3, 0.040, 0.11) * (1 - 0.85 * plain), plain=plain))
    n.append(paint_layer(pt, ref, A, region, W4, W4 * 0.75, 0.13 * q, r, 5, jit=0.03,
                         gate=work(W3, W4, 0.045, 0.12) * (0.45 + 0.75 * fin) * (1 - 0.92 * plain)))
    n.append(paint_layer(pt, ref, A, region, W5, W5 * 0.80, 0.14 * q, r, 5, jit=0.025,
                         gate=work(W4, W5, 0.04, 0.10) * smoothstep(0.50, 0.9, fin) * 1.2 * (1 - 0.95 * plain)))

    if PRESENCE < 0.8:
        W6 = 3.5 * U * k
        n.append(paint_layer(pt, ref, A, region, W6, W6 * 0.85, 0.15 * q, r, 4, jit=0.02,
                             gate=work(W5, W6, 0.04, 0.10) * smoothstep(0.55, 0.9, fin) * 1.2 * (1 - 0.95 * plain)))
    lab, k = ndi.label(sc.hl > 0.5)
    if k:
        around = blur(sc.lum, 14 * U)
        sizes = ndi.sum(np.ones_like(sc.hl), lab, index=np.arange(1, k + 1))
        spk = ndi.maximum(sc.speck, lab, index=np.arange(1, k + 1))
        order = np.argsort(-sizes)
        alone = [i for i in order[14:] if spk[i] > 0.3 and sizes[i] >= 6 * U * U][:40]
        for i in list(order[:14]) + alone:
            if sizes[i] < 6 * U * U:
                continue
            ys, xs = np.nonzero(lab == i + 1)
            cx, cy = xs.mean(), ys.mean()
            ext = max(xs.max() - xs.min(), ys.max() - ys.min())
            if ext > 45 * U or around[int(ys.mean()), int(xs.mean())] > 0.68:
                continue
            ang = float(A[int(cy), int(cx)])
            Ln = float(np.clip(ext, 10 * U, 26 * U))
            col = np.clip(sc.rgb[int(cy), int(cx)] * 0.62 + np.array([1.0, 0.97, 0.90]) * 0.42, 0, 1)
            pts, length, thick = spot_stroke(xs, ys)
            if length > 1.8 * thick:
                pt.stroke(pts, float(np.clip(thick * 1.4, 3 * U, 16 * U)), col, load=1.4, mix=0.15)
            else:
                pt.stroke([(cx - math.cos(ang) * Ln / 2, cy - math.sin(ang) * Ln / 2), (cx, cy),
                           (cx + math.cos(ang) * Ln / 2, cy + math.sin(ang) * Ln / 2)], float(np.clip(ext * 0.6, 6 * U, 16 * U)),
                          col, load=1.4, mix=0.15)

    col = np.asarray(pt.c, np.float32) / 255
    true = 0.75 * (1 - PRESENCE)
    col = np.clip(col + true * (blur(ref, 5 * U) - blur(col, 5 * U)), 0, 1)
    h = np.asarray(pt.h, np.float32) / 255
    yy, xx = np.mgrid[0:C.H, 0:C.W].astype(np.float32)
    p = 3.6 * U
    weave = np.sin(xx * 2 * np.pi / p) * np.sin(yy * 2 * np.pi / p)
    h = blur(h, 1.3 * U) + 0.012 * weave * (1.1 - h)
    gy, gx = np.gradient(h)
    relief = np.clip((0.5 * gx + 0.62 * gy) * (2.4 * U), -0.6, 0.6)
    out = col * (1 + 1.05 * (0.15 + 0.85 * PRESENCE) * relief[..., None])
    gloss = np.clip(relief - 0.16, 0, 1) * 0.9 * PRESENCE
    out = out + gloss[..., None] * np.array([1.0, 0.98, 0.94])
    if verbose:
        print("  oil: strokes per layer", n, " mean |painted-ref| %.3f" % float(np.abs(blur(col, 3 * U) - blur(ref, 3 * U)).mean()))
    return np.clip(out, 0, 1)
