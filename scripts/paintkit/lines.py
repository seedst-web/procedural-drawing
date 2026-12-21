import math
import numpy as np
from scipy import ndimage as ndi
from .core import C, znoise, blur, Pressure, smoothstep


def sketch(sc, r, amount=1.0, width=0.9, alpha=0.42, where=None):
    U = C.U
    H, W = C.H, C.W
    sm = blur(sc.rgb, 2.4 * U)
    gx = np.stack([ndi.sobel(sm[..., i], 1) for i in range(3)], -1)
    gy = np.stack([ndi.sobel(sm[..., i], 0) for i in range(3)], -1)
    jxx, jyy, jxy = (gx * gx).sum(-1), (gy * gy).sum(-1), (gx * gy).sum(-1)
    lam = 0.5 * (jxx + jyy + np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2))
    g = np.sqrt(lam).astype(np.float32)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    nx, ny = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    if where is not None:
        g = g * where
    inside = sc.d_edge > 0
    ref = float(np.percentile(g[inside], 99.5)) + 1e-6
    hi = (0.30 / max(amount, 0.2)) * ref
    lo = 0.45 * hi
    st = 2.0 * U
    q = max(2, int(3 * U))
    occ = np.zeros((H // q + 2, W // q + 2), bool)
    cell = int(16 * U)
    seeds = []
    for cy in range(0, H - cell, cell):
        for cx in range(0, W - cell, cell):
            blk = g[cy:cy + cell, cx:cx + cell]
            i = int(blk.argmax())
            v = float(blk.flat[i])
            if v > hi:
                seeds.append((v, cx + i % cell, cy + i // cell))
    seeds.sort(reverse=True)

    def snap(x, y):
        xi, yi = min(W - 1, max(0, int(x))), min(H - 1, max(0, int(y)))
        ax, ay = float(nx[yi, xi]), float(ny[yi, xi])
        best, bx, by = -1.0, x, y
        for o in (-1.5, 0.0, 1.5):
            xs, ys = x + ax * o * U, y + ay * o * U
            xj, yj = min(W - 1, max(0, int(xs))), min(H - 1, max(0, int(ys)))
            if g[yj, xj] > best:
                best, bx, by = float(g[yj, xj]), xs, ys
        return bx, by, best

    def run(x, y, sign, maxsteps):
        pts, tx, ty = [], None, None
        for k in range(maxsteps):
            xi, yi = int(x), int(y)
            if not (0 <= xi < W and 0 <= yi < H) or not inside[yi, xi]:
                break
            ax, ay = -float(ny[yi, xi]), float(nx[yi, xi])
            if tx is None:
                ax, ay = ax * sign, ay * sign
            elif ax * tx + ay * ty < 0:
                ax, ay = -ax, -ay
            if tx is not None and ax * tx + ay * ty < 0.5:
                break
            tx, ty = ax, ay
            x, y, v = snap(x + ax * st, y + ay * st)
            if v < lo or (k > 2 and occ[int(y) // q, int(x) // q]):
                break
            pts.append((x, y))
        return pts

    P = Pressure()
    n = 0
    for v, sx, sy in seeds:
        if occ[sy // q, sx // q]:
            continue
        maxsteps = int(r.integers(18, 70))
        a = run(sx, sy, 1, maxsteps)
        b = run(sx, sy, -1, maxsteps)
        pts = b[::-1] + [(float(sx), float(sy))] + a
        for (x, y) in pts:
            yy, xx = int(y) // q, int(x) // q
            occ[max(0, yy - 1):yy + 2, max(0, xx - 1):xx + 2] = True
        if len(pts) < 9:
            continue
        p = np.array(pts)
        if np.hypot(*(p[-1] - p[0])) < 0.45 * len(pts) * st:
            continue
        p[:, 0] = ndi.gaussian_filter1d(p[:, 0], 2.0, mode="nearest")
        p[:, 1] = ndi.gaussian_filter1d(p[:, 1], 2.0, mode="nearest")
        d = np.gradient(p, axis=0)
        d /= (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
        m = len(p)
        drift = ndi.gaussian_filter1d(r.standard_normal(m), max(2.0, m * 0.15), mode="nearest")
        drift = drift / (np.abs(drift).max() + 1e-9) * r.uniform(0.4, 1.6) * U
        p = p + np.stack([-d[:, 1], d[:, 0]], 1) * drift[:, None]
        e0, e1 = r.uniform(0, 5) * U, r.uniform(0, 7) * U
        p = np.concatenate([[p[0] - d[0] * e0], p, [p[-1] + d[-1] * e1]])
        m = len(p)
        t = np.linspace(0, 1, m)
        press = (0.35 + 0.65 * smoothstep(0.0, 0.15, t)) * (1 - 0.55 * smoothstep(0.7, 1.0, t))
        press = press * (0.8 + 0.4 * ndi.gaussian_filter1d(r.uniform(0, 1, m), 3, mode="nearest"))
        a0 = alpha * r.uniform(0.6, 1.1) * min(1.0, 0.55 + 0.45 * v / ref)
        gap0 = int(r.integers(0, m)) if r.uniform() < 0.25 else -99
        for j in range(m - 1):
            if gap0 <= j < gap0 + 3:
                continue
            P.line([(p[j, 0], p[j, 1]), (p[j + 1, 0], p[j + 1, 1])], a0 * press[j], width * U)
        if r.uniform() < 0.22 and m > 12:
            off = r.choice([-1, 1]) * r.uniform(1.2, 2.6) * U
            j0, j1 = sorted(r.integers(0, m, 2))
            if j1 - j0 > 6:
                dd = np.gradient(p, axis=0)
                dd /= (np.hypot(dd[:, 0], dd[:, 1])[:, None] + 1e-9)
                p2 = p + np.stack([-dd[:, 1], dd[:, 0]], 1) * off
                for j in range(j0, j1 - 1):
                    P.line([(p2[j, 0], p2[j, 1]), (p2[j + 1, 0], p2[j + 1, 1])], 0.6 * a0 * press[j], width * U)
        n += 1
    return blur(P.array(), 0.35 * U), n
