import numpy as np
from .common import S, U, znoise, uni, smoothstep, lerp, blur, Pressure


def streaks(sc, r, kmax=110, kmin=2):
    X, Y = sc["xx"] * S, sc["yy"] * S
    ptx, pty = sc["cav"]
    pbx, pby = sc["cx"], sc["cy"] + 0.80 * sc["R"]
    psi = np.arctan2(Y - pty, X - ptx) - np.arctan2(Y - pby, X - pbx)
    n = 8192
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = np.arange(2, kmax)
    amp = r.standard_normal(k.size) * (k >= kmin)
    tab = (amp[:, None] / k[:, None] ** 0.55 * np.cos(k[:, None] * t[None, :] + r.uniform(0, 6.283, k.size)[:, None])).sum(0)
    tab = (tab - tab.mean()) / tab.std()
    z = tab[(np.mod(psi, 2 * np.pi) / (2 * np.pi) * n).astype(np.int32) % n]
    z = z * (0.45 + 0.9 * uni(znoise(16 * U, r)))
    return np.clip(z, -2, 2).astype(np.float32)


def lenticels(sc, r, count=260):
    P = Pressure()
    cx, cy, R = sc["cx"], sc["cy"], sc["R"]
    for _ in range(count):
        a, q = r.uniform(0, 2 * np.pi), np.sqrt(r.uniform(0, 0.92))
        x, y = cx + q * R * np.cos(a), cy + q * R * 0.9 * np.sin(a)
        P.dot(x, y, r.uniform(0.9, 1.9) * U, r.uniform(0.4, 1.0))
    return blur(P.array(), 0.5 * U) * sc["amask"]


def apple_values(sc, r=None, highlight=(0.5, 1.0), streak=0.0, key=(0.19, 0.55), streak_kmin=2):
    ndl, rho, th = sc["ndl"], np.clip(sc["rho"], 0, 1), sc["th"]
    nx, ny = rho * np.cos(th), rho * np.sin(th)
    X, Y = sc["xx"] * S, sc["yy"] * S
    R = sc["R"]
    light = smoothstep(-0.12, 0.80, ndl)
    lum = key[0] + key[1] * light ** 1.15
    lum -= 0.09 * np.exp(-((ndl + 0.12) / 0.17) ** 2)
    refl = np.clip(0.45 * nx + 0.85 * ny, 0, 1) * smoothstep(0.50, 1.0, rho) * (1 - light)
    lum += 0.17 * refl
    lum -= 0.08 * smoothstep(0.80, 1.0, ny) * (1 - light)
    lum += 0.06 * np.clip((sc["local_val"] - 0.46) / 0.30, 0, 1) * light
    if streak and r is not None:
        lum *= 1 - streak * streaks(sc, r, kmin=streak_kmin) * (0.35 + 0.65 * light)

    cavx, cavy = sc["cav"]
    ca, cb = sc["ca"], sc["cb"]
    ux, uy = (X - cavx) / ca, (Y - cavy) / cb
    e = np.hypot(ux, uy)
    bowl = smoothstep(1.30, 0.25, e)
    lum *= 1 - 0.58 * bowl * (0.30 + 0.70 * smoothstep(0.7, -0.9, ux))
    lip = np.exp(-((e - 1.25) / 0.30) ** 2) * smoothstep(-0.3, 0.9, ux) * smoothstep(0.9, -0.2, uy)
    lum += 0.07 * lip * light
    dx, dy = 0.78, 0.62
    s_ = np.clip(((X - cavx) * dx + (Y - cavy) * dy) / (0.30 * R), 0, 1)
    dist = np.hypot(X - (cavx + s_ * 0.30 * R * dx), Y - (cavy + s_ * 0.30 * R * dy))
    lum *= 1 - 0.42 * np.exp(-(dist / (0.030 * R * (1 + 1.5 * s_))) ** 2) * (1 - 0.75 * s_)

    lum = lerp(lum, 0.98, smoothstep(highlight[0], highlight[1], sc["spec"]))
    return np.clip(lum, 0.04, 1.0).astype(np.float32)


def stem_values(sc, r):
    pts = sc["stem_pts"]
    R = sc["R"]
    x0, x1 = int(pts[:, 0].min() - 0.1 * R), int(pts[:, 0].max() + 0.1 * R)
    y0, y1 = int(pts[:, 1].min() - 0.1 * R), int(pts[:, 1].max() + 0.1 * R)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    best = np.full(xx.shape, 1e9, np.float32)
    sd = np.zeros_like(best)
    tt = np.zeros_like(best)
    n = len(pts) - 1
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        dd = np.hypot(xx - (ax + t * vx), yy - (ay + t * vy))
        m = dd < best
        best[m] = dd[m]
        sd[m] = (np.sign(vx * (yy - ay) - vy * (xx - ax)) * dd)[m]
        tt[m] = ((i + t) / n)[m]
    u = np.clip(sd / (R * (0.030 + 0.022 * tt ** 2)), -1.2, 1.2)
    lum = 0.50 - 0.30 * u - 0.10 * u ** 2 + 0.14 * np.exp(-((u + 0.45) / 0.2) ** 2)
    lum *= (0.55 + 0.45 * smoothstep(0.0, 0.25, tt)) * (1 - 0.40 * smoothstep(0.90, 1.0, tt))
    lum *= 1 + 0.10 * np.sin(u * 9 + 3 * np.sin(tt * 7))
    out = np.full((S, S), 0.5, np.float32)
    out[y0:y1, x0:x1] = np.clip(lum, 0.05, 0.9)
    return out
