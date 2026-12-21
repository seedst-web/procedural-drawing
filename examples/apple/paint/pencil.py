import numpy as np
from .common import S, U, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure, sample
from .dessin import apple_values, stem_values, lenticels


def hatch(P, dens, r, angle, spacing, length, width, alpha, form=None, form_w=0.0, form_mask=None, jitter=0.13, curve=0.05, accept=0.8,
          area=None, per=9):
    lmean = 0.5 * (length[0] + length[1])
    g = np.sqrt(lmean * spacing * per / 1.6)
    m = int(S / g) + 1
    gx, gy = np.meshgrid(np.arange(m), np.arange(m))
    xs = (gx.ravel() + r.uniform(0, 1, m * m)) * g
    ys = (gy.ravel() + r.uniform(0, 1, m * m)) * g
    n = m * m
    keep = r.uniform(0, 1, n) < sample(dens, xs, ys) ** accept
    for x, y in zip(xs[keep], ys[keep]):
        ang = angle + r.normal(0, jitter)
        if form is not None and form_w > 0:
            fa = float(sample(form, x, y))
            fw = form_w * (float(sample(form_mask, x, y)) if form_mask is not None else 1.0)
            ang += fw * np.arctan2(np.sin(2 * (fa - ang)), np.cos(2 * (fa - ang))) / 2
        ux, uy = np.cos(ang), np.sin(ang)
        k = int(r.integers(max(2, per - 4), per + 6))
        sp = spacing * r.uniform(0.8, 1.25)
        L0 = r.uniform(*length)
        c = r.normal(0, curve)
        a_patch = alpha * r.uniform(0.7, 1.15)
        for i in range(k):
            o = (i - k / 2) * sp + r.normal(0, sp * 0.18)
            sl = r.normal(0, L0 * 0.10)
            mx, my = x - uy * o + ux * sl, y + ux * o + uy * sl
            dm = float(sample(dens, mx, my))
            if r.uniform() > dm ** (0.75 * accept) + 0.03:
                continue
            L = L0 * r.uniform(0.75, 1.12)
            for _ in range(3):
                ar = dens if area is None else area
                e0 = sample(ar, mx - ux * L / 2, my - uy * L / 2)
                e1 = sample(ar, mx + ux * L / 2, my + uy * L / 2)
                if min(e0, e1) > 0.03:
                    break
                L *= 0.66
            ts = np.linspace(-1, 1, 6)
            cc = c * L
            px = mx + ts * ux * L / 2 - uy * cc * (1 - ts ** 2)
            py = my + ts * uy * L / 2 + ux * cc * (1 - ts ** 2)
            a0 = a_patch * r.uniform(0.8, 1.1) * (0.30 + 0.70 * dm)
            w = width * r.uniform(0.85, 1.2)
            press = [0.45, 0.95, 1.0, 0.85, 0.40]
            for j in range(5):
                P.line([(px[j], py[j]), (px[j + 1], py[j + 1])], a0 * press[j], w)


def build(P, target, passes, r, where, area, fields, norm=0.35):
    for ang, field, fw, spacing, length, width, alpha in passes:
        cur = blur(P.array(), 1.6 * U)
        deficit = (np.clip((target - cur) / norm, 0, 1) * where).astype(np.float32)
        hatch(P, deficit, r, ang, spacing * U, (length[0] * U, length[1] * U), width * U, alpha,
              form=fields.get(field), form_w=fw, jitter=0.10, curve=0.06, area=area, per=8)


def render(sc, seed=11):
    r = rng(seed)
    am, stem, table, shadow = sc["amask"], sc["stem"], sc["table"], sc["shadow"]
    R = sc["R"]
    merid = sc["meridian"]
    fields = {"lat": merid + np.pi / 2, "merid": merid}

    lumA = apple_values(sc, r, highlight=(0.62, 1.0), streak=0.15)
    T_apple = np.clip(1 - lumA, 0, 0.95)
    T_stem = np.clip(1 - stem_values(sc, r), 0, 0.95)
    plane = 0.05 * np.exp(-np.clip((sc["rho"] - 1) * sc["rr"] * S, 0, None) / (140 * U)) * table
    T_ground = np.clip(0.93 * shadow ** 0.85, 0, 0.95)

    def split(T):
        under = 0.42 * np.clip(blur(T, 1.0 * U), 0, 1) ** 1.2
        return under, np.clip(1 - (1 - T) / (1 - under), 0, 1)

    uA, sA = split(T_apple)
    uG, sG = split(T_ground)
    uG = uG + plane
    uS, sS = split(T_stem)

    a1 = -0.92
    apple_passes = [
        (a1, "lat", 0.15, 2.6, (40, 100), 1.20, 0.28),
        (0.0, "lat", 1.00, 2.6, (35, 85), 1.20, 0.28),
        (a1 + 0.40, "lat", 0.25, 2.4, (30, 80), 1.15, 0.30),
        (0.0, "merid", 1.00, 2.4, (30, 90), 1.15, 0.28),
        (a1 - 0.45, "lat", 0.35, 2.3, (25, 70), 1.10, 0.32),
        (0.0, "lat", 1.00, 2.2, (20, 60), 1.10, 0.34),
        (0.0, "merid", 1.00, 2.0, (18, 55), 1.05, 0.36),
        (a1 + 0.15, "lat", 0.20, 2.0, (16, 50), 1.05, 0.40),
        (0.0, "merid", 1.00, 1.8, (12, 40), 1.00, 0.44),
        (0.0, "lat", 1.00, 1.8, (12, 36), 1.00, 0.50),
        (a1, "lat", 0.20, 1.7, (10, 30), 1.00, 0.56),
        (0.0, "merid", 1.00, 1.6, (8, 24), 1.00, 0.62),
    ]
    PA = Pressure()
    build(PA, sA, apple_passes, r, am, am, fields)

    ground_passes = [
        (a1, None, 0, 9.0, (70, 170), 11.0, 0.26),
        (a1 + 0.10, None, 0, 7.5, (55, 130), 8.5, 0.30),
        (a1 - 0.08, None, 0, 6.0, (40, 100), 6.5, 0.34),
        (a1 - 0.30, None, 0, 2.0, (14, 40), 1.05, 0.44),
    ]
    PG = Pressure()
    garea = (T_ground > 0.05).astype(np.float32)
    build(PG, sG, ground_passes, r, (1 - am) * smoothstep(0.03, 0.10, T_ground), garea, fields)

    stem_passes = [
        (a1, None, 0, 1.8, (6, 14), 1.0, 0.36),
        (1.45, None, 0, 1.7, (8, 20), 1.0, 0.40),
        (a1 + 0.5, None, 0, 1.6, (5, 12), 1.0, 0.48),
        (1.50, None, 0, 1.5, (6, 16), 1.0, 0.58),
    ]
    PS = Pressure()
    sarea = (blur(stem, 2 * U) > 0.05).astype(np.float32)
    build(PS, sS, stem_passes, r, sarea, sarea, fields)

    edge = blur(am, 0.6 * U)
    sedge = blur(stem, 0.5 * U)
    pg = PG.array()
    pg = lerp(blur(pg, 0.6 * U), blur(pg, 7 * U), 0.45)
    strokes = lerp(pg, blur(PA.array(), 0.45 * U), edge)
    strokes = lerp(strokes, blur(PS.array(), 0.45 * U), sedge)
    under = lerp(lerp(uG, uA, edge), uS, sedge) * (0.85 + 0.3 * uni(znoise(25 * U, r)))
    grain = uni(fbm([0.55 * U, 1.1 * U, 2.2 * U], [1.0, 0.6, 0.25], r))
    G = 1 - (1 - strokes * (0.74 + 0.50 * grain)) * (1 - under * (0.40 + 1.2 * grain))
    G = np.clip(G, 0, 1)

    G *= 1 - 0.40 * lenticels(sc, r) * smoothstep(0.15, 0.5, G)
    E = Pressure()
    hx, hy = sc["hl"]
    fa = float(sample(fields["lat"], hx, hy))
    for q in range(3):
        L = r.uniform(0.09, 0.14) * R
        x, y = hx + (q - 1) * 0.012 * R, hy + (q - 1) * 0.026 * R
        E.line([(x - np.cos(fa) * L / 2, y - np.sin(fa) * L / 2), (x + np.cos(fa) * L / 2, y + np.sin(fa) * L / 2)], 0.75, 5.0 * U)
    G *= 1 - 0.95 * blur(E.array(), 0.9 * U)

    stats = {}
    for name, T, m in (("apple", T_apple, am > 0.9), ("ground", T_ground, (am < 0.1) & (T_ground > 0.1))):
        stats[name] = float(np.abs(blur(G, 3 * U) - T)[m].mean())
    print("  pencil mean |drawn - aimed| :", {k: round(v, 3) for k, v in stats.items()})

    paper = np.array([0.958, 0.952, 0.932]) * (1 + 0.018 * (grain[..., None] - 0.5)) \
        * (1 + 0.012 * znoise(120 * U, r)[..., None])
    graphite = np.array([0.150, 0.150, 0.170])
    a = np.clip(G * 0.97, 0, 0.95)[..., None]
    return lerp(paper, graphite, a)
