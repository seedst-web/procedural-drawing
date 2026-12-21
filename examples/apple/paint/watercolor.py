import numpy as np
from scipy import ndimage as ndi
from .common import S, U, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure
from .dessin import stem_values


def absorb(color):
    return -np.log(np.clip(np.asarray(color, np.float32), 0.03, 0.999))


def render(sc, seed=61):
    r = rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    a, table, shadow = sc["amask"], sc["table"], sc["shadow"]
    R = sc["R"]

    height = uni(fbm([0.8 * U, 2.0 * U, 6 * U], [1.0, 0.6, 0.3], r))
    valley = 1 - height

    def warp(m, amp, scale):
        dx = amp * znoise(scale, r)
        dy = amp * znoise(scale, r)
        return ndi.map_coordinates(m.astype(np.float32), [yy + dy, xx + dx], order=1, mode="nearest")

    D = np.zeros((S, S, 3), np.float32)

    def sweep(pts, width, n=90):
        pts = np.asarray(pts, np.float32)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        t = np.concatenate([[0], np.cumsum(seg)]) / max(1e-6, seg.sum())
        P = Pressure()
        for q in np.linspace(0, 1, n):
            x, y = np.interp(q, t, pts[:, 0]), np.interp(q, t, pts[:, 1])
            prof = (0.35 + 0.65 * smoothstep(0.0, 0.18, q)) * (1 - 0.6 * smoothstep(0.65, 1.0, q))
            P.dot(x, y, 0.5 * width * prof * r.uniform(0.92, 1.08), 1.0)
        return P.array()

    def arc_pts(cx, cy, rad, a0, a1, n=40, squash=1.0):
        t = np.radians(np.linspace(a0, a1, n))
        return np.stack([cx + rad * np.cos(t), cy + squash * rad * np.sin(t)], 1)

    def wash(shape, amount, color, *, soft=1.0, edge=(3.0, 7.0), rim=0.30, rim_w=6.0, gran=0.35, vari=0.25,
             blooms=0, crisp=True, keep=None, strokes=None, dry=0.0):
        nonlocal D
        sh = warp(shape, edge[0] * U, edge[1] * U)
        if crisp:
            sh = smoothstep(0.35, 0.65, blur(sh, 0.8 * U))
        sh = np.clip(blur(sh, soft * U), 0, 1)
        if keep is not None:
            sh = sh * keep
        dens = np.asarray(amount, np.float32) * sh
        if strokes is not None:
            dens = dens * (1 + strokes)
        dens = dens * (1 - vari / 2 + vari * uni(0.7 * znoise(90 * U, r) + 0.3 * znoise(30 * U, r)))
        ring = np.clip(sh - blur(sh, rim_w * U), 0, 1) * 2
        ring = ring * smoothstep(0.12, 0.50, uni(znoise(70 * U, r)))
        dens = dens * (1 + rim * 3.0 * ring) * (1 - 0.25 * rim * sh * (1 - np.clip(ring, 0, 1)))
        dens = dens * (1 + 0.45 * gran * (valley - 0.5))
        if dry > 0:
            skate = smoothstep(0.80, 0.93, height) * smoothstep(0.45, 0.75, uni(znoise(35 * U, r)))
            skate = skate * (0.4 + 0.6 * smoothstep(0.2, 0.0, sh - blur(sh, 10 * U) + 0.2))
            dens = dens * (1 - dry * skate)
        for _ in range(blooms):
            ys, xs = np.nonzero((dens > 0.25 * np.max(dens)) & (sh > 0.9))
            if len(xs) == 0:
                break
            i = int(r.integers(0, len(xs)))
            cy, cx = ys[i], xs[i]
            rb = r.uniform(0.10, 0.18) * R
            ang = np.arctan2(yy - cy, xx - cx)
            wob = 1 + 0.18 * np.sin(ang * r.integers(2, 4) + r.uniform(0, 6.3)) + 0.06 * np.sin(ang * 7 + r.uniform(0, 6.3))
            blob = smoothstep(1.05, 0.92, np.hypot(yy - cy, xx - cx) / (rb * wob))
            blob = warp(blob, 4.0 * U, 7.0 * U)
            edge_band = np.clip(blob - blur(blob, 2.5 * U), 0, 1) * 2
            dens = dens * (1 - 0.30 * blob) + 0.22 * float(np.median(dens[sh > 0.9])) * edge_band * sh
        D = D + dens[..., None] * absorb(color)[None, None, :]

    hl_core = smoothstep(0.45, 0.70, warp(sc["spec"], 3.0 * U, 6 * U))
    hl = np.clip(np.maximum(hl_core, 0.55 * smoothstep(0.12, 0.55, blur(sc["spec"], 4 * U))), 0, 1)
    apple = a
    lit = 1 - hl
    gap = smoothstep(0.62, 0.88, uni(znoise(60 * U, r)))
    tight = 1 - smoothstep(0.30, 0.60, blur(a, 1.0 * U))
    loose = 1 - smoothstep(0.02, 0.12, blur(a, 2.5 * U))
    around = lerp(tight, loose, gap).astype(np.float32)
    border = np.minimum(np.minimum(xx, S - xx), np.minimum(yy, S - yy)) / U
    sheet = blur(smoothstep(42, 50, border + 8 * znoise(90 * U, r)), 2.0 * U)

    ndl, rho, th = sc["ndl"], np.clip(sc["rho"], 0, 1), sc["th"]
    nx, ny = rho * np.cos(th), rho * np.sin(th)
    light = smoothstep(-0.12, 0.80, ndl)
    refl = np.clip(0.45 * nx + 0.85 * ny, 0, 1) * smoothstep(0.55, 1.0, rho) * (1 - light)
    yel = np.clip((sc["local_val"] - 0.46) / 0.30, 0, 1) ** (1 / 1.5)

    tab_shape = sheet * smoothstep(sc["ye"] - 1.5 * U, sc["ye"] + 1.5 * U, yy)
    tab_amt = 0.30 + 0.18 * smoothstep(0.55, 1.0, yy / S) + 0.12 * smoothstep(0.3, 1.0, xx / S)
    wash(tab_shape, tab_amt, (0.86, 0.72, 0.50), soft=1.2, edge=(3.0, 25.0), rim=0.25, gran=0.15, keep=around)

    wall_shape = sheet * (1 - smoothstep(sc["ye"] + 4.0 * U, sc["ye"] + 6.5 * U, yy))
    base = 0.80 - 0.42 * smoothstep(0.10, 0.95, xx / S) + 0.08 * (0.45 - yy / S)
    w = uni(znoise(160 * U, r))
    wash(wall_shape, base * (0.45 + 0.55 * w), (0.36, 0.56, 0.60), soft=1.0, edge=(3.0, 25.0), rim=0.35, gran=0.20, blooms=3,
         keep=around)
    wash(wall_shape, base * (1 - w) * 0.45, (0.66, 0.58, 0.52), soft=3.0, edge=(4.0, 9.0), rim=0.15, gran=0.15, crisp=False,
         keep=around)
    for i in range(4):
        x0 = r.uniform(0.02, 0.85) * S
        y0 = r.uniform(0.05, 0.45) * S
        m = sweep([(x0, y0), (x0 + 0.18 * S, y0 - 0.10 * S), (x0 + 0.40 * S, y0 - 0.12 * S)], r.uniform(0.08, 0.14) * S)
        wash(m * wall_shape, base * 0.14, (0.30, 0.50, 0.56) if i % 2 else (0.62, 0.55, 0.50), edge=(3.0, 14.0),
             soft=2.5 if i % 2 else 1.0, crisp=bool(i % 2 == 0), rim=0.40, rim_w=5.0, gran=0.30, keep=around, dry=0.35)

    AE = dict(edge=(1.6, 24.0), soft=1.2)
    wash(apple, (0.50 + 0.40 * yel) * (1 - 0.85 * hl), (0.97, 0.80, 0.30), rim=0.0, gran=0.15, **AE)
    red_amt = np.clip(1 - 1.25 * yel, 0, 1) * (0.42 + 0.58 * (1 - light)) * (0.85 + 0.3 * uni(znoise(28 * U, r))) * lit
    lat = sc["meridian"][::2, ::2] + np.pi / 2
    h2 = S // 2
    n2 = fbm([1.5, 4.0], [1.0, 0.7], r, h2)
    c_, s_ = np.cos(lat), np.sin(lat)
    y2, x2 = np.mgrid[0:h2, 0:h2].astype(np.float32)
    marks = sum(ndi.map_coordinates(n2, [y2 + s_ * k, x2 + c_ * k], order=1, mode='reflect') for k in np.linspace(-26, 26, 21)) / 21
    from PIL import Image
    marks = np.asarray(Image.fromarray(((marks - marks.mean()) / marks.std()).astype(np.float32)).resize((S, S), Image.BICUBIC))
    wash(apple, red_amt * 0.85, (0.80, 0.10, 0.12), rim=0.0, gran=0.20, vari=0.30, strokes=0.06 * marks, **AE)
    cx, cy = sc["cx"], sc["cy"]
    Lx, Ly = sc["L"][0], sc["L"][1]
    ox, oy = cx + Lx * 0.18 * R, cy + Ly * 0.18 * R
    m = sweep(arc_pts(ox, oy, 0.78 * R, -55 + r.normal(0, 6), 150 + r.normal(0, 6), squash=0.92), 0.34 * R)
    wash(m * a * (1 - light) ** 0.5, red_amt * 0.40, (0.80, 0.10, 0.12), edge=(2.5, 12.0), soft=2.0, rim=0.20, rim_w=5.0,
         gran=0.25, vari=0.25, keep=a, dry=0.45)
    for _ in range(3):
        px_, py_ = cx + r.normal(-0.15, 0.30) * R, cy + r.normal(-0.25, 0.25) * R
        m = blur(sweep([(px_, py_), (px_ + r.normal(0, 0.06) * R, py_ + r.normal(0, 0.06) * R)], r.uniform(0.12, 0.20) * R), 5 * U)
        wash(m * a, 0.35, (0.97, 0.80, 0.30), crisp=False, soft=3.0, rim=0.2, gran=0.1, keep=a)

    shade_amt = (0.25 + 0.75 * (1 - light) ** 1.1) * (1 - 0.45 * refl) * 0.80
    lost = smoothstep(0.35, 0.75, uni(znoise(55 * U, r)))
    shade_shape = a * smoothstep(0.66, 0.46, light + 0.05 * znoise(30 * U, r))
    shade_shape = lerp(shade_shape, blur(shade_shape, 9 * U), lost)
    wash(shade_shape, shade_amt, (0.52, 0.44, 0.72), edge=(4.0, 16.0), soft=2.0, rim=0.50, rim_w=6.0, gran=0.65, vari=0.25,
         crisp=False, keep=a, strokes=0.05 * marks)
    core = 0.55 * np.exp(-((ndl + 0.12) / 0.17) ** 2) * (1 - 0.5 * refl)
    contact = 0.45 * smoothstep(0.82, 1.0, ny) * (1 - light)
    cav = 0.85 * sc["cav_dark"]
    wash(apple, core + contact + cav, (0.40, 0.08, 0.14), rim=0.0, gran=0.35, vari=0.30, **AE)

    sh_shape = smoothstep(0.03, 0.10, shadow) * (1 - a) * sheet
    wash(sh_shape, np.clip(shadow / 0.93, 0, 1) ** 0.9 * 1.05, (0.45, 0.40, 0.56), soft=1.6, rim=0.30, gran=0.40)

    stem = sc["stem"]
    stem_amt = 0.75 + 0.9 * (1 - stem_values(sc, r))
    wash(stem, stem_amt, (0.46, 0.30, 0.16), soft=0.6, edge=(0.8, 2.0), rim=0.10, gran=0.20, vari=0.15)

    paper = np.array([0.975, 0.962, 0.930], np.float32) * (1 + 0.035 * (height[..., None] - 0.5))
    out = paper * np.exp(-D)
    r_p = np.random.default_rng(seed + 3000)
    yy_, xx_ = np.mgrid[0:S, 0:S].astype(np.float32)
    jx, jy = 2.2 * U * znoise(60 * U, r_p), 2.2 * U * znoise(60 * U, r_p)
    a_off = ndi.map_coordinates(a.astype(np.float32), [yy_ + jy, xx_ + jx], order=1, mode="nearest")
    edge_a = blur(a_off, 0.8 * U)
    line = smoothstep(0.0, 1.0, 1 - np.abs(edge_a - 0.5) / 0.22)
    ty = sc["ye"] + 1.5 * U * znoise(120 * U, r_p)
    line = np.maximum(line, np.exp(-((yy_ - ty) / (0.7 * U)) ** 2) * (1 - smoothstep(0.02, 0.2, blur(a, 3 * U))))
    lifted = smoothstep(0.30, 0.62, uni(znoise(45 * U, r_p)))
    line = blur(line * lifted, 0.4 * U) * (0.75 + 0.5 * height)
    covered = np.clip(D.mean(-1) / 1.3, 0, 1)
    out = out * (1 - (0.34 * line * (1 - 0.65 * covered))[..., None] * np.array([1.0, 1.0, 0.96]))
    stats = {"apple light": float(np.mean((out @ np.array([0.30, 0.59, 0.11]))[(a > 0.95) & (ndl > 0.6) & (hl < 0.1)])),
             "apple core": float(np.mean((out @ np.array([0.30, 0.59, 0.11]))[(a > 0.95) & (ndl > -0.22) & (ndl < -0.04)]))}
    print("  watercolor lightness:", {k: round(v, 2) for k, v in stats.items()})
    return np.clip(out, 0, 1)
