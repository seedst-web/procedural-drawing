import numpy as np
from .common import S, rng, znoise, uni, smoothstep, lerp, blur


def radius(th, R):
    return R * (1 + 0.045 * np.cos(2 * th)
                - 0.075 * np.exp(-((th + np.pi / 2) / 0.38) ** 2)
                - 0.03 * np.exp(-((th - np.pi / 2) / 0.30) ** 2)
                - 0.05 * np.clip(np.sin(th), 0, None) ** 1.5
                + 0.012 * np.cos(3 * th + 0.6))


def bezier2(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


def dist_to_polyline(xx, yy, pts):
    best = np.full(xx.shape, 1e9, np.float32)
    bt = np.zeros(xx.shape, np.float32)
    n = len(pts) - 1
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        dd = np.hypot(xx - (ax + t * vx), yy - (ay + t * vy))
        m = dd < best
        best[m] = dd[m]
        bt[m] = ((i + t) / n)[m]
    return best, bt


def build(seed=7):
    r = rng(seed)
    ax = (np.arange(S, dtype=np.float32) + 0.5) / S
    xx, yy = np.meshgrid(ax, ax)
    cx, cy, R = 0.50, 0.515, 0.255
    dx, dy = xx - cx, yy - cy
    th = np.arctan2(dy, dx)
    d = np.hypot(dx, dy)
    rr = radius(th, R)
    rho = d / rr
    e = 1.5 / (S * R)
    amask = smoothstep(1 + e, 1 - e, rho)
    z = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
    nx, ny, nz = rho * np.cos(th), rho * np.sin(th), z

    L = np.array([-0.50, -0.62, 0.60]); L /= np.linalg.norm(L)
    ndl = nx * L[0] + ny * L[1] + nz * L[2]
    diff = np.clip(ndl + 0.06, 0, 1) / 1.06
    B = np.array([0.35, 0.75, 0.15]); B /= np.linalg.norm(B)
    refl = 0.20 * np.clip(nx * B[0] + ny * B[1] + nz * B[2], 0, 1) * (1 - smoothstep(-0.05, 0.3, ndl))
    shade = 0.13 + 0.87 * diff ** 0.9 + refl

    cavx, cavy = cx + 0.004, cy - 0.66 * R
    ca, cb = 0.27 * R, 0.085 * R
    cav_dark = np.exp(-(((xx - (cavx - 0.30 * ca)) / ca) ** 2 + ((yy - cavy) / cb) ** 2))
    cav_rim = np.exp(-(((xx - cavx) / (1.5 * ca)) ** 2 + ((yy - (cavy - 1.5 * cb)) / (0.7 * cb)) ** 2))
    shade = shade * (1 - 0.62 * cav_dark) + 0.10 * cav_rim * smoothstep(-0.2, 0.4, ndl)
    shade = shade * (1 - 0.35 * smoothstep(0.55, 1.0, dy / (0.88 * R)) * smoothstep(0.2, -0.3, ndl))

    Hh = L + np.array([0, 0, 1.0]); Hh /= np.linalg.norm(Hh)
    ndh = np.clip(nx * Hh[0] + ny * Hh[1] + nz * Hh[2], 0, 1)
    spec = (0.85 * ndh ** 90 + 0.18 * ndh ** 14) * amask
    hl = (cx + Hh[0] * R, cy + Hh[1] * R)

    dc = np.hypot(xx - cavx, (yy - cavy) * 1.6)
    phi = np.arctan2(yy - (cavy - 0.05 * R), xx - cavx)
    k = np.arange(1, 16)
    amp = r.standard_normal(k.size) / k ** 0.35
    ph0 = r.uniform(0, 6.28, k.size)
    stripe = np.zeros_like(xx)
    for ki, a_, p_ in zip(k, amp, ph0):
        stripe += a_ * np.cos(ki * 2 * phi + p_)
    stripe /= np.abs(stripe).max()
    blot = znoise(S * 0.05, r)
    yel = 0.95 * np.exp(-(dc / (0.40 * R)) ** 2) + 0.24 * np.clip(stripe, 0, 1) * np.exp(-dc / (0.75 * R)) \
        + 0.10 * np.clip(blot, 0, 2) * np.exp(-dc / (0.9 * R))
    yel = np.clip(yel, 0, 1)
    red = lerp(np.array([0.56, 0.05, 0.08]), np.array([0.84, 0.15, 0.09]),
               uni(znoise(S * 0.03, r) * 0.6 + stripe * 0.8)[..., None])
    yellow = np.array([0.86, 0.72, 0.26])
    local = lerp(red, yellow, yel[..., None]).astype(np.float32)
    local_val = (0.46 + 0.30 * yel ** 1.5 + 0.05 * (uni(blot) - 0.5)).astype(np.float32)

    sh3 = shade[..., None]
    tint = lerp(np.array([0.80, 0.62, 0.95]), np.array([1.0, 1.0, 1.0]), smoothstep(0.15, 0.7, shade)[..., None])
    apple_rgb = local * sh3 * tint + refl[..., None] * np.array([0.55, 0.36, 0.14]) \
        + spec[..., None] * np.array([1.0, 0.97, 0.90])

    stem_pts = bezier2((cavx, cavy + 0.4 * cb), (cavx + 0.01 * R, cavy - 0.26 * R), (cavx + 0.15 * R, cavy - 0.52 * R))
    x0, x1 = int((cavx - 0.15 * R) * S), int((cavx + 0.3 * R) * S)
    y0, y1 = int((cavy - 0.65 * R) * S), int((cavy + 0.15 * R) * S)
    sd, st = dist_to_polyline(xx[y0:y1, x0:x1], yy[y0:y1, x0:x1], stem_pts)
    sw = R * (0.030 + 0.022 * st ** 2)
    stem = np.zeros_like(xx)
    stem[y0:y1, x0:x1] = smoothstep(1.15, 0.85, sd / sw)
    side = np.zeros_like(xx)
    side[y0:y1, x0:x1] = st
    stem_rgb = lerp(np.array([0.16, 0.10, 0.06]), np.array([0.42, 0.30, 0.16]), 0.25 + 0.5 * side[..., None])

    ye = 0.575
    table = smoothstep(ye - 1.0 / S, ye + 1.0 / S, yy)
    wall_l = 0.30 + 0.26 * smoothstep(0.1, 1.0, xx) + 0.06 * (yy - 0.3) + 0.03 * znoise(S * 0.12, r)
    wall_rgb = wall_l[..., None] * np.array([0.86, 1.02, 1.00]) + np.array([-0.01, 0.01, 0.015])
    tab_l = 0.80 - 0.14 * smoothstep(0.2, 1.0, xx) - 0.10 * smoothstep(ye, 1.0, yy) + 0.02 * znoise(S * 0.1, r)
    tab_rgb = tab_l[..., None] * np.array([1.0, 0.86, 0.62])
    sx, sy = cx + 0.62 * R, cy + 0.86 * R
    ed = np.hypot((xx - sx) / (1.28 * R), (yy - sy) / (0.20 * R))
    far = smoothstep(0.0, 1.4 * R, xx - cx)
    cast = 1 - smoothstep(0.80 - 0.25 * far, 1.0 + 0.30 * far, ed)
    ced = np.hypot((xx - (cx + 0.12 * R)) / (0.78 * R), (yy - (cy + 0.87 * R)) / (0.075 * R))
    contact = np.exp(-ced ** 2)
    shadow = np.clip(0.62 * cast * (1 - 0.25 * far) + 0.35 * contact, 0, 0.93) * table
    tab_rgb = tab_rgb * (1 - shadow[..., None] * np.array([0.88, 0.92, 0.80])) \
        + shadow[..., None] * np.array([0.05, 0.015, 0.03])

    rgb = lerp(wall_rgb, tab_rgb, table[..., None])
    rgb = lerp(rgb, apple_rgb, amask[..., None])
    rgb = lerp(rgb, stem_rgb, stem[..., None]).astype(np.float32)
    lum = rgb @ np.array([0.30, 0.59, 0.11], np.float32)

    pt = (cavx, cavy)
    pb = (cx, cy + 0.80 * R)
    ax_, ay_ = xx - pt[0], yy - pt[1]
    bx_, by_ = xx - pb[0], yy - pb[1]
    vx = ax_ / (ax_ ** 2 + ay_ ** 2 + 1e-5) - bx_ / (bx_ ** 2 + by_ ** 2 + 1e-5)
    vy = ay_ / (ax_ ** 2 + ay_ ** 2 + 1e-5) - by_ / (bx_ ** 2 + by_ ** 2 + 1e-5)
    meridian = np.arctan2(vy, vx).astype(np.float32)

    ths = np.linspace(-np.pi, np.pi, 721)
    rs = radius(ths, R)
    contour = np.stack([cx + rs * np.cos(ths), cy + rs * np.sin(ths)], 1) * S

    return dict(
        rgb=rgb, lum=lum.astype(np.float32), amask=amask.astype(np.float32), stem=stem.astype(np.float32),
        shade=shade.astype(np.float32), spec=spec.astype(np.float32), local_val=local_val,
        ndl=ndl.astype(np.float32), shadow=shadow.astype(np.float32), table=table.astype(np.float32),
        rho=rho.astype(np.float32), rr=rr.astype(np.float32), th=th.astype(np.float32),
        meridian=meridian, contour=contour, stem_pts=stem_pts * S, cav_dark=cav_dark.astype(np.float32),
        cx=cx * S, cy=cy * S, R=R * S, cav=(cavx * S, cavy * S), ca=ca * S, cb=cb * S,
        hl=(hl[0] * S, hl[1] * S), ye=ye * S, L=L, xx=xx, yy=yy,
    )
