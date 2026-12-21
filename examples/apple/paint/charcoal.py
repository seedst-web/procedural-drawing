import math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .common import S, U, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure, sample
from .dessin import apple_values, stem_values, lenticels


def _zs(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def motion_blur(a, angle, length):
    n = max(2, int(length))
    out = np.zeros_like(a)
    for i in range(n):
        t = i - n / 2
        out += ndi.shift(a, (np.sin(angle) * t, np.cos(angle) * t), order=1, mode="nearest")
    return out / n


def paper_texture(r):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    laid = np.sin((yy + 1.2 * U * znoise(120 * U, r)) * (2 * np.pi / (3.2 * U)))
    chain = np.exp(-(((xx + 4 * U * znoise(150 * U, r)) % (58 * U)) - 29 * U) ** 2 / (2 * (1.6 * U) ** 2))
    tooth = fbm([0.6 * U, 1.2 * U, 2.4 * U], [1.0, 0.7, 0.35], r)
    return uni(_zs(tooth + 0.28 * laid - 0.45 * chain))


def stick(P, x, y, ang, L, w, alpha, r, curve=0.08):
    ux, uy = math.cos(ang), math.sin(ang)
    c = r.normal(0, curve) * L
    ts = np.linspace(-1, 1, 7)
    px = x + ts * ux * L / 2 - uy * c * (1 - ts ** 2)
    py = y + ts * uy * L / 2 + ux * c * (1 - ts ** 2)
    press = [0.45, 0.85, 1.0, 1.0, 0.9, 0.5]
    if w < 5 * U:
        for j in range(6):
            P.line([(px[j], py[j]), (px[j + 1], py[j + 1])], alpha * press[j], w)
        return
    off = r.normal(0, w * 0.12)
    for k, f in ((1.0, 0.34), (0.66, 0.36), (0.32, 0.40)):
        for j in range(6):
            P.line([(px[j] - uy * off * (1 - k), py[j] + ux * off * (1 - k)),
                    (px[j + 1] - uy * off * (1 - k), py[j + 1] + ux * off * (1 - k))], alpha * f * press[j], w * k)


def lay(P, dens, r, ang_fn, spacing, length, width, alpha, jitter=0.16, area=None, curve=0.08):
    lmean = 0.5 * (length[0] + length[1])
    g = math.sqrt(lmean * spacing)
    m = int(S / g) + 1
    ar = dens if area is None else area
    for i in r.permutation(m * m):
        x, y = (i % m + r.uniform()) * g, (i // m + r.uniform()) * g
        if x >= S or y >= S:
            continue
        dm = float(sample(dens, x, y))
        if r.uniform() > dm ** 0.7:
            continue
        ang = ang_fn(x, y) + r.normal(0, jitter)
        L = r.uniform(*length)
        ux, uy = math.cos(ang), math.sin(ang)
        for _ in range(4):
            if min(sample(ar, x - ux * L / 2, y - uy * L / 2), sample(ar, x + ux * L / 2, y + uy * L / 2)) > 0.04:
                break
            L *= 0.62
        stick(P, x, y, ang, L, width * r.uniform(0.7, 1.25), alpha * r.uniform(0.7, 1.15) * (0.12 + 0.88 * dm), r, curve=curve)


def lic(noise, ang, length, steps=16):
    h, w = noise.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c, s_ = np.cos(ang), np.sin(ang)
    out = np.zeros_like(noise)
    for k in np.linspace(-length / 2, length / 2, steps):
        out += ndi.map_coordinates(noise, [yy + s_ * k, xx + c * k], order=1, mode="reflect")
    return out / steps


def render(sc, seed=23):
    r = rng(seed)
    a, stem, table, shadow = sc["amask"], sc["stem"], sc["table"], sc["shadow"]
    xx, yy, R = sc["xx"], sc["yy"], sc["R"]
    cx, cy = sc["cx"], sc["cy"]
    grain = paper_texture(r)

    lumA = apple_values(sc, None, highlight=(2.0, 3.0), key=(0.15, 0.68))
    T_apple = np.clip((1 - lumA) * 1.06, 0, 0.97)
    T_lay = np.clip((1 - apple_values(sc, r, highlight=(2.0, 3.0), streak=0.03, key=(0.15, 0.68))) * 1.06, 0, 0.97)
    T_stem = np.clip((1 - stem_values(sc, r)) * 1.15, 0, 0.97)
    wall = 0.70 - 0.50 * smoothstep(0.10, 0.92, xx) + 0.10 * (0.40 - yy) + 0.03 * znoise(90 * U, r)
    fade = smoothstep(0.40, 0.78, np.hypot(xx - 0.47, yy - 0.44) + 0.05 * znoise(60 * U, r))
    wall = np.clip(wall, 0, 1) * (1 - 0.93 * fade)
    tab = (0.05 + 0.06 * smoothstep(0.3, 1.0, xx)) * (1 - 0.8 * fade) + 0.95 * shadow ** 0.9
    T_ground = np.clip(lerp(wall, tab, blur(table, 2.5 * U)), 0, 0.97).astype(np.float32)

    lat = sc["meridian"] + np.pi / 2
    diag = -0.98
    wall_ang = diag + 0.22 * znoise(220 * U, r)

    def ang_ground(x, y):
        return r.normal(0.03, 0.07) if sample(table, x, y) > 0.5 else float(sample(wall_ang, x, y))

    def ang_form(w):
        def fn(x, y):
            fa = float(sample(lat, x, y))
            return diag + w * math.atan2(math.sin(2 * (fa - diag)), math.cos(2 * (fa - diag))) / 2
        return fn

    def masses(T, where, area, ang_fn, passes, rr=None):
        P = Pressure()
        Ts = blur(T, 3 * U)
        for w, L, spc, al in passes:
            cur = blur(P.array(), 0.5 * w * U)
            deficit = (np.clip((Ts - cur) / 0.34, 0, 1) * where).astype(np.float32)
            lay(P, deficit, r if rr is None else rr, ang_fn, spc * U, (L[0] * U, L[1] * U), w * U, al, area=area)
        return blur(P.array(), 1.2 * U)

    def rubbed(q, m, sig):
        return blur(q * m, sig) / (blur(m, sig) + 1e-3)

    pA = masses(T_lay, a, a, ang_form(0.35), [(16, (60, 130), 10, 0.52), (11, (45, 100), 8, 0.56), (7.5, (35, 80), 6, 0.62)])
    pale = 1 - smoothstep(0.08, 0.42, blur(T_ground, 2 * U))
    pG = masses(T_ground, (1 - a) * (1 - pale), (T_ground > 0.06).astype(np.float32) * (1 - a), ang_ground,
                [(26, (100, 230), 15, 0.50), (16, (70, 160), 10, 0.52), (11, (50, 120), 8, 0.56), (7.5, (40, 95), 6, 0.62)])
    pA = lerp(pA, rubbed(pA, a, 6 * U), 0.82)
    pG = lerp(pG, rubbed(pG, 1 - a, 7 * U), 0.70)
    pG = lerp(pG, motion_blur(pG, diag, 20 * U), 0.35 * (1 - table))
    r_wall = np.random.default_rng(seed + 1000)
    wall_m = (1 - a) * (1 - pale) * (1 - blur(table, 2.5 * U))
    pW = masses(T_ground, wall_m, (T_ground > 0.06).astype(np.float32) * (1 - a), ang_ground,
                [(38, (150, 320), 26, 0.48), (24, (100, 220), 17, 0.52), (24, (90, 200), 17, 0.52)], rr=r_wall)
    pW = lerp(pW, rubbed(pW, 1 - a, 8 * U), 0.55)
    pG = lerp(pG, pW, smoothstep(0.2, 0.7, wall_m))
    pG = pG + pale * blur(T_ground, 3 * U)

    h = S // 2
    field = np.where(table > 0.5, 0.03, wall_ang)[::2, ::2].astype(np.float32)
    drag = lic(fbm([1.2, 3.0], [1.0, 0.8], r, h), field, 14 * U / 2)
    drag = np.asarray(Image.fromarray(_zs(drag).astype(np.float32)).resize((S, S), Image.BICUBIC))
    toneA = 0.72 * T_apple + 0.28 * pA * 1.10
    kG = lerp(0.55, 0.22, table)
    toneG = ((1 - kG) * T_ground + kG * pG * 1.04) * (1 + 0.02 * drag * (1 - table))

    lost = np.clip(0.9 * smoothstep(0.55, 0.9, uni(znoise(70 * U, r))) + 0.6 * smoothstep(0.3, 0.8, shadow), 0, 1)
    edge = lerp(blur(a, 1.5 * U), blur(a, 4.0 * U), lost)
    sedge = blur(stem, 0.6 * U)
    tone = lerp(lerp(toneG, toneA, edge), T_stem, sedge)
    T_all = lerp(lerp(T_ground, T_apple, edge), T_stem, sedge)
    dep = np.clip(tone * (0.85 + 0.30 * grain), 0, 1)

    PF = Pressure()
    darks = smoothstep(0.62, 0.85, T_all)
    sarea = (blur(stem, 2 * U) > 0.05).astype(np.float32)
    for w, L, spc, al, fn, where in [
        (2.6, (30, 75), 5.0, 0.30, ang_form(0.9), darks * a),
        (2.2, (25, 60), 4.6, 0.30, ang_form(0.2), darks * a),
        (2.4, (40, 100), 5.0, 0.28, ang_ground, darks * (1 - a)),
        (1.6, (6, 16), 2.4, 0.60, lambda x, y: 1.45 + r.normal(0, 0.2), sarea),
        (1.6, (6, 16), 2.4, 0.70, lambda x, y: diag, sarea),
    ]:
        dens = (where * (0.45 if where is not sarea else np.clip((T_all - 0.3) / 0.5, 0, 1))).astype(np.float32)
        lay(PF, dens, r, fn, spc * U, (L[0] * U, L[1] * U), w * U, al, jitter=0.09, area=where, curve=0.03)
    pf = blur(PF.array(), 0.6 * U)
    out = 1 - (1 - dep) * (1 - np.clip(pf * (0.70 + 0.38 * grain), 0, 1))

    E = Pressure()
    hx, hy = sc["hl"]
    fa = float(sample(lat, hx, hy))
    for _ in range(6):
        x, y = hx + r.normal(0.02 * R, 0.20 * R), hy + r.normal(0.04 * R, 0.16 * R)
        if sample(lumA, x, y) < 0.62 or sample(a, x, y) < 0.95:
            continue
        ang = float(sample(lat, x, y)) + r.normal(0, 0.15)
        L = r.uniform(0.16, 0.32) * R
        E.line([(x - math.cos(ang) * L / 2, y - math.sin(ang) * L / 2), (x + math.cos(ang) * L / 2, y + math.sin(ang) * L / 2)],
               0.13, r.uniform(30, 44) * U)
    e_soft = blur(E.array(), 10 * U)
    E2 = Pressure()
    for q in range(3):
        L = r.uniform(0.10, 0.15) * R
        x, y = hx + (q - 1) * 0.014 * R, hy + (q - 1) * 0.030 * R
        E2.line([(x - math.cos(fa) * L / 2, y - math.sin(fa) * L / 2), (x + math.cos(fa) * L / 2, y + math.sin(fa) * L / 2)], 0.85, 7 * U)
    sp = sc["stem_pts"]
    for i in range(3, len(sp) - 1):
        E2.line([(sp[i][0] - 0.016 * R, sp[i][1]), (sp[i + 1][0] - 0.016 * R, sp[i + 1][1])], 0.55, 2.4 * U)
    glow = 0.55 * smoothstep(0.10, 0.75, sc["spec"])
    e = np.clip(np.maximum(e_soft, glow), 0, 1) * a
    out = out * (1 - e * (0.72 + 0.26 * (1 - grain)))

    r2 = rng(seed + 101)
    light_plane = (a * smoothstep(0.40, 0.62, lumA) * (1 - np.clip(glow * 1.6, 0, 1))).astype(np.float32)
    carry = (a * smoothstep(0.28, 0.55, lumA) * (1 - np.clip(glow * 1.6, 0, 1))).astype(np.float32)
    rho = np.clip(sc["rho"], 0, 1)
    mottle = 0.030 * znoise(13 * U, r2) + 0.028 * znoise(34 * U, r2)
    turn = 0.07 * smoothstep(0.72, 1.0, rho)
    out = np.clip(out + (0.025 + mottle + turn) * light_plane * (0.85 + 0.3 * grain), 0, 1)

    PD = Pressure()
    toward_half = np.clip(1.25 - lumA, 0, 1)
    cavx, cavy = sc["cav"]
    bowl = np.exp(-(((xx * S - cavx) / (1.6 * sc["ca"])) ** 2 + ((yy * S - cavy) / (2.2 * sc["cb"])) ** 2)).astype(np.float32)
    hand, cross = ang_form(0.30), (lambda x, y: diag + 0.62 + 0.2 * (ang_form(1.0)(x, y) - diag) * 0.3)
    for w, L, spc, al, fn, dens in [
        (1.8, (24, 58), 3.4, 0.24, hand, carry * 0.60 * toward_half),
        (1.6, (18, 44), 3.2, 0.20, cross, carry * 0.34 * toward_half),
        (1.6, (14, 34), 3.0, 0.22, hand, carry * 0.30),
        (1.5, (8, 22), 2.6, 0.30, hand, a * bowl * 0.55),
    ]:
        lay(PD, dens.astype(np.float32), r2, fn, spc * U, (L[0] * U, L[1] * U), w * U, al, jitter=0.08, area=carry, curve=0.03)
    for _ in range(70):
        x, y = cx + r2.uniform(-1, 1) * R, cy + r2.uniform(-1, 1) * R
        if sample(light_plane, x, y) > 0.3:
            PD.dot(x, y, r2.uniform(0.8, 1.5) * U, r2.uniform(0.25, 0.55))
    pd = blur(PD.array(), 0.5 * U)
    out = 1 - (1 - out) * (1 - np.clip(pd * (0.72 + 0.36 * grain), 0, 1))

    e = np.clip(np.maximum(blur(E2.array(), 1.3 * U), 0.45 * lenticels(sc, r2) * light_plane), 0, 1) * np.maximum(a, stem)
    out = out * (1 - e * (0.72 + 0.26 * (1 - grain)))

    d_ = (blur(out, 3 * U) - T_apple)[a > 0.9]
    ndl = sc["ndl"]
    k_ = {"light": (a > 0.95) & (ndl > 0.6), "half": (a > 0.95) & (ndl > 0.15) & (ndl < 0.4), "core": (a > 0.95) & (ndl > -0.22) & (ndl < -0.04)}
    print("  charcoal |drawn-aimed|", round(float(np.abs(d_).mean()), 3), "bias", round(float(d_.mean()), 3),
          " darkness:", {n: round(float(out[m].mean()), 2) for n, m in k_.items()},
          " unevenness of light plane:", round(float(blur(out, 1.5 * U)[k_["light"]].std()), 3))

    dust = (uni(znoise(0.6 * U, r)) > 0.9990).astype(np.float32)
    out = np.clip(out + 1.2 * blur(dust, 0.7 * U) * smoothstep(0.1, 0.5, blur(T_all, 30 * U)), 0, 1)

    paper = np.array([0.925, 0.895, 0.835]) * (1 + 0.035 * (grain[..., None] - 0.5)) \
        * (1 + 0.015 * znoise(150 * U, r)[..., None])
    black = np.array([0.075, 0.072, 0.072])
    return lerp(paper, black, np.clip(out * 1.05, 0, 0.975)[..., None])
