import math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .core import C, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure, sample, grid, fold, small_features
from .faces import large_face, skin_of_large_face, person
from .values import key, counterchange, plain_to_its_edges, settle

HAND = -0.98
DEBUG = None


def _zs(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def motion_blur(a, angle, length):
    n = max(2, int(length))
    out = np.zeros_like(a)
    for i in range(n):
        t = i - n / 2
        out += ndi.shift(a, (np.sin(angle) * t, np.cos(angle) * t), order=1, mode="nearest")
    return out / n


def lic(noise, ang, length, steps=16):
    h, w = noise.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c, s_ = np.cos(ang), np.sin(ang)
    out = np.zeros_like(noise)
    for k in np.linspace(-length / 2, length / 2, steps):
        out += ndi.map_coordinates(noise, [yy + s_ * k, xx + c * k], order=1, mode="reflect")
    return out / steps


def laid_paper(r):
    U = C.U
    yy, xx = np.mgrid[0:C.H, 0:C.W].astype(np.float32)
    laid = np.sin((yy + 1.2 * U * znoise(120 * U, r)) * (2 * np.pi / (3.2 * U)))
    chain = np.exp(-(((xx + 4 * U * znoise(150 * U, r)) % (58 * U)) - 29 * U) ** 2 / (2 * (1.6 * U) ** 2))
    tooth = fbm([0.6 * U, 1.2 * U, 2.4 * U], [1.0, 0.7, 0.35], r)
    return uni(_zs(tooth + 0.28 * laid - 0.45 * chain))


def stick(P, x, y, ang, L, w, alpha, r, curve=0.08):
    U = C.U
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


def lay(P, dens, r, ang_map, spacing, length, width, alpha, jitter=0.16, area=None, curve=0.08, plane=None):
    lmean = 0.5 * (length[0] + length[1])
    xs, ys = grid(r, math.sqrt(lmean * spacing))
    ar = dens if area is None else area
    for x, y in zip(xs.tolist(), ys.tolist()):
        dm = float(sample(dens, x, y))
        if r.uniform() > dm ** 0.7:
            continue
        ang = float(sample(ang_map, x, y)) + r.normal(0, jitter)
        L = r.uniform(*length)
        ux, uy = math.cos(ang), math.sin(ang)
        t0 = float(sample(plane, x, y)) if plane is not None else 0.0
        for _ in range(4):
            if min(sample(ar, x - ux * L / 2, y - uy * L / 2), sample(ar, x + ux * L / 2, y + uy * L / 2)) > 0.04 and (
                    plane is None or max(abs(float(sample(plane, x + ux * L * f, y + uy * L * f)) - t0)
                                         for f in (-0.5, -0.33, -0.17, 0.17, 0.33, 0.5)) < 0.10):
                break
            L *= 0.62
        stick(P, x, y, ang, L, width * r.uniform(0.7, 1.25), alpha * r.uniform(0.7, 1.15) * (0.12 + 0.88 * dm), r, curve=curve)


def render(sc, seed=23, verbose=True):
    U = C.U
    r = rng(seed)
    L, fig = sc.lum, sc.fg
    paper_mode = sc.bg_mode == "paper"
    grain = laid_paper(r)

    if sc.tone is not None:
        T_fig = np.clip(sc.tone, 0, 0.97)
    else:
        T_fig = np.clip(key(L, fig > 0.5, lo_pct=2.0, mid=0.45, own=person(sc), lift=getattr(sc, "key", "auto") != "photo") ** 0.92 * 1.03, 0, 0.97)
    if paper_mode:
        T_gnd, gshape = counterchange(sc, r)
    else:
        T_gnd, gshape = T_fig, np.zeros_like(L)
    k = sc.reach
    weight = sc.fade * (0.80 + 0.20 * smoothstep(0.0, 0.7, sc.focus))
    fin = sc.fade * (0.45 + 0.55 * sc.focus)
    T_fig = T_fig * weight
    if not paper_mode:
        T_gnd = T_fig
    core = smoothstep(0.55, 0.90, sc.focus) * sc.fade * fig
    if sc.near < 0.5:
        T_fig = lerp(blur(T_fig, 1.5 * U), T_fig, 2 * sc.near)
    detail = blur(T_fig, 0.7 * U) - blur(T_fig, 5.0 * U)
    T_fig = np.clip(T_fig + (0.6 * np.maximum(detail, 0) + 0.15 * np.minimum(detail, 0)) * core, 0, 0.97)
    darker = np.clip(blur(T_fig, 0.6 * U) - blur(T_fig, 4.0 * U), 0, None)
    T_fig = np.clip(T_fig + 1.4 * darker * sc.accent, 0, 0.97)

    grainy = smoothstep(0.06, 0.30, sc.coh)
    wall_ang = HAND + 0.22 * znoise(220 * U, r)
    form_ang = (wall_ang + 0.55 * grainy * (1 - 0.75 * sc.smooth) * (fold(sc.flow, wall_ang) - wall_ang)).astype(np.float32)

    def masses(T, where, area, ang_map, passes):
        P = Pressure()
        Ts = blur(T, 3 * U)
        for w, Lr, spc, al in passes:
            cur = blur(P.array(), 0.5 * w * U)
            deficit = (np.clip((Ts - cur) / 0.34, 0, 1) * where).astype(np.float32)
            lay(P, deficit, r, ang_map, spc * U, (Lr[0] * U * k, Lr[1] * U * k), w * U * (0.5 + 0.5 * k), al, area=area)
        return blur(P.array(), 1.2 * U)

    def rubbed(q, m, sig):
        return blur(q * m, sig) / (blur(m, sig) + 1e-3)

    figm = fig if paper_mode else np.ones_like(L)
    pA = masses(T_fig, figm, (figm > 0.5).astype(np.float32), form_ang,
                [(16, (60, 130), 10, 0.52), (11, (45, 100), 8, 0.56), (7.5, (35, 80), 6, 0.62)])
    worked = smoothstep(0.15, 0.60, fin)
    pA = lerp(pA, rubbed(pA, figm, 6 * U), 0.45 + 0.37 * worked)
    Tm = lerp(blur(T_fig, 2.4 * U), blur(T_fig, 0.8 * U), 0.65 * core)
    share = 0.36 * (1 - 0.55 * sc.smooth * worked)
    whole = (figm if sc.bg_mode == "paper" else np.zeros_like(figm)) * smoothstep(0.5, 1.0, sc.near)
    terms = figm * (1 - 0.75 * core * smoothstep(0.5, 1.0, sc.near)) * (1 - 0.90 * whole)
    plain = (sc.flat * terms).astype(np.float32)
    q_ = 4
    lab_, n_ = ndi.label(np.ascontiguousarray(plain[::q_, ::q_] > 0.4))
    if n_:
        small = np.concatenate([[False], ndi.sum(np.ones_like(lab_, np.float32), lab_, np.arange(1, n_ + 1)) * q_ * q_ < 12000 * C.SHEET * C.SHEET])
        if small.any():
            keep = 1 - np.asarray(Image.fromarray(small[lab_].astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
            plain = (plain * smoothstep(0.3, 0.7, blur(keep, 2 * U))).astype(np.float32)
    plain = np.minimum(settle(plain, sc), figm).astype(np.float32)
    loose = lerp(pA, rubbed(pA, figm, 14 * U), 0.78) * 1.06
    toneA = lerp(loose, (1 - share) * Tm + share * pA * 1.10, worked)
    left_rough = smoothstep(0.30, 0.70, uni(znoise(140 * U, r))).astype(np.float32)
    pB = masses(T_fig, plain, (plain > 0.2).astype(np.float32), wall_ang, [(34, (130, 290), 24, 0.30), (22, (90, 200), 16, 0.34)])
    pB = lerp(pB, rubbed(pB, figm, 7 * U), 0.60)
    Te_ = lerp(blur(T_fig, 1.0 * U), blur(T_fig, 3.0 * U), sc.flat)
    big = 0.14 + 0.40 * left_rough
    even = (1 - big) * 0.95 * Te_ + big * pB * 1.10
    toneA = lerp(toneA, even, plain)
    not_dark = smoothstep(0.80, 0.70, blur(T_fig, 3 * U))
    same = plain_to_its_edges(sc, allow=not_dark, broad=30000, tone=T_fig) * terms
    T_near = blur(T_fig * plain, 12 * U) / np.maximum(blur(plain, 12 * U), 1e-3)
    own = smoothstep(0.16, 0.08, np.abs(blur(T_fig, 1.0 * U) - T_near))
    band = settle(np.clip(same - plain, 0, 1) * own, sc, dists=(3, 6)).astype(np.float32)
    level = np.clip(blur(even * plain, 20 * U) / np.maximum(blur(Tm * plain, 20 * U), 1e-3), 0.5, 1.0)
    toneA = toneA * lerp(1.0, level, band * smoothstep(0.02, 0.15, blur(plain, 20 * U)))
    quiet = np.maximum(plain, band)
    if paper_mode:
        pale = 1 - smoothstep(0.08, 0.42, blur(T_gnd, 2 * U))
        pG = masses(T_gnd, (1 - fig) * (1 - pale), (T_gnd > 0.06).astype(np.float32) * (1 - fig), wall_ang,
                    [(26, (100, 230), 15, 0.50), (16, (70, 160), 10, 0.52), (11, (50, 120), 8, 0.56)])
        pG = lerp(pG, rubbed(pG, 1 - fig, 7 * U), 0.70)
        pG = lerp(pG, motion_blur(pG, HAND, 12 * U), 0.25) + pale * blur(T_gnd, 3 * U)
        h2, w2 = C.H // 2, C.W // 2
        drag = lic(fbm([1.2, 3.0], [1.0, 0.8], r, (h2, w2)), wall_ang[::2, ::2][:h2, :w2], 14 * U / 2)
        drag = np.asarray(Image.fromarray(_zs(drag).astype(np.float32)).resize((C.W, C.H), Image.BICUBIC))
        toneG = (0.45 * T_gnd + 0.55 * pG * 1.04) * (1 + 0.05 * drag)
        lost = np.clip(0.9 * smoothstep(0.55, 0.9, uni(znoise(70 * U, r))), 0, 1)
        inner = smoothstep(0.55, 0.95, blur(fig, 1.5 * U))
        edge = lerp(inner, smoothstep(0.35, 0.95, blur(fig, 4.0 * U)), lost)
        tone = lerp(toneG, toneA, edge)
        T_all = lerp(T_gnd, T_fig, edge)
    else:
        tone, T_all, edge = toneA, T_fig, np.ones_like(L)
    dep = np.clip(tone * lerp(0.85 + 0.30 * grain, 0.93 + 0.14 * grain, plain * (1 - 0.8 * left_rough)), 0, 1)

    PF = Pressure()
    darks = smoothstep(0.62, 0.85, T_all) * smoothstep(0.2, 0.7, fin) * (1 - 0.85 * quiet)
    lay(PF, (darks * 0.45).astype(np.float32), r, form_ang, 5.0 * U, (30 * U * k, 75 * U * k), 2.6 * U, 0.30, jitter=0.09, area=darks, curve=0.03)
    lay(PF, (darks * 0.45).astype(np.float32), r, wall_ang, 4.6 * U, (25 * U * k, 60 * U * k), 2.2 * U, 0.30, jitter=0.09, area=darks, curve=0.03)
    deep = (smoothstep(0.80, 0.93, T_all) * (0.35 + 0.65 * core)).astype(np.float32)
    PC = Pressure()
    lay(PC, deep * 0.7, r, form_ang, 4.0 * U, (10 * U * k, 30 * U * k), 4.2 * U, 0.55, jitter=0.12, area=deep, curve=0.04)
    T_plane = blur(T_all, 1.2 * U)
    small_forms = core * smoothstep(1.0, 0.5, sc.near)
    on_skin = np.zeros_like(L)
    big = large_face(sc)
    if big.max() > 0:
        on_skin = big * skin_of_large_face(sc, big * figm)
    carry = (edge * core * (1 - small_forms) * (1 - 0.92 * on_skin) * smoothstep(0.05, 0.20, T_all) * smoothstep(0.75, 0.45, T_all)
             * (1 - 0.85 * quiet)).astype(np.float32)
    for w, Lr, spc, al, kk in [(1.8, (24, 58), 3.4, 0.24, 0.55), (1.6, (14, 34), 3.0, 0.22, 0.30)]:
        lay(PF, carry * kk, r, form_ang, spc * U, (Lr[0] * U * k, Lr[1] * U * k), w * U, al, jitter=0.08, area=carry, curve=0.03,
            plane=T_plane)
    pf = blur(PF.array(), 0.6 * U)
    pc = blur(PC.array(), 1.0 * U)
    out = 1 - (1 - dep) * (1 - np.clip(pf * (0.70 + 0.38 * grain), 0, 1)) * (1 - np.clip(pc * (0.80 + 0.30 * grain), 0, 1))

    E = Pressure()
    lit = edge * smoothstep(0.40, 0.18, T_all) * smoothstep(0.3, 0.8, fin) * sc.smooth
    xs, ys = grid(r, 150 * U)
    for x, y in zip(xs.tolist(), ys.tolist()):
        if sample(lit, x, y) < 0.6:
            continue
        ang = float(sample(form_ang, x, y)) + r.normal(0, 0.15)
        Ln = r.uniform(40, 80) * U
        E.line([(x - math.cos(ang) * Ln / 2, y - math.sin(ang) * Ln / 2), (x + math.cos(ang) * Ln / 2, y + math.sin(ang) * Ln / 2)],
               0.13, r.uniform(30, 44) * U)
    hl = np.maximum(sc.hl * smoothstep(0.4, 0.8, fin), sc.speck * smoothstep(0.2, 0.6, sc.fade))
    e = np.clip(np.maximum(blur(E.array(), 10 * U) * lit, np.maximum(blur(hl, 0.8 * U), 0.45 * blur(hl, 4 * U))), 0, 1)
    out = out * (1 - e * (0.72 + 0.26 * (1 - grain)))
    thin = small_features(1 - blur(T_all, 0.6 * U), 7 * U)
    want = (smoothstep(0.04, 0.12, thin) * edge * smoothstep(0.25, 0.55, blur(T_all, 3.5 * U)) * (0.3 + 0.7 * core)
            * (1 - 0.7 * small_forms)).astype(np.float32)
    want = (want * (1 - 0.92 * on_skin)).astype(np.float32)
    EL = Pressure()
    lay(EL, want, r, form_ang, 3.2 * U, (9 * U * k, 26 * U * k), 1.5 * U, 0.75, jitter=0.10, area=want, curve=0.04)
    out = out * (1 - 0.62 * blur(EL.array(), 0.6 * U) * smoothstep(0.02, 0.10, thin))

    if DEBUG is not None:
        DEBUG.update(T_gnd=T_gnd, T_fig=T_fig, tone=tone, edge=edge, out=out, dep=dep, e=e, carry=carry, on_skin=on_skin,
                     fine=pf, firm=pc, lifted=EL.array(), want=want, plain=plain, flat=sc.flat, band=band)
    if verbose:
        d = (blur(out, 3 * U) - T_all)[figm > 0.5]
        print("  charcoal: |drawn-aimed| %.3f (bias %+.3f)" % (float(np.abs(d).mean()), float(d.mean())))
    dust = (uni(znoise(0.6 * U, r)) > 0.9990).astype(np.float32)
    dust = dust * (1 - np.clip(smoothstep(0.35, 0.75, sc.focus) + blur(sc.accent, 6 * U), 0, 1))
    out = np.clip(out + 1.2 * blur(dust, 0.7 * U) * smoothstep(0.1, 0.5, blur(T_all, 30 * U)), 0, 1)
    paper = np.array([0.925, 0.895, 0.835]) * (1 + 0.035 * (grain[..., None] - 0.5)) * (1 + 0.015 * znoise(150 * U, r)[..., None])
    black = np.array([0.075, 0.072, 0.072])
    return lerp(paper, black, np.clip(out * 1.05, 0, 0.975)[..., None])
