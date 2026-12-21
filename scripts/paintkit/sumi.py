import math
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from .core import C, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure, sample, grid, small_features
from .faces import masked_blur, small_face, large_face, skin_mask, skin_of_large_face, skin_washes, lights_left, touches, BIG
from .values import key
from .scene import structure
from .lines import sketch


def _bleed(M, wet, r):
    U = C.U
    h, w = M.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = wet * U * (1.3 * znoise(3 * U, r, (h, w)) + 4.0 * znoise(22 * U, r, (h, w)))
    dy = wet * U * (1.3 * znoise(3 * U, r, (h, w)) + 4.0 * znoise(22 * U, r, (h, w)))
    Mw = ndi.map_coordinates(M, [yy + dy, xx + dx], order=1, mode="nearest")
    core = blur(Mw, wet * 1.8 * U)
    fib = uni(znoise(2.0 * U, r, (h, w)))
    halo = smoothstep(0.06, 0.45, blur(Mw, wet * 9 * U) * (0.6 + 0.8 * fib))
    pool = np.clip(core - blur(core, 5 * U), 0, 1)
    return np.maximum(core, 0.40 * wet * halo) + 0.55 * wet * pool


def ink_stroke(D, pts, wmax, r, tone=0.6, grad=(1.0, 0.4), dry=0.1, wet=0.5, profile=None, streak=0.06):
    U = C.U
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    L = seg.sum()
    if L < 2:
        return
    n = max(8, int(L / (3.0 * U)))
    t0 = np.concatenate([[0], np.cumsum(seg)]) / L
    tt = np.linspace(0, 1, n + 1)
    px, py = np.interp(tt, t0, pts[:, 0]), np.interp(tt, t0, pts[:, 1])
    px, py = ndi.gaussian_filter1d(px, 3, mode="nearest"), ndi.gaussian_filter1d(py, 3, mode="nearest")
    tx, ty = np.gradient(px), np.gradient(py)
    nrm = np.hypot(tx, ty) + 1e-9
    nxv, nyv = -ty / nrm, tx / nrm
    if profile is None:
        profile = lambda t: (0.05 + 0.95 * smoothstep(0.0, 0.18, t)) * (1 - 0.60 * smoothstep(0.6, 1.0, t))
    wid = wmax * profile(tt)
    B = max(5, int(wmax / (1.5 * U)))
    v = np.linspace(-0.5, 0.5, B)
    hair = ndi.gaussian_filter1d(r.standard_normal(B), 2.0, mode="nearest")
    load = lerp(grad[0], grad[1], v + 0.5) * (1 + streak * hair / (hair.std() + 1e-9))
    kas = ndi.gaussian_filter(r.standard_normal((B, n + 1)), (1.3, max(2.0, n * 0.10)))
    kas = uni((kas - kas.mean()) / (kas.std() + 1e-9))
    dryness = np.clip(dry * (0.10 + 1.15 * tt[None, :] ** 1.3) + 0.35 * dry * (2 * np.abs(v[:, None])) ** 2, 0, 0.97)
    on = kas > dryness
    jj = np.arange(n + 1)[None, :]
    on &= (jj >= (n * r.uniform(0, 0.03, B)).astype(int)[:, None]) & (jj <= n - (n * r.uniform(0, 0.08, B)).astype(int)[:, None])
    alpha = np.clip(tone * load[:, None] * (1 - 0.30 * (0.3 + dry) * tt[None, :]), 0.02, 1)

    X = px[None, :] + nxv[None, :] * v[:, None] * wid[None, :]
    Y = py[None, :] + nyv[None, :] * v[:, None] * wid[None, :]
    pad = int(50 * U)
    x0, x1 = max(0, int(X.min()) - pad), min(C.W, int(X.max()) + pad)
    y0, y1 = max(0, int(Y.min()) - pad), min(C.H, int(Y.max()) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    size = (x1 - x0, y1 - y0)
    cov_im, tone_im, foot_im = (Image.new("L", size, 0) for _ in range(3))
    dcov, dtone, dfoot = ImageDraw.Draw(cov_im), ImageDraw.Draw(tone_im), ImageDraw.Draw(foot_im)
    bw = max(2, int(round(2.4 * U)))
    for b in range(B):
        xb, yb, ob, ab = (X[b] - x0).tolist(), (Y[b] - y0).tolist(), on[b], alpha[b]
        dfoot.line(list(zip(xb, yb)), fill=255, width=bw)
        for j in range(n):
            if ob[j]:
                s_ = [(xb[j], yb[j]), (xb[j + 1], yb[j + 1])]
                dcov.line(s_, fill=255, width=bw)
                dtone.line(s_, fill=int(255 * ab[j]), width=bw)
    Cv = np.asarray(cov_im, np.float32) / 255
    Tn = np.asarray(tone_im, np.float32) / 255
    F = np.asarray(foot_im, np.float32) / 255
    near = blur(Tn, 4 * U) / (blur(Cv, 4 * U) + 1e-3)
    fine = blur(Tn, 1.0 * U) / (blur(Cv, 1.0 * U) + 1e-3)
    far = blur(Tn, 14 * U) / (blur(Cv, 14 * U) + 1e-3)
    tone_f = lerp(far, lerp(near, fine, 0.18), smoothstep(0.03, 0.25, blur(Cv, 4 * U)))
    gaps = np.clip(blur(Cv, 0.8 * U) / (blur(F, 0.8 * U) + 1e-3), 0, 1)
    gaps = np.maximum(gaps, wet * 0.55 * blur(gaps, 3 * U))
    M = _bleed(blur(F, 1.0 * U), wet, r) if wet > 0 else blur(F, 1.0 * U)
    D[y0:y1, x0:x1] += tone_f * M * gaps


def washi(r):
    U = C.U
    cloud = 1 + 0.018 * znoise(180 * U, r) + 0.010 * znoise(40 * U, r)
    tooth = 1 + 0.012 * fbm([0.7 * U, 2 * U], [1, 0.7], r)
    P = Pressure()
    for _ in range(int(520 * C.W * C.H / (2400 * 2400))):
        x, y = r.uniform(0, C.W), r.uniform(0, C.H)
        ang = r.uniform(0, math.pi)
        L = r.uniform(25, 110) * U
        c = r.normal(0, 0.25) * L
        ts = np.linspace(-1, 1, 6)
        px = x + ts * math.cos(ang) * L / 2 - math.sin(ang) * c * (1 - ts ** 2)
        py = y + ts * math.sin(ang) * L / 2 + math.cos(ang) * c * (1 - ts ** 2)
        P.line(list(zip(px.tolist(), py.tolist())), r.uniform(0.02, 0.07), r.uniform(0.8, 1.6) * U)
    paper = np.array([0.948, 0.928, 0.872]) * (cloud * tooth)[..., None]
    return paper * (1 - P.array()[..., None] * np.array([0.55, 0.6, 0.8]))


def _follow(field, T, x, y, r, step, nmax, stop):
    ang = float(sample(field, x, y))
    if r.uniform() < 0.5:
        ang += math.pi
    pts, qx, qy = [(x, y)], x, y
    for _ in range(nmax):
        qx, qy = qx + math.cos(ang) * step, qy + math.sin(ang) * step
        if not (0 <= qx < C.W and 0 <= qy < C.H) or stop(qx, qy):
            break
        pts.append((qx, qy))
        a2 = float(sample(field, qx, qy))
        if math.cos(a2 - ang) < 0:
            a2 += math.pi
        ang = 0.6 * ang + 0.4 * a2 if abs(a2 - ang) < 1.0 else ang
    return pts


def _run(field, x, y, ang, step, nmax, stop):
    pts, qx, qy = [], x, y
    for _ in range(nmax):
        qx, qy = qx + math.cos(ang) * step, qy + math.sin(ang) * step
        if not (0 <= qx < C.W and 0 <= qy < C.H) or stop(qx, qy):
            break
        pts.append((qx, qy))
        a2 = float(sample(field, qx, qy))
        if math.cos(a2 - ang) < 0:
            a2 += math.pi
        d = math.atan2(math.sin(a2 - ang), math.cos(a2 - ang))
        ang = ang + 0.4 * d if abs(d) < 1.0 else ang
    return pts


DEBUG = None
UNDER = 0.15
MID_INK = False
LIGHT_HAND = False
BRUSH_HAND = True
BRUSH_KEEP = 0.5
GAPS = True


def render(sc, seed=53, verbose=True):
    U = C.U
    r = rng(seed)
    H, W = C.H, C.W
    fig = sc.fg
    k = sc.reach
    if sc.tone is not None:
        T = np.clip(sc.tone, 0, 1) * fig
    else:
        from .faces import person
        T = key(sc.lum, fig > 0.5, lo_pct=2.0, mid=0.42, own=person(sc), lift=getattr(sc, "key", "auto") != "photo") * fig
    main = np.clip(smoothstep(0.55, 0.90, sc.focus) + np.clip(1.4 * sc.accent, 0, 1), 0, 1) * (fig > 0.5)
    small = np.clip(blur(T, 0.7 * U) - blur(T, 5.0 * U), 0, None)
    T = np.clip(T + (0.9 * small * main + 1.2 * small * np.clip(1.4 * sc.accent, 0, 1)), 0, 1)
    lead = np.clip(0.65 * sc.interest + 0.35 * smoothstep(0.15, 0.75, sc.focus), 0, 1) * (1 - 0.5 * sc.flat)
    T0 = T.copy()
    lead = np.maximum(lead, main * (1 - sc.flat))
    lead = blur(lead, 8 * U)
    Tk = T * (0.58 + 0.42 * lead)
    if MID_INK:
        T = (0.36 * smoothstep(0.10, 0.42, Tk) + 0.10 * smoothstep(0.50, 0.60, Tk) + 0.52 * smoothstep(0.68, 0.86, Tk)).astype(np.float32)
    else:
        T = (0.36 * smoothstep(0.10, 0.42, Tk) + 0.62 * smoothstep(0.50, 0.80, Tk)).astype(np.float32)
    eye = np.clip(1.5 * sc.accent, 0, 1) * (fig > 0.5)
    if eye.max() > 0:
        T_eye = np.clip(np.minimum(blur(T, 5 * U), 0.55) + 2.4 * (blur(T0, 0.5 * U) - blur(T0, 5 * U)), 0, 1)
        T = lerp(T, T_eye, eye).astype(np.float32)
    thin = smoothstep(0.05, 0.85, sc.fade + (0.16 * znoise(45 * U, r) + 0.07 * znoise(9 * U, r)) * (sc.fade < 0.98)).astype(np.float32)
    thin = thin * smoothstep(0.0, 0.22, sc.fade)
    D = np.zeros((H, W), np.float32)
    line = small_features(blur(T, 0.8 * U), 9 * U)
    company = blur(np.clip(T - 0.40, 0, 1) / 0.6, 45 * U)
    alone = 1 - smoothstep(0.08, 0.20, blur(T, 20 * U))
    Tw = np.clip(T - 0.9 * line * alone, 0, 1)
    main_s = blur(main.astype(np.float32), 3 * U)
    dark = smoothstep(0.49, 0.55, lerp(blur(Tw, 2.5 * U), blur(Tw, 1.0 * U), main_s))
    lab, nl = ndi.label(dark > 0.5)
    keep_dark = np.ones_like(dark)
    if nl:
        idx = np.arange(1, nl + 1)
        size = ndi.sum(np.ones_like(dark), lab, idx)
        lone = ndi.mean(company, lab, idx)
        drop = np.concatenate([[False], (size < 600 * U * U) & (lone < 0.06)])
        keep_dark = 1 - blur(drop[lab].astype(np.float32), 1.5 * U)
    dark = (dark * keep_dark).astype(np.float32)
    goal = 0.27 * dark + 0.20 * smoothstep(0.82, 0.88, blur(Tw, 2.0 * U)) * dark

    lead_s = blur(lead, 20 * U)
    wander = (0.055 * znoise(32 * U, r) + 0.012 * znoise(9 * U, r)) * (1 - 0.8 * lead_s) * (1 - eye)
    washes = [(0.14, 8.0, 0.085, 0.95), (0.30, 6.0, 0.045, 0.80), (0.52, 4.5, UNDER, 0.70)]
    if MID_INK:
        washes.insert(2, (0.41, 5.0, 0.085, 0.75))
    for th, sig, add, wet in washes:
        Tb = blur(Tw, sig * U * (0.6 + 0.4 * k)) + wander
        shape = smoothstep(th - 0.03, th + 0.03, Tb)
        if shape.max() <= 0:
            continue
        if th > 0.5:
            shape = shape * keep_dark
        M = _bleed(shape.astype(np.float32), wet, r)
        vari = 0.75 + 0.5 * uni(0.7 * znoise(90 * U, r) + 0.3 * znoise(25 * U, r))
        D += add * M * vari * (1 + 0.25 * np.clip(Tb - th, 0, 0.3) / 0.3) * thin ** 1.3

    grainy = smoothstep(0.05, 0.30, sc.coh)
    busy = smoothstep(0.012, 0.035, sc.texture)
    n = [0, 0, 0]
    f = 2
    dm = dark[::f, ::f] > 0.5
    half = (ndi.distance_transform_edt(dm) * f).astype(np.float32)
    done = np.zeros_like(dm)
    arm = -0.45 + 0.5 * znoise(220 * U, r)
    along, sure = structure(blur(dark, 5 * U), 14 * U)
    field = np.where(sure > 0.25, along, arm).astype(np.float32)
    nd = 0
    for bw, steps in [(40, (5, 11)), (22, (5, 12)), (11, (5, 12)), (5.5, (4, 10))]:
        w0 = bw * U * (0.6 + 0.4 * k)
        xs, ys = grid(r, 0.62 * w0)
        for x, y in zip(xs.tolist(), ys.tolist()):
            yi, xi = min(dm.shape[0] - 1, int(y) // f), min(dm.shape[1] - 1, int(x) // f)
            if not dm[yi, xi] or done[yi, xi] or half[yi, xi] < 0.22 * w0:
                continue
            th_ = float(sample(thin, x, y))
            if th_ < 0.15 or (bw == 11 and r.uniform() > 0.15 + 0.60 * float(sample(lead, x, y))):
                continue
            if bw < 10 and float(sample(main_s, x, y)) < 0.5:
                continue
            wdt = min(w0, 2.3 * float(half[yi, xi])) * r.uniform(0.85, 1.15)
            a0 = float(sample(field, x, y))
            stop = lambda qx, qy: sample(dark, qx, qy) < 0.35 or half[min(dm.shape[0] - 1, int(qy) // f), min(dm.shape[1] - 1, int(qx) // f)] < 0.30 * wdt
            nst = int(r.integers(*steps))
            fwd = _run(field, x, y, a0, 0.5 * wdt, nst, stop)
            back = _run(field, x, y, a0 + math.pi, 0.5 * wdt, max(2, nst // 2), stop)
            pts = back[::-1] + [(x, y)] + fwd
            if len(pts) < 4:
                c_, s_ = math.cos(a0) * 0.6 * wdt, math.sin(a0) * 0.6 * wdt
                pts = [(x - c_, y - s_), (x - 0.3 * c_, y - 0.3 * s_), (x + 0.3 * c_, y + 0.3 * s_), (x + c_, y + s_)]
            if r.uniform() < 0.5:
                pts = pts[::-1]
            t_ = float(sample(goal, x, y)) - UNDER
            g = (1.0, r.uniform(0.7, 1.0)) if r.uniform() < 0.5 else (r.uniform(0.7, 1.0), 1.0)
            ink_stroke(D, pts, wdt, r, tone=float(np.clip(t_ * r.uniform(0.85, 1.25), 0.08, 0.60)) * th_, grad=g,
                       dry=float(np.clip(r.uniform(0.05, 0.32) + 0.30 * float(sample(busy, x, y)), 0, 0.8)),
                       wet=r.uniform(0.45, 0.85), streak=0.10)
            rad = 0.42 * wdt
            for qx, qy in pts:
                done[max(0, int((qy - rad) / f)):int((qy + rad) / f) + 1, max(0, int((qx - rad) / f)):int((qx + rad) / f) + 1] = True
            nd += 1
    D_w = D.copy() if BRUSH_HAND else None
    plain = sc.flat
    xs, ys = grid(r, 44 * U * k)
    for x, y in zip(xs.tolist(), ys.tolist()):
        t = float(sample(T, x, y)) * float(sample(thin, x, y))
        if r.uniform() > np.clip((t - 0.28) / 0.45, 0, 1) * (0.30 + 0.70 * float(sample(grainy, x, y))) * (1 - 0.9 * float(sample(plain, x, y))):
            continue
        pts = _follow(sc.flow, T, x, y, r, 10 * U, int(r.integers(7, 18)), lambda qx, qy: sample(T, qx, qy) < 0.62 * t)
        if len(pts) < 5:
            continue
        g = (1.0, r.uniform(0.4, 0.7)) if r.uniform() < 0.5 else (r.uniform(0.4, 0.7), 1.0)
        ink_stroke(D, pts, U * k * (16 + 30 * t) * r.uniform(0.7, 1.3), r, tone=(0.05 + 0.10 * t) * r.uniform(0.7, 1.2),
                   grad=g, dry=r.uniform(0.10, 0.45), wet=r.uniform(0.55, 0.95), streak=0.10)
        n[0] += 1
    sweep = 0.25 * znoise(260 * U, r)
    xs, ys = grid(r, 120 * U)
    for x, y in zip(xs.tolist(), ys.tolist()):
        t = float(sample(T, x, y)) * float(sample(thin, x, y))
        if float(sample(plain, x, y)) < 0.6 or r.uniform() > np.clip((t - 0.24) / 0.22, 0, 1) * 0.8:
            continue
        a = float(sample(sweep, x, y)) + (math.pi if r.uniform() < 0.5 else 0.0)
        pts, qx, qy = [(x, y)], x, y
        for _ in range(int(r.integers(14, 26))):
            qx, qy = qx + math.cos(a) * 14 * U, qy + math.sin(a) * 14 * U
            if not (0 <= qx < W and 0 <= qy < H) or sample(plain, qx, qy) < 0.35 or sample(T, qx, qy) * sample(thin, qx, qy) < 0.22:
                break
            pts.append((qx, qy))
            a += r.normal(0, 0.03)
        if len(pts) < 8:
            continue
        ink_stroke(D, pts, U * r.uniform(55, 85), r, tone=(0.025 + 0.05 * t) * r.uniform(0.7, 1.2), grad=(1.0, r.uniform(0.6, 0.9)),
                   dry=r.uniform(0.10, 0.35), wet=r.uniform(0.7, 0.95), streak=0.08)
        n[0] += 1
    xs, ys = grid(r, 36 * U * k)
    for x, y in zip(xs.tolist(), ys.tolist()):
        t = float(sample(T, x, y)) * float(sample(thin, x, y))
        if r.uniform() > np.clip((t - 0.22) / 0.40, 0, 1) * float(sample(busy, x, y)) * 0.75:
            continue
        pts = _follow(sc.flow, T, x, y, r, 9 * U, int(r.integers(6, 14)), lambda qx, qy: sample(T, qx, qy) < 0.55 * t)
        if len(pts) < 5:
            continue
        ink_stroke(D, pts, U * k * (10 + 14 * t) * r.uniform(0.7, 1.3), r, tone=(0.07 + 0.11 * t) * r.uniform(0.7, 1.2),
                   grad=(1.0, r.uniform(0.6, 0.9)), dry=r.uniform(0.70, 0.95), wet=r.uniform(0.05, 0.20), streak=0.14)
        n[1] += 1
    line = line * smoothstep(0.45, 0.85, thin)
    blur_D = blur(D, 30 * U)
    xs, ys = grid(r, 16 * U)
    for x, y in zip(xs.tolist(), ys.tolist()):
        f = float(sample(line, x, y))
        if f < 0.20 or sample(grainy, x, y) < 0.6 or r.uniform() > 0.6:
            continue
        pts = _follow(sc.flow, T, x, y, r, 6 * U, int(r.integers(10, 24)), lambda qx, qy: sample(line, qx, qy) < 0.10)
        inked = float(sample(blur_D, x, y)) > 0.085 or float(sample(main_s, x, y)) > 0.5
        if not inked or len(pts) < 9:
            continue
        ink_stroke(D, pts, U * r.uniform(3.0, 6.0), r, tone=float(np.clip(0.20 + 1.2 * f, 0, 0.55)), grad=(1.0, 0.8),
                   dry=r.uniform(0.15, 0.5), wet=r.uniform(0.15, 0.35))
        n[2] += 1

    n_pale = 0
    D_s = np.clip(D - D_w, 0, None) if BRUSH_HAND else None
    if DEBUG is not None:
        DEBUG.update(D4=D.copy(), fig=fig, thin=thin)
    if sc.bg_mode == "paper":
        white = (blur(fig, 1.2 * U) > 0.5) * smoothstep(0.03, 0.012, blur(D, 2 * U))
        broad = smoothstep(0.55, 0.80, blur(white.astype(np.float32), 8 * U))
        light = smoothstep(0.05, 0.25, blur(broad, 10 * U))
        own = np.maximum(smoothstep(0.55, 0.85, blur(fig, 1.2 * U)), smoothstep(0.02, 0.05, blur(D, 1.2 * U)))
        outside = np.maximum(smoothstep(0.0, 0.5, blur(fig, 7 * U)), 0.75 * smoothstep(0.0, 0.5, blur(fig, 20 * U))) * (1 - own)
        patch = 0.40 + 0.60 * smoothstep(0.30, 0.70, uni(znoise(60 * U, r)))
        D += 0.085 * outside * light * patch * thin
        bare = smoothstep(0.045, 0.015, blur(D, 5 * U)) * smoothstep(0.5, 0.9, blur(fig, 2.5 * U))
        bare = bare * smoothstep(0.80, 0.98, blur(fig, 7 * U))
        if bare.max() > 0.3:
            ln, n_pale = sketch(sc, r, amount=0.8, width=2.6, alpha=0.55, where=bare.astype(np.float32))
            D += 0.055 * np.clip(blur(ln, 2.4 * U) * 2.2, 0, 1) * bare
    if DEBUG is not None:
        DEBUG.update(D5=D.copy())
    face = small_face(sc)
    if face.max() > 0:
        rf = np.random.default_rng(seed + 4000)
        dens = -np.log(np.clip(sc.lum, 0.03, 1.0)).astype(np.float32)
        figf = fig.astype(np.float32)
        wgt = (face * skin_mask(dens, figf, figf) * figf).astype(np.float32)
        sel = wgt > 0.5
        if sel.sum() > 50:
            tone, levels = skin_washes(dens, figf, sel, rf)
            s_d = masked_blur(dens, figf, 1.1 * U)
            left = lights_left(s_d, levels[0], sc, upto=levels[1] + 0.15, L1=levels[1])
            dab, level, dark = touches(s_d, sel, tone, levels, rf)
            wash = 0.26 * np.clip(tone - 0.9 * levels[0], 0, None) * (1 + 0.15 * znoise(18 * U, rf)) * (1 - 0.8 * left)
            ink = wash + blur(dab, 0.6 * U) * np.clip(0.36 * level - wash, 0, 1)
            if DEBUG is not None:
                DEBUG.update(face=face, face_wgt=wgt, face_tone=tone, face_dab=dab, face_left=left, face_levels=levels, face_s=s_d)
            D = lerp(D, ink, 0.92 * wgt).astype(np.float32)
    if BRUSH_HAND:
        rb = np.random.default_rng(seed + 4200)
        dens = -np.log(np.clip(sc.lum, 0.03, 1.0)).astype(np.float32)
        figf = fig.astype(np.float32)
        own = np.clip(small_face(sc) + np.clip(1.5 * sc.accent, 0, 1), 0, 1)
        wgt = (skin_mask(dens, figf, figf) * figf * smoothstep(0.25, 0.75, sc.fade) * (1 - own)).astype(np.float32)
        sel = wgt > 0.5
        if sel.sum() > 50:
            dens_k = -np.log(np.clip(1 - 0.97 * T0, 0.03, 1.0)).astype(np.float32)
            actual = masked_blur(dens_k, figf, 3.2 * 1.5 * U)
            v_ = actual[sel]
            p0 = 42.0
            if float(np.percentile(v_, 42)) > 0.9:
                p0 = float(np.clip(100 * (v_ < 0.9).mean(), 3, 70))
            tone, lv = skin_washes(dens_k, figf, sel, rb, scale=1.5, cuts=(p0, 78), wander=0.32)
            tone = np.clip(tone, 0.75 * actual - 0.10, 1.3 * actual + 0.08)
            s_d = masked_blur(dens, figf, 1.1 * U)
            dab, level, _ = touches(s_d, sel, tone, lv, rb, scale=BIG)
            wash = np.zeros((H, W), np.float32)
            for a, b, wet in ((lv[0], lv[1], 0.85), (lv[1], lv[2], 0.70)):
                if b - a > 1e-3:
                    wash += (b - a) * _bleed(np.clip((tone - a) / (b - a), 0, 1).astype(np.float32), wet, rb)
            vari = 0.80 + 0.40 * uni(0.7 * znoise(90 * U, rb) + 0.3 * znoise(25 * U, rb))
            m0 = sel & (actual < float(np.percentile(v_, p0)))
            d0 = float(dens[m0].mean()) if m0.any() else 0.0
            base = lv[0] * (0.9 - 0.6 * float(smoothstep(0.52, 0.62, d0)) * (sc.bg_mode == "paper"))
            deep = 0.26 * (lv[2] - base)
            wash = 0.26 * np.clip(lv[0] + wash - base, 0, None) * vari * min(1.0, 0.28 / max(deep, 1e-3))
            small_ok = np.maximum(main_s, smoothstep(0.40, 0.60, lead))
            simple = smoothstep(0.30, 0.62, blur(dab, 1.3 * U))
            shape = lerp(simple, dab, small_ok).astype(np.float32)
            lab, nl = ndi.label(shape > 0.5)
            if nl:
                idx = np.arange(1, nl + 1)
                size = ndi.sum(np.ones_like(shape), lab, idx)
                company = ndi.mean(blur((shape > 0.5).astype(np.float32), 22 * U), lab, idx)
                lone = np.concatenate([[False], (size < 150 * U * U) & (company < 0.07)])
                shape = (shape * (1 - np.clip(blur(lone[lab].astype(np.float32), 1.2 * U) * 2.5, 0, 1))).astype(np.float32)
            wetmap = smoothstep(0.30, 0.75, uni(0.7 * znoise(70 * U, rb) + 0.3 * znoise(20 * U, rb)))
            mk = lerp(_bleed(shape, 0.30, rb), _bleed(shape, 0.85, rb), wetmap * (1 - 0.5 * small_ok))
            load = 0.50 + 0.80 * uni(0.6 * znoise(45 * U, rb) + 0.4 * znoise(12 * U, rb))
            own = masked_blur(dens_k, figf, 1.1 * U)
            most = 1.8 * 0.26 * np.clip(own - base, 0, None) * min(1.0, 0.28 / max(deep, 1e-3)) + 0.04
            most = lerp(most, 9.0, smoothstep(0.85 * lv[1], 1.05 * lv[1], own))
            by_plain = smoothstep(0.03, 0.12, blur(sc.flat.astype(np.float32), 90 * U))
            most = lerp(9.0, most, by_plain)
            marks = np.clip(mk, 0, 1.2) * load * np.clip(np.minimum(0.36 * level, most) - wash, 0, 1)
            ink = wash + marks + BRUSH_KEEP * D_s
            if DEBUG is not None:
                DEBUG.update(brush_wgt=wgt, brush_wash=wash, brush_marks=marks, brush_dab=dab, brush_levels=lv, brush_keep=D_s, T0=T0, brush_dens_k=dens_k, brush_sel=sel, brush_shape=shape, brush_small_ok=small_ok, main_s=main_s, brush_d0=d0, brush_base=base)
            D = lerp(D, ink, 0.92 * wgt).astype(np.float32)
            flatm = (sc.flat * figf).astype(np.float32)
            if GAPS and float((by_plain * mk).max()) > 0.05:
                plain_ink = masked_blur(D, flatm, 40 * U)
                plain_dens = masked_blur(dens, flatm, 40 * U)
                round_dens = masked_blur(dens, figf, 14 * U)
                through = (np.clip(mk, 0, 1) * by_plain * smoothstep(0.02, 0.10, blur(flatm, 40 * U)) * wgt
                           * smoothstep(plain_dens + 0.05, plain_dens - 0.10, s_d)
                           * smoothstep(plain_dens - 0.30, plain_dens - 0.55, round_dens)
                           * smoothstep(0.75, 0.60, round_dens)).astype(np.float32)
                if DEBUG is not None:
                    DEBUG.update(brush_through=through, brush_plain_ink=plain_ink, brush_plain_dens=plain_dens, brush_round_dens=round_dens, brush_D_pre=D.copy())
                D = lerp(D, np.minimum(D, plain_ink), through).astype(np.float32)
    face = large_face(sc)
    if LIGHT_HAND:
        face = np.ones((H, W), np.float32)
    if face.max() > 0:
        rf = np.random.default_rng(seed + 4100)
        dens = -np.log(np.clip(sc.lum, 0.03, 1.0)).astype(np.float32)
        figf = fig.astype(np.float32)
        wgt = face * skin_mask(dens, figf, figf) * figf * smoothstep(0.25, 0.75, sc.fade)
        wgt = (wgt if LIGHT_HAND else wgt * skin_of_large_face(sc, wgt)).astype(np.float32)
        sel = wgt > 0.5
        if sel.sum() > 50:
            tone, lv = skin_washes(dens, figf, sel, rf, scale=1.5, cuts=(42, 78), wander=0.32)
            s_d = masked_blur(dens, figf, 1.1 * U)
            left = lights_left(s_d, lv[0], sc, upto=lv[1] + 0.15, L1=lv[1], scale=BIG)
            dab, level, dark = touches(s_d, sel, tone, lv, rf, scale=BIG)
            wash = 0.26 * np.clip(tone - 0.9 * lv[0], 0, None) * (1 + 0.15 * znoise(30 * U, rf)) * (1 - 0.8 * left)
            ink = wash + blur(dab, 0.6 * U) * np.clip(0.36 * level - wash, 0, 1)
            if DEBUG is not None:
                DEBUG.update(face=face, face_wgt=wgt, face_tone=tone, face_dab=dab, face_left=left, face_levels=lv, face_s=s_d)
            D = lerp(D, ink, 0.92 * wgt).astype(np.float32)
    paper = washi(r)
    resist = 1 - 0.10 * uni(znoise(1.0 * U, r)) ** 3
    out = paper * np.exp(-3.1 * D[..., None] * resist[..., None] * np.array([1.0, 0.985, 0.94]))
    if verbose:
        print("  sumi: strokes - dark %d, wet %d, dry %d, fine %d, soft divisions %d; pale ink on %.0f%%, dark ink on %.0f%% of the sheet" % (
            nd, n[0], n[1], n[2], n_pale, 100 * float(((D > 0.03) & (D < 0.25)).mean()), 100 * float((D >= 0.25).mean())))
    return np.clip(out, 0, 1)
