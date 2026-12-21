import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .core import C, rng, znoise, fbm, uni, smoothstep, lerp, blur, saturate, luma, brush_streaks
from .faces import masked_blur, small_face, large_face, skin_mask, skin_of_large_face, skin_washes, lights_left, touches, BIG
from .lines import sketch

PAPER = np.array([0.975, 0.962, 0.930], np.float32)


DEBUG = None
FACE_CAP = (1.2, 0.04)


def render(sc, seed=61, verbose=True, underdrawing=True):
    U = C.U
    r = rng(seed)
    H, W = C.H, C.W
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fig = sc.fg
    paper_mode = sc.bg_mode == "paper"
    height = uni(fbm([1.4 * U, 3.0 * U, 7 * U], [0.7, 0.8, 0.5], r))
    valley = 1 - height
    D = np.zeros((H, W, 3), np.float32)

    accident = (1 - 0.9 * smoothstep(0.70, 0.90, blur(np.clip(sc.focus, 0, 1), 6 * U))).astype(np.float32)
    eye = np.clip(1.5 * blur(sc.accent, 1.5 * U), 0, 1)
    accident = (accident * (1 - eye)).astype(np.float32)
    face = small_face(sc)

    def warp(m, amp, scale):
        dx, dy = amp * znoise(scale, r), amp * znoise(scale, r)
        return ndi.map_coordinates(m.astype(np.float32), [yy + dy, xx + dx], order=1, mode="nearest")

    def wash(shape, amount, *, soft=1.0, edge=(3.0, 7.0), rim=0.30, rim_w=6.0, gran=0.35, vari=0.25, blooms=0,
             crisp=True, keep=None, dry=None, lost=0.0, tide=0.0, hand=1.0):
        nonlocal D
        sh = warp(shape, edge[0] * U, edge[1] * U)
        if hand > 0:
            sh = warp(sh, 0.55 * hand * edge[0] * U, 3.5 * U)
        if crisp:
            rag = hand * smoothstep(0.45, 0.80, uni(znoise(55 * U, r)))
            hard = smoothstep(0.35, 0.65, blur(sh, 0.8 * U) + rag * (0.30 * (height - 0.5) + 0.10 * znoise(1.6 * U, r)))
            if lost > 0:
                melt = lost * smoothstep(0.40, 0.78, uni(znoise(60 * U, r)))
                run = blur(sh, 7 * U)
                feather = blur(smoothstep(0.40, 0.60, run + hand * 0.17 * fbm([1.3 * U, 3.2 * U, 8 * U], [1.0, 1.0, 0.9], r)), 0.9 * U)
                hard = lerp(hard, lerp(run, feather, 0.65 * hand), melt)
            sh = hard
        sh = np.clip(blur(sh, soft * U), 0, 1)
        if keep is not None:
            sh = sh * keep
        m = sh * (1 - vari / 2 + vari * uni(0.7 * znoise(90 * U, r) + 0.3 * znoise(30 * U, r)))
        m = m * (1 + 0.5 * vari * (uni(znoise(13 * U, r)) - 0.5))
        if tide > 0:
            f = znoise(42 * U, r) + 0.25 * znoise(11 * U, r)
            c = r.uniform(-0.5, 0.5)
            shore = np.exp(-((f - c) / 0.10) ** 2) * smoothstep(0.45, 0.80, uni(znoise(85 * U, r))) * accident
            m = m * (1 + 0.42 * tide * shore) * (1 - 0.20 * tide * smoothstep(c, c + 0.35, f))
        ring = np.clip(sh - blur(sh, rim_w * U), 0, 1) * 2
        ring = ring * smoothstep(0.12, 0.50, uni(znoise(70 * U, r)))
        m = m * (1 + rim * 3.0 * ring) * (1 - 0.30 * rim * sh * (1 - np.clip(ring, 0, 1))) * (1 + 0.22 * gran * (valley - 0.5))
        if hand > 0:
            line_ = np.clip(sh - blur(sh, 1.3 * U), 0, 1) * 2 * smoothstep(0.20, 0.60, uni(znoise(45 * U, r)))
            low = np.clip(sh - ndi.shift(blur(sh, 5 * U), (-7 * U, 2 * U), order=1, mode="nearest"), 0, 1)
            low = low * smoothstep(0.35, 0.75, uni(znoise(80 * U, r))) * accident
            tracks = np.clip(brush_streaks(r, r.normal(-0.30, 0.55), 6 * U, 75 * U), -2, 2) * 0.5
            m = m * (1 + hand * (1.5 * rim * line_ + 0.40 * low + 0.11 * tracks * (0.4 + 0.6 * accident)))
        if dry is not None:
            skate = smoothstep(0.78, 0.93, height) * smoothstep(0.40, 0.75, uni(znoise(35 * U, r)))
            m = m * (1 - dry * skate)
        s_ = amount.mean(-1) * m
        for _ in range(blooms):
            ys, xs = np.nonzero((s_ > 0.3 * s_.max()) & (sh > 0.9) & (accident > 0.7))
            if len(xs) == 0:
                break
            i = int(r.integers(0, len(xs)))
            cy, cx = ys[i], xs[i]
            rb = r.uniform(16, 46) * U
            ang = np.arctan2(yy - cy, xx - cx)
            wob = 1 + 0.18 * np.sin(ang * r.integers(2, 4) + r.uniform(0, 6.3)) + 0.06 * np.sin(ang * 7 + r.uniform(0, 6.3))
            blob = warp(smoothstep(1.05, 0.92, np.hypot(yy - cy, xx - cx) / (rb * wob)), 4.0 * U, 7.0 * U)
            blob = warp(blob, 1.6 * U, 2.6 * U)
            band = np.clip(blob - blur(blob, 2.5 * U), 0, 1) * 2
            m = m * (1 - 0.38 * blob * accident) + 0.34 * band * sh * accident * float(s_.max())
        D = D + m[..., None] * amount

    tgt = np.clip(saturate(sc.rgb, 1.15) ** 0.92, 0.02, 1.0)
    Dt = (0.94 * np.clip(-np.log(tgt / PAPER[None, None, :]), 0, 4)).astype(np.float32)
    fin = np.clip(sc.focus, 0, 1)
    reach = (0.17 if paper_mode else 0.12) * (1 - 0.65 * blur(np.clip(sc.focus, 0, 1), 20 * U))
    wob = np.clip(1 + 0.55 * znoise(60 * U, r) + 0.22 * znoise(15 * U, r), 0.25, 2.2)
    sheet = np.maximum(smoothstep(0.012, reach, sc.d_edge * wob),
                       smoothstep(0.8 * reach, 1.5 * reach, sc.d_edge)).astype(np.float32)
    area = (fig * sheet).astype(np.float32)
    solid = (fig * (sheet > 0.03)).astype(np.float32)
    hl = np.clip(np.maximum(smoothstep(0.3, 0.7, blur(sc.hl, 1.5 * U)), 0), 0, 1)
    reserve = 1 - hl

    if paper_mode:
        bgm = 1 - fig
        bg_col = np.median(sc.rgb[bgm > 0.9].reshape(-1, 3), 0) if (bgm > 0.9).any() else np.array([1.0, 1.0, 1.0])
        if luma(bg_col[None])[0] > 0.88 and (bg_col.max() - bg_col.min()) < 0.08:
            bg_col, k_bg = np.array([0.80, 0.85, 0.90]), 0.55
        else:
            k_bg = 0.85
        near = smoothstep(0.04, 0.40, blur(fig, 55 * U) + 0.10 * znoise(80 * U, r)) * smoothstep(0.1, 0.5, fin + 0.2)
        gap = smoothstep(0.62, 0.88, uni(znoise(60 * U, r)))
        tight = 1 - smoothstep(0.30, 0.60, blur(fig, 1.0 * U))
        loose = 1 - smoothstep(0.02, 0.12, blur(fig, 2.5 * U))
        around = lerp(tight, loose, gap)
        amt = np.clip(-np.log(np.clip(bg_col, 0.03, 0.999) / PAPER), 0, 4) * k_bg
        if luma(bg_col[None])[0] < 0.30:
            amt = amt * (0.38 / max(float(amt.mean()), 1e-3))
        wash(near * sc.fade, np.broadcast_to(amt, (H, W, 3)) * (0.6 + 0.5 * uni(znoise(120 * U, r)))[..., None],
             soft=8.0, edge=(5.0, 30.0), rim=0.15, gran=0.20, blooms=1, keep=around, crisp=False)

    s_all = Dt.mean(-1)
    v = s_all[(area > 0.5)]
    v = v[v > 0.05] if (v > 0.05).any() else np.array([0.1, 0.2, 0.4])
    lows = [0.05] + [float(np.percentile(v, q)) for q in (24, 48, 70, 88)]
    highs = lows[1:] + [9.0]
    cen = []
    for lo, hi in zip(lows, highs):
        b_ = v[(v >= lo) & (v < hi)]
        cen.append(float(b_.mean()) if b_.size else lo)
    steps = [cen[0]] + [cen[i] - cen[i - 1] for i in range(1, len(cen))]
    FLAT = 0.70
    params = [
        (6.0, 14.0, dict(soft=1.2, edge=(2.5, 20.0), rim=0.22, gran=0.20, vari=0.42, blooms=3, lost=0.5, tide=0.8)),
        (5.0, 9.0, dict(soft=1.0, edge=(3.0, 14.0), rim=0.42, rim_w=5.0, gran=0.30, vari=0.40, blooms=2, lost=0.6, tide=1.0)),
        (3.6, 5.0, dict(soft=1.0, edge=(3.0, 12.0), rim=0.42, rim_w=4.5, gran=0.35, vari=0.34, blooms=2, lost=0.5, tide=0.8)),
        (2.5, 3.0, dict(soft=0.9, edge=(2.2, 9.0), rim=0.34, rim_w=4.0, gran=0.35, vari=0.26, blooms=1, lost=0.35, tide=0.5)),
        (1.4, 1.5, dict(soft=0.6, edge=(1.2, 6.0), rim=0.12, gran=0.25, vari=0.15, lost=0.2)),
    ]
    dryness = (0.30 * smoothstep(0.014, 0.040, sc.texture)).astype(np.float32)
    fin_s = blur(fin, 20 * U)
    ks = 0.5 + 0.5 * sc.near
    for k, ((sig_s, sig_c, kw), lo, hi, step) in enumerate(zip(params, lows, highs, steps)):
        s_k = lerp(masked_blur(s_all, area, sig_s * 1.7 * ks * U), masked_blur(s_all, area, sig_s * 0.8 * ks * U), fin_s)
        s_k = lerp(s_k, masked_blur(s_all, area, 0.8 * U), eye)
        col = masked_blur(Dt, area, sig_c * ks * U)
        kw = dict(kw, edge=(kw["edge"][0] * ks, kw["edge"][1]))
        unit = col / np.maximum(col.mean(-1, keepdims=True), 1e-3)
        amount = FLAT * step + (1 - FLAT) * np.clip(s_k - lo, 0, hi - lo)
        if k == 0:
            amount = np.minimum(amount, 1.1 * s_k + 0.02)
        band = float(min(hi - lo, 0.6)) if hi < 9 else float(max(step, 0.15))
        s_w = s_k + band * (0.22 * znoise(34 * ks * U, r) + 0.035 * znoise(9 * ks * U, r)) * (1 - 0.90 * smoothstep(0.30, 0.80, fin_s)) * (1 - eye)
        shape = smoothstep(lo - 0.015, lo + 0.015, s_w) * solid * reserve
        tint = r.normal(0, 1, 3)
        tint = (tint - tint.mean()) / (np.abs(tint - tint.mean()).max() + 1e-6)
        unit = unit * (1 + 0.085 * znoise(75 * U, r)[..., None] * tint * (0.4 + 0.6 * accident[..., None]))
        if k == len(params) - 1:
            shape = shape * smoothstep(0.15, 0.45, fin)
        keep_k = fig * np.clip((sheet - 0.13 * k) / (1 - 0.13 * k), 0, 1)
        wash(shape, unit * amount[..., None], keep=keep_k, dry=dryness if k >= 2 else None, **kw)

    if DEBUG is not None:
        DEBUG.update(D_washes=D.copy())
    point = np.clip(smoothstep(0.55, 0.90, sc.focus) + sc.accent, 0, 1) * solid
    if point.max() > 0:
        s_f = masked_blur(s_all, area, 0.6 * U)
        col = masked_blur(Dt, area, 1.2 * U)
        unit = col / np.maximum(col.mean(-1, keepdims=True), 1e-3)
        for lo_, amt in ((lows[3], 0.30), (lows[4], 0.45)):
            shape = smoothstep(lo_, lo_ + 0.10, s_f) * point * reserve
            have = D.mean(-1)
            wash(shape, unit * np.clip(s_f - have, 0, 0.8)[..., None] * amt, soft=0.35, edge=(0.6, 5.0), rim=0.10, gran=0.1,
                 vari=0.10, keep=solid, hand=0.25)
    main = np.clip(smoothstep(0.45, 0.85, blur(fin, 8 * U)) + blur(sc.accent, 4 * U), 0, 1)
    wet_in = ((1 - main) * smoothstep(0.10, 0.45, uni(znoise(85 * U, r)))).astype(np.float32)
    far_run = uni(fbm([2.2 * U, 6 * U, 16 * U], [0.8, 1.0, 1.0], r))[..., None]
    run = lerp(blur(D, 3.5 * U), blur(D, 15 * U), far_run)
    tint = r.normal(0, 1, 3)
    tint = (tint - tint.mean()) / (np.abs(tint - tint.mean()).max() + 1e-6)
    run = run * (1 + 0.09 * znoise(45 * U, r)[..., None] * tint)
    if DEBUG is not None:
        DEBUG.update(D_point=D.copy(), wet_in=wet_in, main=main)
    D = lerp(D, run, 0.85 * wet_in[..., None])
    if DEBUG is not None:
        DEBUG.update(D_wet=D.copy())
    if face.max() > 0:
        skin = skin_mask(s_all, area, fig)
        wgt = (face * skin * fig).astype(np.float32)
        sel = wgt > 0.5
        if sel.sum() > 50:
            tone, levels = skin_washes(s_all, area, sel, r)
            col_f = masked_blur(Dt, area, 6.0 * U)
            pigment = 1 + 0.10 * znoise(22 * U, r) + 0.05 * znoise(6 * U, r) + 0.22 * (valley - 0.5)
            painted = col_f / np.maximum(col_f.mean(-1, keepdims=True), 1e-3) * (tone * pigment)[..., None]
            s_d = masked_blur(s_all, area, 1.1 * U)
            left = lights_left(s_d, levels[0], sc, L1=levels[1])
            painted = painted * (1 - 0.80 * left)[..., None]
            dab, level, dark = touches(s_d, sel, tone, levels, r)
            col_d = masked_blur(Dt, area, 3.0 * U)
            painted = painted + col_d / np.maximum(col_d.mean(-1, keepdims=True), 1e-3) * (dab * np.clip(level - tone, 0, 2.5))[..., None]
            if DEBUG is not None:
                DEBUG.update(face=face, skin=skin, s_all=s_all, area=area, solid=solid, fig=fig, tone=tone, dab=dab, s_d=s_d, left=left,
                             levels=levels, dark=dark, D_before=D.mean(-1).copy())
            D = lerp(D, painted, (0.92 * wgt)[..., None])
            eye = eye * (1 - wgt)
    big = large_face(sc)
    face_big = np.zeros((H, W), np.float32)
    if big.max() > 0:
        wgt = big * skin_mask(s_all, area, fig) * fig * smoothstep(0.05, 0.40, sheet)
        wgt = (wgt * skin_of_large_face(sc, wgt)).astype(np.float32)
        sel = wgt > 0.5
        if sel.sum() > 50:
            tone, lv = skin_washes(s_all, area, sel, r, scale=1.5, cuts=(34, 60, 82), wander=0.30)
            tone = np.minimum(tone, FACE_CAP[0] * masked_blur(s_all, area, 12 * U) + FACE_CAP[1]) if FACE_CAP else tone
            col_f = masked_blur(Dt, area, 6.0 * U)
            pigment = 1 + 0.08 * znoise(30 * U, r) + 0.04 * znoise(8 * U, r) + 0.10 * (valley - 0.5)
            painted = col_f / np.maximum(col_f.mean(-1, keepdims=True), 1e-3) * (tone * pigment)[..., None]
            s_d = masked_blur(s_all, area, 1.1 * U)
            left = lights_left(s_d, lv[0], sc, L1=lv[1], scale=BIG)
            painted = painted * (1 - 0.80 * left)[..., None]
            dab, level, dark = touches(s_d, sel, tone, (lv[0], lv[1], lv[3]), r, scale=BIG)
            col_d = masked_blur(Dt, area, 3.0 * U)
            painted = painted + col_d / np.maximum(col_d.mean(-1, keepdims=True), 1e-3) * (dab * np.clip(level - tone, 0, 2.5))[..., None]
            if DEBUG is not None:
                DEBUG.update(face=big, s_all=s_all, area=area, solid=solid, fig=fig, tone=tone, dab=dab, s_d=s_d, left=left,
                             levels=lv, dark=dark, D_before=D.mean(-1).copy())
            D = lerp(D, painted, (0.92 * wgt)[..., None])
            face_big = wgt
            if DEBUG is not None:
                DEBUG.update(wgt_big=wgt, D_face=D.copy())
    if eye.max() > 0:
        if DEBUG is not None:
            DEBUG.update(D_pre_eye=D.copy())
        s_e = masked_blur(s_all, area, 0.5 * U)
        local = s_e - masked_blur(s_all, area, 5 * U)
        touch = smoothstep(0.06, 0.22, local) * eye * solid * reserve
        want = np.clip(s_e * 1.15 - D.mean(-1), 0, 1.2)
        col_e = masked_blur(Dt, area, 1.0 * U)
        D = D + (col_e / np.maximum(col_e.mean(-1, keepdims=True), 1e-3)) * (touch * want * 0.85)[..., None]
        lighter = smoothstep(0.05, 0.18, -local) * eye
        thin = np.maximum(1 - 0.45 * lighter, np.minimum(1.0, s_e / np.maximum(D.mean(-1), 1e-3)))
        D = D * thin[..., None]
    if DEBUG is not None:
        DEBUG.update(D_final=D.copy(), sheet=sheet, eye=eye)
    out = PAPER * (1 + 0.012 * (height[..., None] - 0.5)) * np.exp(-D)
    n_lines = 0
    if underdrawing:
        reach_ = blur(fig * smoothstep(0.10, 0.45, sheet), 14 * U)
        ln, n_lines = sketch(sc, r, amount=0.75 + 0.5 * sc.near,
                             where=smoothstep(0.02, 0.25, reach_) * (sc.d_edge > 0) * (1 - 0.95 * np.maximum(face, face_big)))
        covered = np.clip(D.mean(-1) / 1.2, 0, 1)
        out = out * (1 - (0.62 * ln * (1 - 0.6 * covered))[..., None] * np.array([1.0, 1.0, 0.96]))
    if verbose:
        m = area > 0.8
        print("  watercolor: mean |painted-aimed| %.3f, wash levels %s, %d pencil lines, wet-in-wet over %.0f%% of the sheet" % (
            float(np.abs(blur(out, 4 * U) - blur(tgt, 4 * U))[m].mean()), [round(c, 2) for c in cen], n_lines,
            100 * float((wet_in > 0.5).mean())))
    return np.clip(out, 0, 1)
