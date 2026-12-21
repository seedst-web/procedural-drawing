import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .core import C, rng, znoise, fbm, uni, smoothstep, lerp, blur, Pressure, sample, grid, fold, paper_grain
from .scene import structure
from .values import key, nearest_edge, part_from_grain, strands_of, of_its_side, settle
from .faces import person, small_face, skin_by_tone, skin_of_large_face, body_skin, worn_skin

HAND = -0.92


def hatch(P, dens, r, angle, spacing, length, width, alpha, form=None, form_w=0.0, form_mask=None, jitter=0.13,
          curve=0.05, accept=0.8, area=None, per=9, len_map=None, trim=0.0, zone=None, zone_in=None, curl=None):
    lmean = 0.5 * (length[0] + length[1])
    xs, ys = grid(r, np.sqrt(lmean * spacing * per / 1.6))
    keep = r.uniform(0, 1, xs.size) < sample(dens, xs, ys) ** accept
    ar = dens if area is None else area
    for x, y in zip(xs[keep], ys[keep]):
        ang = angle + r.normal(0, jitter)
        if form is not None and form_w > 0:
            fw = form_w * (float(sample(form_mask, x, y)) if form_mask is not None else 1.0)
            ang += fw * (fold(float(sample(form, x, y)), ang) - ang)
        ux, uy = np.cos(ang), np.sin(ang)
        k = int(r.integers(max(2, per - 4), per + 6))
        sp = spacing * r.uniform(0.8, 1.25)
        L0 = r.uniform(*length) * (float(sample(len_map, x, y)) if len_map is not None else 1.0)
        c = r.normal(0, curve)
        if curl is not None:
            c = c + (0.34 if c >= 0 else -0.34) * float(sample(curl, x, y))
        a_patch = alpha * r.uniform(0.7, 1.15)
        of_hair = zone is not None and float(sample(zone, x, y)) >= 0.5
        for i in range(k):
            o = (i - k / 2) * sp + r.normal(0, sp * 0.18)
            sl = r.normal(0, L0 * 0.10)
            mx, my = x - uy * o + ux * sl, y + ux * o + uy * sl
            dm = float(sample(dens, mx, my))
            if r.uniform() > dm ** (0.75 * accept) + 0.03:
                continue
            L = L0 * r.uniform(0.75, 1.12)
            if zone is not None:
                bx, by = mx - uy * c * L, my + ux * c * L
                if (float(sample(zone, bx, by)) < 0.5) if of_hair else (float(sample(zone_in, bx, by)) > 0.85):
                    continue
            kept = True
            for _ in range(4):
                xa, ya, xb, yb = mx - ux * L / 2, my - uy * L / 2, mx + ux * L / 2, my + uy * L / 2
                ok = min(sample(ar, xa, ya), sample(ar, xb, yb)) > 0.03 and (
                    trim <= 0 or min(sample(dens, xa, ya), sample(dens, xb, yb)) > trim * dm)
                if ok and trim > 0:
                    ok = min(sample(dens, mx + ux * L * f, my + uy * L * f) for f in (-0.33, -0.17, 0.17, 0.33)) > max(trim, 0.25) * dm
                if ok and zone is not None:
                    b = c * L
                    zs = [float(sample(zone if of_hair else zone_in, mx + ux * L * f - uy * b * (1 - 4 * f * f), my + uy * L * f + ux * b * (1 - 4 * f * f)))
                          for f in (-0.5, -0.33, -0.17, 0.0, 0.17, 0.33, 0.5)]
                    kept = ok = min(zs) > 0.15 if of_hair else max(zs) < 0.85
                if ok and curl is not None:
                    cs = [float(sample(curl, mx + ux * L * f, my + uy * L * f)) for f in (-0.5, -0.25, 0.0, 0.25, 0.5)]
                    kept = ok = max(cs) - min(cs) < 0.5
                if ok:
                    break
                L *= 0.66
            if not kept:
                continue
            ts = np.linspace(-1, 1, 6)
            cc = c * L
            px = mx + ts * ux * L / 2 - uy * cc * (1 - ts ** 2)
            py = my + ts * uy * L / 2 + ux * cc * (1 - ts ** 2)
            a0 = a_patch * r.uniform(0.8, 1.1) * (0.30 + 0.70 * dm)
            w = width * r.uniform(0.85, 1.2)
            for j, pr in enumerate((0.45, 0.95, 1.0, 0.85, 0.40)):
                P.line([(px[j], py[j]), (px[j + 1], py[j + 1])], a0 * pr, w)


DEBUG = None
CAP_H, CAP_B, CAP_S = 0.44, 0.80, 0.98
CAP_W = 0.90


def side_of_lead(P, dens, r, angle, spacing, length, width, alpha):
    xs, ys = grid(r, float(np.sqrt(0.5 * (length[0] + length[1]) * spacing)))
    for x, y in zip(xs.tolist(), ys.tolist()):
        dm = float(sample(dens, x, y))
        if r.uniform() > dm ** 0.7:
            continue
        ang = angle + r.normal(0, 0.10)
        ux, uy = np.cos(ang), np.sin(ang)
        L = r.uniform(*length)
        for _ in range(4):
            if min(sample(dens, x - ux * L / 2, y - uy * L / 2), sample(dens, x + ux * L / 2, y + uy * L / 2)) > 0.04:
                break
            L *= 0.62
        c = r.normal(0, 0.05) * L
        ts = np.linspace(-1, 1, 7)
        px = x + ts * ux * L / 2 - uy * c * (1 - ts ** 2)
        py = y + ts * uy * L / 2 + ux * c * (1 - ts ** 2)
        a0 = alpha * r.uniform(0.75, 1.15) * (0.15 + 0.85 * dm)
        w = width * r.uniform(0.75, 1.25)
        for j, pr in enumerate((0.40, 0.85, 1.0, 1.0, 0.85, 0.40)):
            P.line([(px[j], py[j]), (px[j + 1], py[j + 1])], a0 * pr, w)


def pencil_values(sc, r):
    U = C.U
    L, fig = sc.lum, sc.fg
    Ls = blur(L, 2 * U)
    flat = of_its_side(sc.flat, sc)
    smooth = np.maximum(sc.smooth, smoothstep(0.3, 0.7, flat))
    polish = np.zeros_like(L)
    if sc.bg_mode == "paper" and sc.near > 0.5 and person(sc).max() <= 0:
        broad = blur(sc.smooth * fig, 25 * U) / np.maximum(blur(fig, 25 * U), 1e-3)
        polish = (settle(smoothstep(0.20, 0.50, broad), sc, dists=(8, 16, 24)) * fig * smoothstep(0.5, 1.0, sc.near)).astype(np.float32)
        smooth = np.maximum(smooth, polish)
    soft = smooth * smoothstep(0.24, 0.31, Ls)
    if sc.tone is not None:
        T = sc.tone * fig
    else:
        t = key(L, fig > 0.5, lift=getattr(sc, "key", "auto") != "photo")
        T = lerp(t ** 1.05, 0.05 + 0.70 * t ** 1.2, soft) * fig
        T = np.maximum(T, 0.07 * fig)
        T = part_from_grain(T, sc, person(sc))
    if sc.near < 0.5:
        T = lerp(blur(T, 1.2 * U), T, 2 * sc.near)
    ground = np.zeros_like(L)
    if sc.bg_mode == "paper":
        light_edge, dist = nearest_edge(sc)
        patch = 0.35 + 0.65 * smoothstep(0.25, 0.65, uni(znoise(110 * U, r)))
        ground = (smoothstep(30 * U, 0.0, dist + 5 * U * znoise(40 * U, r)) * (1 - fig) * smoothstep(0.55, 0.72, light_edge)
                  * patch * sc.fade)
        T = T + 0.24 * ground * (0.8 + 0.4 * uni(znoise(40 * U, r)))
    T = T * sc.fade * (0.80 + 0.20 * smoothstep(0.0, 0.7, sc.focus))
    core = smoothstep(0.55, 0.90, sc.focus) * sc.fade * fig
    detail = blur(T, 0.7 * U) - blur(T, 5.0 * U)
    kd = 0.55 + 0.45 * sc.near
    worn = worn_skin(sc) if sc.tone is None else np.zeros_like(L)
    T = np.clip(T + kd * (0.9 * np.maximum(detail, 0) * (1 - 0.8 * sc.flat) * (1 - 0.75 * worn) + 0.22 * np.minimum(detail, 0)) * core, 0, 1)
    darker = np.clip(blur(T, 0.6 * U) - blur(T, 4.0 * U), 0, None)
    T = np.clip(T + 1.6 * darker * sc.accent * fig, 0, 1)
    hl = np.maximum(sc.hl * smoothstep(0.30, 0.70, sc.focus), sc.speck) * sc.fade
    ring = np.clip(blur(hl, 5 * U) - hl, 0, 1)
    T = np.clip(T * (1 - hl) + 0.16 * ring, 0, 1)
    return T.astype(np.float32), soft, ground, core, hl, worn, flat, polish


def render(sc, seed=11, verbose=True):
    U = C.U
    r = rng(seed)
    fig = sc.fg
    k = sc.reach
    T, soft, ground, core, hl, worn, flat, polish = pencil_values(sc, r)
    softm = smoothstep(0.4, 0.6, blur(soft, 3 * U))
    who = person(sc)
    strands = np.zeros_like(who)
    skin_p = np.zeros_like(who)
    their_skin = np.zeros_like(who)
    curls, curl_flow, hull = None, None, None
    combed = strands
    if who.max() <= 0:
        Tn = np.clip(T / np.maximum(sc.fade * (0.80 + 0.20 * smoothstep(0.0, 0.7, sc.focus)), 0.25), 0, 1)
        strands, combed = strands_of(sc, Tn)
        if strands.max() > 0:
            beside = smoothstep(0.3, 0.7, of_its_side(sc.flat * (1 - strands), sc, rounds=2)) * smoothstep(0.3, 0.7, flat)
            strands = (strands * (1 - beside)).astype(np.float32)
            combed = np.minimum(combed, strands)
        if strands.max() > 0:
            tex_ = smoothstep(0.3, 0.7, blur(1 - sc.smooth, 2 * U)) * fig * (1 - smoothstep(0.3, 0.7, flat))
            more = of_its_side(strands, sc, rounds=4, allow=tex_) * tex_
            strands = np.maximum(strands, smoothstep(0.35, 0.65, more) * (1 - small_face(sc))
                                 * (1 - np.clip(1.5 * blur(sc.accent, 6 * U), 0, 1))).astype(np.float32)
        if getattr(sc, "coat", "auto") == "curly" and strands.max() > 0:
            fl2, coh2 = structure(sc.lum, 2.0 * U)
            c25, s25 = blur(coh2 * np.cos(2 * fl2), 25 * U), blur(coh2 * np.sin(2 * fl2), 25 * U)
            order = np.hypot(c25, s25) / np.maximum(blur(coh2, 25 * U), 1e-4)
            tangle = smoothstep(0.86, 0.72, order) * fig * (1 - smoothstep(0.3, 0.7, flat)) * smoothstep(0.3, 0.8, sc.fade)
            q4 = 4
            lab4, n4 = ndi.label(ndi.binary_opening(np.ascontiguousarray(tangle[::q4, ::q4] > 0.5), iterations=2))
            if n4:
                share = ndi.mean(np.ascontiguousarray(strands[::q4, ::q4]), lab4, np.arange(1, n4 + 1))
                size = ndi.sum(np.ones_like(lab4, np.float32), lab4, np.arange(1, n4 + 1)) * q4 * q4
                keep4 = np.concatenate([[False], (share > 0.35) & (size > 4000 * C.SHEET * C.SHEET)])
                coat = np.asarray(Image.fromarray(keep4[lab4].astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
                coat = (smoothstep(0.3, 0.7, blur(coat, 3 * U)) * fig * (1 - small_face(sc))
                        * (1 - np.clip(1.5 * blur(sc.accent, 6 * U), 0, 1))).astype(np.float32)
                if (coat > 0.5).any():
                    Tb = blur(Tn, 2 * U)
                    hull = coat
                    apart = smoothstep(0.30, 0.40, np.abs(Tb - float(np.median(blur(Tn, 4 * U)[coat > 0.5]))))
                    apart = smoothstep(0.30, 0.60, blur(apart, 4 * U))
                    coat = (coat * (1 - apart)).astype(np.float32)
                    lab_e, n_e = ndi.label(sc.accent > 0.5 * float(sc.accent.max()))
                    if n_e >= 2:
                        pts = np.array(ndi.center_of_mass(sc.accent, lab_e, range(1, n_e + 1)))[:2]
                        d_e = float(np.hypot(*(pts[0] - pts[1])))
                        yy_, xx_ = np.mgrid[0:C.H, 0:C.W].astype(np.float32)
                        cy_, cx_ = pts.mean(0)
                        head = smoothstep(2.3 * d_e, 1.8 * d_e, np.hypot(yy_ - cy_ - 0.5 * d_e, xx_ - cx_))
                        hull = (hull * (1 - head)).astype(np.float32)
                        coat = (coat * (1 - head)).astype(np.float32)
                if coat.max() > 0:
                    strands = np.maximum(strands, coat).astype(np.float32)
                    curls, curl_flow = coat, fl2
        sf = small_face(sc)
        if sf.max() > 0 and strands.max() > 0:
            eyes = blur(sc.accent, 9 * U)
            eyes = smoothstep(0.04, 0.16, eyes / (float(eyes.max()) + 1e-6)) * sf
            strands = (strands * (1 - eyes)).astype(np.float32)
            combed = np.minimum(combed, strands)
    if who.max() > 0:
        Tn = np.clip(T / np.maximum(sc.fade * (0.80 + 0.20 * smoothstep(0.0, 0.7, sc.focus)), 0.25), 0, 1)
        T_own = ndi.maximum_filter(blur(Tn, 1.0 * U), size=max(3, int(5 * U)))
        dark_here = smoothstep(0.40, 0.58, blur(Tn, 5 * U)) * smoothstep(0.42, 0.56, T_own) * fig
        combed = (blur(smoothstep(0.50, 0.75, sc.coh), 1.5 * U) * dark_here).astype(np.float32)
        q = 4
        cl = ndi.grey_closing(np.ascontiguousarray(combed[::q, ::q]), size=max(3, int(60 * U / q)) | 1)
        cl = np.asarray(Image.fromarray(cl).resize((C.W, C.H), Image.BILINEAR))
        strands = np.maximum(combed, blur(cl, 2 * U) * dark_here)
        inside = smoothstep(0.75, 0.95, blur(strands, 5 * U))
        strands = strands * np.maximum(smoothstep(0.42, 0.56, blur(Tn, 1.0 * U)), inside)
        strands = smoothstep(0.35, 0.65, strands).astype(np.float32)
        combed = np.minimum(combed, strands)
        lit = smoothstep(0.52, 0.40, blur(Tn, 1.5 * U)) * fig * (1 - strands)
        rest = fig * (1 - strands)
        smooth_rest = blur(sc.smooth * rest, 4 * U) / np.maximum(blur(rest, 4 * U), 1e-3)
        skin_p = np.maximum(lit, smoothstep(0.35, 0.75, smooth_rest) * rest).astype(np.float32)
        if getattr(sc, "face", "auto") == "person":
            skin_t = skin_by_tone(sc) * fig
            strands = (strands * (1 - skin_t)).astype(np.float32)
            combed = np.minimum(combed, strands)
            skin_p = np.maximum(skin_p, skin_t * (1 - strands)).astype(np.float32)
        softm = np.maximum(softm, skin_p)
        face_skin = (who * skin_of_large_face(sc, who * fig) * (1 - strands)).astype(np.float32)
        their_skin = body_skin(sc, face_skin, strands)
        if their_skin.max() <= 0:
            their_skin = face_skin if getattr(sc, "face", "auto") == "person" else np.zeros_like(who)
        if their_skin.max() > 0:
            q4 = 4
            m4 = np.ascontiguousarray(their_skin[::q4, ::q4] > 0.5)
            m4 = ndi.binary_fill_holes(ndi.binary_closing(np.pad(m4, 16), iterations=max(1, int(24 * U / q4)))[16:-16, 16:-16] | m4)
            m4 = np.asarray(Image.fromarray(m4.astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
            their_skin = np.maximum(their_skin, smoothstep(0.3, 0.7, blur(m4, 2 * U)) * fig * (1 - strands)).astype(np.float32)
    if curls is not None:
        cw = blur(curls, 8 * U)
        softm = lerp(softm, 0.6, cw).astype(np.float32)
    soft_in = np.maximum(softm, smoothstep(0.15, 0.50, blur(skin_p, 4 * U)) * fig) if who.max() > 0 else softm
    sk = np.clip(fig * soft_in + ground, 0, 1)
    tx = np.clip(fig * (1 - softm), 0, 1)
    grainy = smoothstep(0.05, 0.25, sc.coh)
    follow = np.clip(sk * 0.30 + tx * grainy, 0, 1) * (0.55 + 0.45 * sc.near)

    whole = (fig if sc.bg_mode == "paper" else np.zeros_like(fig)) * smoothstep(0.5, 1.0, sc.near)
    plain = (flat * np.clip(fig + ground, 0, 1) * (1 - 0.75 * core * smoothstep(0.5, 1.0, sc.near)) * (1 - 0.90 * whole)).astype(np.float32)
    plain = plain * smoothstep(0.03, 0.10, T)
    q_ = 4
    lab_, n_ = ndi.label(np.ascontiguousarray(plain[::q_, ::q_] > 0.4))
    if n_:
        small = np.concatenate([[False], ndi.sum(np.ones_like(lab_, np.float32), lab_, np.arange(1, n_ + 1)) * q_ * q_ < 40000 * C.SHEET * C.SHEET])
        if small.any():
            keep = 1 - np.asarray(Image.fromarray(small[lab_].astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
            plain = (plain * smoothstep(0.3, 0.7, blur(keep, 2 * U))).astype(np.float32)
    if who.max() <= 0 and strands.max() > 0:
        plain = (plain * (1 - 0.90 * strands)).astype(np.float32)
    toned_ = np.clip(fig + ground, 0, 1)
    rough = ((1 - smoothstep(0.20, 0.70, sc.focus)) * (1 - 0.6 * smoothstep(0.012, 0.035, sc.texture)) * toned_
             * (1 - plain) * (1 - 0.90 * whole) * smoothstep(0.05, 0.14, T)).astype(np.float32)
    if who.max() <= 0 and strands.max() > 0:
        rough = (rough * (1 - 0.90 * strands)).astype(np.float32)
    if sc.accent.max() > 0:
        rough = (rough * (1 - small_face(sc))).astype(np.float32)
    if their_skin.max() > 0:
        plain = (plain * (1 - 0.90 * their_skin)).astype(np.float32)
        rough = (rough * (1 - 0.90 * their_skin)).astype(np.float32)
    plain = np.minimum(settle(plain, sc), np.clip(fig + ground, 0, 1)).astype(np.float32)
    rough = (settle(rough, sc) * (1 - smoothstep(0.5, 0.9, plain))).astype(np.float32)
    lay = np.clip(plain + rough, 0, 1)
    polish = (polish * (1 - strands)).astype(np.float32)
    PW = Pressure()
    Tw = blur(T, 4 * U) * (0.94 * plain + 0.55 * rough)
    for w_, Lr, spc, al in [(15, (90, 210), 10, 0.36), (11, (70, 160), 8, 0.40), (8, (45, 110), 6.5, 0.42), (8, (40, 100), 6.5, 0.42)]:
        need = (np.clip((Tw - CAP_W * blur(PW.array(), 0.5 * w_ * U)) / 0.30, 0, 1) * smoothstep(0.05, 0.30, lay)).astype(np.float32)
        side_of_lead(PW, need, r, HAND + 0.10 * float(r.normal()), spc * U, (Lr[0] * U * k, Lr[1] * U * k), w_ * U, al)
    pw = blur(PW.array(), 1.0 * U)
    rub = lerp(0.92, lerp(0.35, 0.55, plain), smoothstep(0.35, 0.85, sc.fade))
    wide_raw = (CAP_W * pw * (1 - rub) * lay).astype(np.float32)
    wide = CAP_W * blur(pw, 8 * U) * rub * lay
    reach_ = np.maximum(plain, smoothstep(0.15, 0.60, blur(plain, 3.5 * U)) * np.clip(fig + ground, 0, 1))
    Te = lerp(blur(T, 1.0 * U), Tw, plain)
    plain = reach_.astype(np.float32)
    wide = wide + 0.50 * plain * np.clip(Te * plain - wide - wide_raw, 0, 1)

    under_x = np.clip(fig * (1 - soft_in), 0, 1) if who.max() > 0 else tx
    under_k = (np.maximum(0.62 * fig * soft_in + 0.22 * under_x, 0.62 * fig * polish) + 0.35 * ground) * (1 - 0.85 * plain)
    under = under_k * np.clip(lerp(blur(T, 1.2 * U), blur(T, 0.5 * U), core), 0, 1) ** 1.15
    if curls is not None:
        under = lerp(under, 0.52 * blur(T, 3.0 * U), cw * (1 - 0.85 * plain))
    under = 1 - (1 - under) * (1 - np.clip(wide, 0, 0.9))
    target = np.clip(1 - (1 - T) / ((1 - under) * (1 - np.clip(wide_raw, 0, 0.9)) + 1e-3), 0, 1)
    sparse = np.clip(1 - 0.88 * plain - 0.50 * rough, 0.10, 1).astype(np.float32)

    PH, PB, PS = Pressure(), Pressure(), Pressure()

    def drawn():
        return 1 - (1 - CAP_H * PH.array()) * (1 - CAP_B * PB.array()) * (1 - CAP_S * PS.array())

    zone = lerp(0.5, strands, smoothstep(0.55, 0.90, sc.fade)).astype(np.float32) if strands.max() > 0 else None
    zone_in = blur(zone, 4 * U) if zone is not None else None

    def build(P, cap, lim, where, passes, area, scale=1.6, len_map=None, fk=1.0, stretch=1.0):
        for ang, fw, spacing, length, width, alpha in passes:
            cur = blur(drawn(), scale * U)
            deficit = (np.clip((np.minimum(target, lim) - cur) / (0.36 * cap), 0, 1) * where * sparse).astype(np.float32)
            hatch(P, deficit, r, ang, spacing * U, (length[0] * U * stretch, length[1] * U * stretch), width * U, alpha,
                  form=form_field, form_w=1.0, form_mask=np.clip(follow * fw * fk * (1 - force) + force, 0, 1), jitter=0.09, curve=0.05, area=area,
                  per=8, len_map=len_map, trim=0.12, zone=zone, zone_in=zone_in, curl=curls)

    a1 = HAND
    toned = np.clip(fig + ground, 0, 1)
    area_s = (toned > 0.4).astype(np.float32)
    area_t = (fig > 0.4).astype(np.float32)
    small_forms = (1 - 0.55 * core * smoothstep(1.0, 0.5, sc.near)).astype(np.float32)
    lmap = ((0.35 + 0.65 * grainy) * small_forms).astype(np.float32)
    form_field, force = sc.flow, np.zeros_like(who)
    if strands.max() > 0:
        c2, s2 = blur(combed * np.cos(2 * sc.flow), 30 * U), blur(combed * np.sin(2 * sc.flow), 30 * U)
        run = 0.5 * np.arctan2(s2, c2)
        if who.max() <= 0:
            c3, s3 = blur(combed * np.cos(2 * sc.flow), 120 * U), blur(combed * np.sin(2 * sc.flow), 120 * U)
            run = np.where(blur(combed, 30 * U) > 0.02, run, 0.5 * np.arctan2(s3, c3))
        across = run + 1.25
        skin = sc.smooth * (1 - strands)
        skin_by = (fig * skin * smoothstep(0.35, 0.75, blur(skin, 7 * U)) * smoothstep(0.02, 0.15, blur(strands, 30 * U))).astype(np.float32)
        if who.max() <= 0:
            skin_by = np.zeros_like(who)
        form_field = np.where(skin_by > 0.5, across, np.where(strands - combed > 0.4, run, sc.flow)).astype(np.float32)
        force = np.maximum(skin_by, strands)
        if who.max() <= 0:
            lmap = (np.maximum(lmap, (0.35 + 0.65 * strands) * small_forms) * (1 + 0.9 * strands)).astype(np.float32)
        else:
            lmap = (lmap * (1 + 0.9 * strands)).astype(np.float32)
        if curls is not None:
            form_field = np.where(curls > 0.5, curl_flow, form_field).astype(np.float32)
            lmap = lerp(lmap, 0.24, curls).astype(np.float32)
            lmap = lerp(lmap, np.minimum(lmap, 0.30), hull * (1 - curls)).astype(np.float32)

    build(PH, CAP_H, 0.30, toned, [(a1, 0.25, 2.9, (40, 110), 0.75, 0.30), (a1 + 0.30, 0.25, 2.7, (28, 80), 0.75, 0.32),
                                   (a1 - 0.22, 0.25, 2.4, (18, 55), 0.70, 0.36)], area_s,
          len_map=small_forms if curls is None else (small_forms * lerp(1.0, 0.30, curls)).astype(np.float32), stretch=k)
    build(PB, CAP_B, 0.74, sk, [(a1, 1.0, 2.5, (22, 55), 1.0, 0.26), (a1 + 0.35, 1.0, 2.3, (18, 45), 1.0, 0.29),
                                (a1 - 0.30, 1.0, 2.1, (14, 36), 0.95, 0.32), (a1 + 0.10, 1.0, 1.9, (10, 26), 0.95, 0.37),
                                (a1 - 0.15, 1.0, 1.7, (7, 18), 0.9, 0.44)], area_s, stretch=k)
    build(PB, CAP_B, 0.74, tx, [(a1, 1.0, 3.0, (60, 160), 1.15, 0.32), (a1, 1.0, 2.6, (45, 120), 1.1, 0.36),
                                (a1 + 0.3, 1.0, 2.3, (30, 90), 1.05, 0.42), (a1, 0.6, 2.1, (20, 60), 1.0, 0.46)],
          area_t, len_map=lmap, stretch=k)
    deep = (smoothstep(0.50, 0.66, target) * fig).astype(np.float32)
    if worn.max() > 0:
        deep = (deep * (1 - 0.85 * worn * smoothstep(0.86, 0.72, target))).astype(np.float32)
    build(PS, CAP_S, 1.0, deep, [(a1, 0.8, 3.0, (14, 40), 2.1, 0.40), (a1 + 0.40, 0.8, 2.6, (9, 26), 1.9, 0.46),
                                 (a1 - 0.25, 0.8, 2.2, (5, 15), 1.6, 0.54)], area_t, len_map=lmap, stretch=k)
    if sc.accent.max() > 0:
        sf_ = small_face(sc)
        if sf_.max() > 0:
            short = (smoothstep(0.08, 0.18, blur(np.minimum(target, 0.74) - drawn(), 3 * U))
                     * smoothstep(0.36, 0.46, blur(target, 5 * U)) * (1 - np.clip(1.5 * blur(sc.accent, 8 * U), 0, 1)))
            build(PB, CAP_B, 0.74, (tx * sf_ * short).astype(np.float32),
                  [(a1 + 0.15, 1.0, 1.8, (8, 22), 0.95, 0.40), (a1 - 0.20, 1.0, 1.6, (6, 16), 0.90, 0.44)], area_t, scale=1.2, stretch=k)
    build(PB, CAP_B, 1.0, toned * core, [(a1, 1.0, 1.5, (5, 12), 0.85, 0.36), (a1 + 0.45, 1.0, 1.4, (4, 10), 0.8, 0.40),
                                         (a1 - 0.35, 1.0, 1.3, (3, 8), 0.8, 0.46)], area_s, scale=0.7)
    build(PS, CAP_S, 1.0, deep * core, [(a1 + 0.2, 0.5, 1.5, (3, 9), 1.1, 0.50), (a1 - 0.4, 0.5, 1.3, (2, 6), 1.0, 0.56)],
          area_t, scale=0.6)
    if curls is not None:
        inner = (smoothstep(0.3, 0.7, blur(hull * (1 - curls), 1.5 * U)) * fig).astype(np.float32)
        if inner.max() > 0:
            for _ in range(2):
                build(PB, CAP_B, 1.0, inner, [(a1, 0.0, 1.6, (6, 14), 0.95, 0.40), (a1 + 0.45, 0.0, 1.4, (5, 11), 0.9, 0.44)], fig, scale=0.9)
                build(PS, CAP_S, 1.0, (inner * deep).astype(np.float32),
                      [(a1 + 0.2, 0.0, 1.8, (5, 13), 1.6, 0.50), (a1 - 0.4, 0.0, 1.5, (4, 10), 1.4, 0.56)], fig, scale=0.8)
    if sc.accent.max() > 0:
        acc = (np.clip(sc.accent * 1.4, 0, 1) * fig).astype(np.float32)
        build(PB, CAP_B, 1.0, acc, [(a1 + 0.2, 0.0, 1.1, (3, 7), 0.8, 0.52), (a1 - 0.5, 0.0, 1.0, (2, 6), 0.8, 0.56)], fig, scale=0.5)
        build(PS, CAP_S, 1.0, acc, [(a1, 0.0, 1.0, (1.5, 4), 0.9, 0.60), (a1 + 0.7, 0.0, 0.9, (1.5, 4), 0.9, 0.62)], fig, scale=0.4)

    grain = paper_grain(r)
    sh = CAP_H * blur(PH.array(), 0.35 * U) * (0.88 + 0.20 * grain)
    sb = CAP_B * blur(PB.array(), 0.45 * U) * lerp(0.74 + 0.50 * grain, 0.93 + 0.14 * grain, np.maximum(strands, 0.7 * np.maximum(skin_p, polish)))
    ps = blur(PS.array(), 0.60 * U)
    ss = CAP_S * ps * lerp(lerp(np.clip(0.42 + 1.05 * grain, 0, 1.2), 1.0, smoothstep(0.45, 0.95, ps)), 0.92 + 0.16 * grain, np.maximum(strands, 0.7 * polish))
    under_t = under * (0.88 + 0.24 * uni(znoise(25 * U, r)))
    tooth = lerp(0.45 + 1.1 * grain, 0.84 + 0.32 * grain, plain)
    tooth = lerp(tooth, 0.88 + 0.24 * grain, 0.85 * np.maximum(skin_p, polish))
    if curls is not None:
        tooth = lerp(tooth, 0.88 + 0.24 * grain, 0.85 * cw)
    side = np.clip(wide_raw * (0.50 + 1.0 * grain), 0, 1)
    G = 1 - (1 - sh) * (1 - np.clip(sb, 0, 1)) * (1 - np.clip(ss, 0, 1)) * (1 - under_t * tooth) * (1 - side)

    E = Pressure()
    lit = (soft * smoothstep(0.30, 0.12, T) * core).astype(np.float32)
    xs, ys = grid(r, 46 * U)
    for x, y in zip(xs.tolist(), ys.tolist()):
        if sample(lit, x, y) < 0.5:
            continue
        ang = fold(float(sample(sc.flow, x, y)), HAND) if sample(grainy, x, y) > 0.5 else HAND + r.normal(0, 0.3)
        Ln = r.uniform(18, 46) * U
        E.line([(x - np.cos(ang) * Ln / 2, y - np.sin(ang) * Ln / 2), (x + np.cos(ang) * Ln / 2, y + np.sin(ang) * Ln / 2)],
               0.5, r.uniform(7, 13) * U)
    e = blur(E.array(), 3.5 * U) * lit
    G = np.clip(G * (1 - 0.45 * e) * (1 - 0.85 * blur(hl, 0.7 * U)), 0, 1)

    if DEBUG is not None:
        DEBUG.update(T=T, G=G, hard=sh, medium=sb, soft=ss, under=under_t * tooth, target=target, strands=strands,
                     skin=skin_p, blended=softm, force=force, field=form_field, side=side, rough=rough, plain=plain,
                     lengths=lmap, sparse=sparse, their_skin=their_skin, worn=worn, polish=polish, curls=curls if curls is not None else np.zeros_like(who))
    if verbose:
        m = fig > 0.5
        d = (blur(G, 3 * U) - T)[m]
        pm = plain > 0.5
        dp = float((blur(G, 3 * U) - T)[pm].mean()) if pm.any() else 0.0
        print("  pencil: |drawn-aimed| %.3f (bias %+.3f; on the plain passages %+.3f, %.0f%% of the sheet)  hard %.0f%% medium %.0f%% soft %.0f%% of the sheet" % (
            float(np.abs(d).mean()), float(d.mean()), dp, 100 * float(pm.mean()), 100 * float((PH.array() > 0.1).mean()),
            100 * float((PB.array() > 0.1).mean()), 100 * float((PS.array() > 0.1).mean())))
    paper = np.array([0.958, 0.952, 0.932]) * (1 + 0.018 * (grain[..., None] - 0.5)) * (1 + 0.012 * znoise(120 * U, r)[..., None])
    graphite = np.array([0.150, 0.150, 0.170])
    return lerp(paper, graphite, np.clip(G * 0.97, 0, 0.95)[..., None])
