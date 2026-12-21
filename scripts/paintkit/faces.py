import numpy as np
from scipy import ndimage as ndi
from .core import C, znoise, uni, smoothstep, lerp, blur, small_features


def masked_blur(a, m, sig):
    if a.ndim == 3:
        return blur(a * m[..., None], sig) / (blur(m, sig)[..., None] + 1e-3)
    return blur(a * m, sig) / (blur(m, sig) + 1e-3)


BIG = 2.4


def small_face(sc):
    U = C.U
    if getattr(sc, "face", "auto") == "animal":
        return np.zeros((C.H, C.W), np.float32)
    face = blur(sc.accent, 60 * U)
    return (smoothstep(0.03, 0.15, face / (float(face.max()) + 1e-6)) * smoothstep(1.0, 0.5, sc.near)).astype(np.float32)


def own_reach(sc):
    U = C.U
    a = sc.accent
    lab, n = ndi.label(a > 0.5 * float(a.max()))
    if n == 0:
        return np.ones((C.H, C.W), np.float32)
    pts = np.array(ndi.center_of_mass(a, lab, range(1, n + 1)))
    wid = np.array([sl[1].stop - sl[1].start for sl in ndi.find_objects(lab)], np.float32)
    apart = []
    for i in range(n):
        d = 2.5 * float(wid[i])
        for j in range(n):
            dy, dx = np.abs(pts[i] - pts[j])
            if j != i and 0.6 < wid[i] / wid[j] < 1.7 and dy < 0.6 * dx and dx < 8 * wid[i]:
                d = min(d, float(np.hypot(dy, dx))) if d != 2.5 * float(wid[i]) else float(np.hypot(dy, dx))
        apart.append(d)
    if max(apart) >= 140 * U:
        return np.ones((C.H, C.W), np.float32)
    yy, xx = np.mgrid[0:C.H, 0:C.W].astype(np.float32)
    reach = np.zeros((C.H, C.W), np.float32)
    for (cy, cx), d in zip(pts, apart):
        k = d / (140 * U)
        reach = np.maximum(reach, smoothstep(165 * BIG * U * k, 120 * BIG * U * k, np.hypot(yy - cy, xx - cx)))
    return reach.astype(np.float32)


def large_face(sc):
    U = C.U
    if sc.accent.max() <= 0:
        return np.zeros((C.H, C.W), np.float32)
    face = blur(sc.accent, 60 * BIG * U)
    big = smoothstep(0.03, 0.15, face / (float(face.max()) + 1e-6)) * smoothstep(0.5, 1.0, sc.near)
    return (big * own_reach(sc)).astype(np.float32)


def smooth_skin(sc):
    U = C.U
    rgb_s = blur(sc.rgb, 6 * U)
    sat = (rgb_s.max(-1) - rgb_s.min(-1)) / np.maximum(rgb_s.max(-1), 1e-3)
    return (smoothstep(0.35, 0.70, blur(sc.smooth, 6 * U)) * smoothstep(0.10, 0.22, sat)).astype(np.float32)


def skin_by_tone(sc):
    U = C.U * BIG
    a = sc.accent
    if a.max() <= 0:
        return np.zeros((C.H, C.W), np.float32)
    lab, n = ndi.label(a > 0.5 * float(a.max()))
    hs = [sl[0].stop - sl[0].start for sl in ndi.find_objects(lab)]
    drop = 2.2 * float(np.median(hs)) if hs else 20 * U
    cheek = blur(ndi.shift(a, (drop, 0), order=1, mode="constant"), 0.6 * drop)
    T = 1 - sc.lum
    ref = blur(T * cheek, 60 * U) / np.maximum(blur(cheek, 60 * U), 1e-5)
    rgb_s = blur(sc.rgb, 6 * C.U)
    hue = (rgb_s - rgb_s.mean(-1, keepdims=True)) / np.maximum(rgb_s.max(-1, keepdims=True), 1e-3)
    ref_h = blur(hue * cheek[..., None], 60 * U) / np.maximum(blur(cheek, 60 * U), 1e-5)[..., None]
    same = smoothstep(0.12, 0.07, np.abs(hue - ref_h).max(-1))
    return (smoothstep(0.26, 0.13, np.abs(blur(T, 6 * C.U) - ref)) * same * large_face(sc)).astype(np.float32)


def like_the_cheeks(sc, smooth=True):
    U = C.U
    z = np.zeros((C.H, C.W), np.float32)
    a = sc.accent
    if a.max() <= 0:
        return z
    lab, n = ndi.label(a > 0.5 * float(a.max()))
    hs = [sl[0].stop - sl[0].start for sl in ndi.find_objects(lab)]
    drop = 2.2 * float(np.median(hs)) if hs else 20 * U * BIG
    cheek = blur(ndi.shift(a, (drop, 0), order=1, mode="constant"), 0.6 * drop)
    wsum = max(float(cheek.sum()), 1e-6)
    rgb_s = blur(sc.rgb, 6 * U)
    hue = (rgb_s - rgb_s.mean(-1, keepdims=True)) / np.maximum(rgb_s.max(-1, keepdims=True), 1e-3)
    ref_h = (hue * cheek[..., None]).sum((0, 1)) / wsum
    if float(np.abs(ref_h).max()) < 0.04:
        return z
    T = blur(1 - sc.lum, 6 * U)
    ref_t = float((T * cheek).sum() / wsum)
    same = smoothstep(0.12, 0.08, np.abs(hue - ref_h).max(-1)) * smoothstep(0.30, 0.18, np.abs(T - ref_t)) * sc.fg
    if smooth:
        from .values import of_its_side
        same = same * smoothstep(0.35, 0.65, blur(of_its_side(sc.smooth, sc), 3 * U))
    return same.astype(np.float32)


def body_skin(sc, face_skin, not_here=None):
    U = C.U
    z = np.zeros((C.H, C.W), np.float32)
    if sc.accent.max() <= 0 or face_skin.max() <= 0:
        return z
    same = like_the_cheeks(sc)
    if same.max() <= 0:
        return z
    if not_here is not None:
        same = same * (1 - not_here)
    q = 4
    cand = np.ascontiguousarray(same[::q, ::q] > 0.5)
    seed = cand & np.ascontiguousarray(face_skin[::q, ::q] > 0.5)
    if not seed.any():
        return z
    lab, n = ndi.label(cand)
    joined = np.isin(lab, np.unique(lab[seed]))
    from PIL import Image
    joined = np.asarray(Image.fromarray(joined.astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
    return (smoothstep(0.3, 0.7, blur(joined, 2 * U)) * same).astype(np.float32)


def worn_skin(sc):
    z = np.zeros((C.H, C.W), np.float32)
    who = person(sc)
    if who.max() <= 0:
        return z
    skin = who * skin_of_large_face(sc, who * sc.fg)
    if getattr(sc, "face", "auto") != "person":
        skin = skin * like_the_cheeks(sc, smooth=False)
    sel = skin > 0.5
    if not sel.any():
        return z
    share = float((small_features(-np.log(np.clip(sc.lum, 0.02, 1)), 13 * C.U)[sel] > 0.26).mean())
    sc.info["lined"] = round(share, 3)
    return (smoothstep(0.08, 0.16, share) * skin).astype(np.float32)


def skin_of_large_face(sc, region):
    U = C.U
    kind = getattr(sc, "face", "auto")
    if kind == "animal":
        return np.zeros((C.H, C.W), np.float32)
    like = smooth_skin(sc)
    if kind == "person":
        like = skin_by_tone(sc)
    elif float((like * region).sum() / (region.sum() + 1e-6)) < 0.25:
        return np.zeros((C.H, C.W), np.float32)
    m = np.maximum(smoothstep(0.20, 0.45, blur(like, 20 * U)), np.clip(1.5 * blur(sc.accent, 10 * U), 0, 1))
    q = 4
    filled = ndi.binary_fill_holes(np.ascontiguousarray(m[::q, ::q] > 0.5)).astype(np.float32)
    filled = np.repeat(np.repeat(filled, q, 0), q, 1)[:m.shape[0], :m.shape[1]]
    if filled.shape != m.shape:
        filled = np.pad(filled, ((0, m.shape[0] - filled.shape[0]), (0, m.shape[1] - filled.shape[1])), mode="edge")
    return np.maximum(m, blur(filled, 3 * U)).astype(np.float32)


def person(sc):
    big = large_face(sc)
    if big.max() <= 0 or skin_of_large_face(sc, big * sc.fg).max() <= 0:
        return np.zeros((C.H, C.W), np.float32)
    return big


def skin_mask(s, area, fig):
    U = C.U
    return smoothstep(1.7, 1.2, masked_blur(s, area, 12 * U)) * smoothstep(0.55, 0.95, blur(fig, 2.5 * U))


def skin_washes(s, area, sel, r, scale=1.0, cuts=(52, 82), wander=None):
    U = C.U * scale
    s_f = masked_blur(s, area, 3.2 * U)
    v = s_f[sel]
    ts = [float(q) for q in np.percentile(v, list(cuts))]
    band = max(ts[-1] - ts[0], 0.04) if len(ts) == 2 else max(float(np.mean(np.diff(ts))) * 2, 0.04)
    edges = [-1e9] + ts + [1e9]
    levels = [float(v[(v >= a) & (v < b)].mean()) if ((v >= a) & (v < b)).any() else float(a if a > -1e8 else b)
              for a, b in zip(edges[:-1], edges[1:])]
    if wander is None:
        s_w = s_f + band * (0.10 * znoise(30 * U, r) + 0.03 * znoise(9 * U, r))
        e = band * 0.30 * (0.5 + uni(znoise(45 * U, r))) * (1.0 if len(ts) == 2 else 0.55)
        tone = levels[0] + sum((levels[k + 1] - levels[k]) * smoothstep(t - e, t + e, s_w) for k, t in enumerate(ts))
        return tone, tuple(levels)
    tone = np.full(s_f.shape, levels[0], np.float32)
    for k, t in enumerate(ts):
        s_w = s_f + band * wander * (znoise(38 * U, r) + 0.45 * znoise(13 * U, r))
        e = band * (0.10 + 0.55 * uni(znoise(50 * U, r)))
        tone = tone + (levels[k + 1] - levels[k]) * smoothstep(t - e, t + e, s_w)
    return tone, tuple(levels)


def lights_left(s_d, L0, sc, upto=None, L1=None, scale=1.0):
    U = C.U * scale
    hi = L0 + 0.25 if upto is None else upto
    left = (smoothstep(0.27, 0.42, small_features(float(s_d.max()) - s_d, 22 * U)) * smoothstep(hi, hi - 0.15, s_d)
            * (1 - np.clip(1.5 * blur(sc.accent, 4 * U), 0, 1)) * (1 - np.clip(5.0 * blur(sc.accent, 12 * U), 0, 1)))
    rgb_s = blur(sc.rgb, 1.0 * C.U)
    left = left * smoothstep(0.30, 0.18, (rgb_s.max(-1) - rgb_s.min(-1)) / np.maximum(rgb_s.max(-1), 1e-3))
    if L1 is None:
        return left
    lab, n = ndi.label(left > 0.3)
    keep = np.zeros(n + 1, bool)
    pad, wide, near = int(6 * U) + 1, max(2, int(5 * U)), max(1, int(U))
    for i, sl in enumerate(ndi.find_objects(lab)):
        win = (slice(max(0, sl[0].start - pad), sl[0].stop + pad), slice(max(0, sl[1].start - pad), sl[1].stop + pad))
        m = lab[win] == i + 1
        ring = ndi.binary_dilation(m, iterations=wide) & ~ndi.binary_dilation(m, iterations=near)
        keep[i + 1] = bool(ring.any()) and float(s_d[win][ring].mean()) > 0.9 * L1
    return left * keep[lab]


def touches(s_d, sel, tone, levels, r, scale=1.0):
    U = C.U * scale
    L0, L1, L2 = levels
    local = small_features(s_d, 13 * U)
    shift = max(0.0, float(np.percentile(local[sel], 82)) - 0.26) if sel.any() else 0.0
    dab = ndi.gaussian_filter(smoothstep(0.20 + shift, 0.32 + shift, local + 0.03 * znoise(6 * U, r)), 0.7 * C.U)
    dk = sel & (local > 0.32 + shift)
    dark = float(np.percentile(s_d[dk], 80)) if dk.sum() > 20 else L2 * 1.8
    deep = smoothstep(0.35, 0.60, blur(local, 1.5 * U) / max(dark - L1, 0.2))
    return dab, lerp(L2 + 0.30 * (dark - L2), dark, deep), dark
