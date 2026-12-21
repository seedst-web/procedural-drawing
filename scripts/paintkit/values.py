import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from .core import C, smoothstep, lerp, blur, uni, znoise


def key(L, where, lo_pct=3.0, mid=0.40, own=None, lift=True):
    v = L[where]
    lo, hi = np.percentile(v, lo_pct), np.percentile(v, 99.5)
    hi = max(hi, lo + 0.30)
    t = np.clip((hi - L) / (hi - lo), 0, 1)
    med = float(np.median(t[where]))
    g = float(np.clip(np.log(mid) / np.log(max(med, 1e-3)), 0.55, 1.0)) if med < mid else 1.0
    if not lift:
        return np.clip((hi - L) / max(hi, 0.30), 0, 1)
    if own is not None and g < 0.72:
        k = float(smoothstep(0.72, 0.62, g))
        return t ** lerp(g, 1.0, np.clip(own, 0, 1) * k)
    return t ** g


def of_its_side(a, sc, dist=(9, 18), rounds=1, onward=None, allow=None):
    U = C.U
    col = blur(sc.rgb, 1.2 * U)
    out = np.asarray(a, np.float32).copy()
    H, W = out.shape
    for n in range(rounds):
        src = out.copy()
        for d in dist:
            for k in range(8):
                dy, dx = int(round(d * U * np.sin(k * np.pi / 4))), int(round(d * U * np.cos(k * np.pi / 4)))
                t = (slice(max(0, -dy), H - max(0, dy)), slice(max(0, -dx), W - max(0, dx)))
                f = (slice(max(0, dy), H - max(0, -dy)), slice(max(0, dx), W - max(0, -dx)))
                like = smoothstep(0.09, 0.045, np.abs(col[t] - col[f]).max(-1))
                if n and onward is not None:
                    like = like * onward[t]
                if allow is not None:
                    like = like * allow[t]
                out[t] = np.maximum(out[t], src[f] * like)
    return out


def settle(a, sc, dists=(4, 8, 12)):
    U = C.U
    col = blur(sc.rgb, 1.2 * U)
    out = np.asarray(a, np.float32).copy()
    H, W = out.shape
    for d in dists:
        num, den = out.copy(), np.ones_like(out)
        for k in range(8):
            dy, dx = int(round(d * U * np.sin(k * np.pi / 4))), int(round(d * U * np.cos(k * np.pi / 4)))
            t = (slice(max(0, -dy), H - max(0, dy)), slice(max(0, -dx), W - max(0, dx)))
            f = (slice(max(0, dy), H - max(0, -dy)), slice(max(0, dx), W - max(0, -dx)))
            like = smoothstep(0.09, 0.045, np.abs(col[t] - col[f]).max(-1))
            num[t] += out[f] * like
            den[t] += like
        out = num / den
    return out.astype(np.float32)


def calm_close_by(sc):
    U = C.U
    sm = blur(sc.rgb, 1.5 * U)
    return smoothstep(0.075, 0.035, blur(np.abs(sm - blur(sm, 2.5 * U)).sum(-1), 1.5 * U)).astype(np.float32)


def plain_to_its_edges(sc, allow=None, broad=6000, tone=None):
    U = C.U
    flat = sc.flat
    onward = calm_close_by(sc) * smoothstep(0.80, 0.98, sc.fade)

    def carried(seed):
        g = of_its_side(seed, sc, rounds=4, onward=onward, allow=allow)
        if tone is not None:
            near = blur(tone * g, 4 * U) / np.maximum(blur(g, 4 * U), 1e-3)
            own = smoothstep(0.16, 0.08, np.abs(blur(tone, 0.6 * U) - near))
            g = np.maximum(g, smoothstep(0.10, 0.45, blur(g, 2.5 * U)) * own)
        return g

    q = 4
    lab, n = ndi.label(np.ascontiguousarray(flat[::q, ::q] > 0.4))
    z = np.zeros_like(flat)
    if not n:
        return z
    small = np.concatenate([[False], ndi.sum(np.ones_like(lab, np.float32), lab, np.arange(1, n + 1)) * q * q < broad * C.SHEET * C.SHEET])
    if small.all():
        return z
    keep = 1 - np.asarray(Image.fromarray(small[lab].astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
    return carried(flat * smoothstep(0.3, 0.7, blur(keep, 2 * U))).astype(np.float32)


def nearest_edge(sc):
    U = C.U
    fig = sc.fg
    f = max(1, int(round(2 * U)))
    inner = blur(sc.lum * fig, 5 * U) / (blur(fig, 5 * U) + 1e-3)
    m = fig[::f, ::f] > 0.5
    if not m.any():
        return sc.lum, np.zeros_like(sc.lum)
    dist, idx = ndi.distance_transform_edt(~m, return_indices=True)
    el = inner[::f, ::f][idx[0], idx[1]].astype(np.float32)
    size = (fig.shape[1], fig.shape[0])
    el = np.asarray(Image.fromarray(el).resize(size, Image.BILINEAR))
    dist = np.asarray(Image.fromarray((dist * f).astype(np.float32)).resize(size, Image.BILINEAR))
    return blur(el, 10 * U), dist


def counterchange(sc, r, reach=30, lo=0.06, hi=0.62):
    U = C.U
    edge_l, dist = nearest_edge(sc)
    patch = 0.45 + 0.55 * smoothstep(0.30, 0.70, uni(znoise(120 * U, r)))
    shape = smoothstep(2.2 * reach * U, 0.0, dist + 8 * U * znoise(50 * U, r)) * patch * sc.fade
    tone = np.clip(0.10 + 0.95 * (edge_l - 0.35), lo, hi)
    return (tone * shape * (0.8 + 0.3 * uni(znoise(60 * U, r)))).astype(np.float32), shape.astype(np.float32)


def part_from_grain(T, sc, where, amount=0.55):
    U = C.U
    grained = blur(smoothstep(0.50, 0.75, sc.coh), 1.5 * U)
    beside = smoothstep(0.05, 0.28, blur(grained * smoothstep(0.55, 0.75, T), 36 * U))
    dark_g = grained * smoothstep(0.55, 0.75, T)
    T_g = blur(dark_g * T, 36 * U) / (blur(dark_g, 36 * U) + 1e-3)
    alike = smoothstep(0.20, 0.07, np.abs(T_g - T))
    of_skin = smoothstep(0.06, 0.25, blur(sc.smooth * smoothstep(0.50, 0.38, T), 30 * U))
    hold = sc.smooth * (1 - grained) * beside * alike * of_skin * smoothstep(0.50, 0.70, T) * where
    hold = blur(hold, 8 * U)
    return lerp(T, 0.48 + (1 - amount) * (T - 0.48), hold).astype(np.float32)


def strands_of(sc, T):
    U = C.U
    z = np.zeros((C.H, C.W), np.float32)
    if sc.near < 0.5 or sc.accent.max() <= 0:
        return z, z
    fig = sc.fg
    co = blur(smoothstep(0.40, 0.65, sc.coh), 1.5 * U)
    tex = smoothstep(0.3, 0.7, blur(1 - sc.smooth, 2 * U))
    raw = co * tex * fig
    core = smoothstep(0.40, 0.60, blur(raw, 10 * U))
    if core.max() <= 0:
        return z, z
    combed = (raw * smoothstep(0.02, 0.20, blur(core, 8 * U))).astype(np.float32)
    q = 4
    cl = ndi.grey_closing(np.ascontiguousarray(combed[::q, ::q]), size=max(3, int(40 * U * sc.reach / q)) | 1)
    cl = np.asarray(Image.fromarray(cl).resize((C.W, C.H), Image.BILINEAR))
    mass = np.maximum(combed, blur(cl, 2 * U) * fig)
    seed = np.ascontiguousarray(combed[::q, ::q] > 0.5)
    some_way = smoothstep(0.26, 0.32, blur(sc.coh, 16 * U))
    cand = np.ascontiguousarray((tex * smoothstep(0.45, 0.65, blur(tex, 10 * U)) * some_way * fig)[::q, ::q] > 0.5) | seed
    if seed.any():
        grown = ndi.binary_dilation(seed, mask=cand, iterations=max(1, int(300 * U * sc.reach / q)))
        grown = np.asarray(Image.fromarray(grown.astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
        mass = np.maximum(mass, blur(grown, 2 * U) * tex * fig)
    w = combed * core

    def tone_of(sig):
        return blur(T * w, sig) / np.maximum(blur(w, sig), 1e-4)
    Tc = lerp(tone_of(60 * U), tone_of(14 * U), smoothstep(0.02, 0.10, blur(w, 14 * U)))
    rgb_s = blur(sc.rgb, 6 * U)
    hue = smoothstep(0.10, 0.22, (rgb_s.max(-1) - rgb_s.min(-1)) / np.maximum(rgb_s.max(-1), 1e-3))
    lighter = Tc - blur(T, 1.0 * U)
    alike = lerp(smoothstep(0.42, 0.26, lighter), smoothstep(0.24, 0.12, lighter), hue)
    seed = np.ascontiguousarray(mass[::q, ::q] > 0.5)
    if seed.any():
        same = np.ascontiguousarray((alike * fig * some_way * smoothstep(0.35, 0.50, blur(T, 1.0 * U)))[::q, ::q] > 0.5) | seed
        grown = ndi.binary_dilation(seed, mask=same, iterations=max(1, int(150 * U * sc.reach / q)))
        grown = np.asarray(Image.fromarray(grown.astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
        mass = np.maximum(mass, blur(grown, 2 * U) * alike * fig)
    m_ = np.ascontiguousarray(mass[::q, ::q] > 0.5)
    lab_, n_ = ndi.label(ndi.binary_fill_holes(m_) & ~m_)
    if n_:
        small = np.concatenate([[False], ndi.sum(np.ones_like(lab_, np.float32), lab_, np.arange(1, n_ + 1)) * q * q < 3000 * U * U])
        fill = np.asarray(Image.fromarray(small[lab_].astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
        mass = np.maximum(mass, blur(fill, 2 * U) * fig)
    inside = smoothstep(0.75, 0.95, blur(mass, 5 * U))
    strands = smoothstep(0.35, 0.65, mass * np.maximum(alike, inside))
    from .faces import small_face
    face = small_face(sc)
    if face.max() > 0:
        dark = smoothstep(0.45, 0.60, blur(T, 8 * U)) * smoothstep(0.42, 0.56, blur(T, 1.0 * U))
        strands = strands * lerp(1.0, dark, face)
        lab, n = ndi.label(np.ascontiguousarray(strands[::q, ::q] > 0.5))
        if n:
            idx = np.arange(1, n + 1)
            area = ndi.sum(np.ones_like(lab, np.float32), lab, idx) * q * q
            in_face = ndi.mean(np.ascontiguousarray(face[::q, ::q]), lab, idx)
            drop = np.concatenate([[False], (area < 2000 * U * U) & (in_face > 0.5)])
            if drop.any():
                keep = np.asarray(Image.fromarray((~drop[lab]).astype(np.float32)).resize((C.W, C.H), Image.BILINEAR))
                strands = strands * smoothstep(0.4, 0.6, blur(keep, 1.0 * U))
    strands = (strands * (1 - np.clip(1.5 * blur(sc.accent, 6 * U), 0, 1))).astype(np.float32)
    return strands, np.minimum(combed, strands)
