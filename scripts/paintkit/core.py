import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.special import erf

Image.MAX_IMAGE_PIXELS = None


class _Canvas:
    OW = OH = 1200
    SS = 2
    W = H = 2400
    U = 2.4


C = _Canvas()
LUMA = np.array([0.30, 0.59, 0.11], np.float32)


def set_canvas(out_w, out_h, ss=2, mark=1.0):
    C.OW, C.OH, C.SS = int(out_w), int(out_h), int(ss)
    C.W, C.H = C.OW * C.SS, C.OH * C.SS
    C.U = max(C.W, C.H) / 1000.0 * float(mark)
    C.SHEET = max(C.W, C.H) / 1000.0
    return C


def rng(seed):
    return np.random.default_rng(seed)


def znoise(sigma, r, shape=None):
    h, w = shape or (C.H, C.W)
    if sigma <= 3:
        a = r.standard_normal((h, w)).astype(np.float32)
        if sigma > 0:
            a = ndi.gaussian_filter(a, sigma, mode="wrap")
    else:
        f = sigma / 2.0
        nh, nw = int(np.ceil(h / f)) + 4, int(np.ceil(w / f)) + 4
        a = ndi.gaussian_filter(r.standard_normal((nh, nw)).astype(np.float32), 2.0, mode="wrap")
        a = np.asarray(Image.fromarray(a).resize((int(nw * f) + 1, int(nh * f) + 1), Image.BICUBIC))[:h, :w]
    a = a - a.mean()
    return (a / (a.std() + 1e-9)).astype(np.float32)


def fbm(sigmas, weights, r, shape=None):
    a = sum(w * znoise(s, r, shape) for s, w in zip(sigmas, weights))
    a = a - a.mean()
    return (a / (a.std() + 1e-9)).astype(np.float32)


def uni(z):
    return (0.5 * (1.0 + erf(z / 1.41421356))).astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def blur(a, sigma):
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma) for i in range(a.shape[2])], -1)
    if sigma <= 0:
        return a.astype(np.float32)
    if sigma > 6:
        f = int(sigma // 3)
        h, w = a.shape
        small = np.asarray(Image.fromarray(a.astype(np.float32)).resize((max(1, w // f), max(1, h // f)), Image.BOX))
        small = ndi.gaussian_filter(small, sigma / f)
        return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).astype(np.float32)
    return ndi.gaussian_filter(a.astype(np.float32), sigma)


def luma(rgb):
    return (rgb @ LUMA).astype(np.float32)


def saturate(rgb, k):
    l = luma(rgb)[..., None]
    return np.clip(l + (rgb - l) * k, 0, 1)


def to_img(rgb):
    return Image.fromarray((np.clip(np.nan_to_num(rgb), 0, 1) * 255 + 0.5).astype(np.uint8))


def save(rgb, path):
    im = to_img(rgb).resize((C.OW, C.OH), Image.LANCZOS)
    im.save(path)
    return im


def grid(r, cell):
    nx, ny = int(C.W / cell) + 1, int(C.H / cell) + 1
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    xs = (gx.ravel() + r.uniform(0, 1, nx * ny)) * cell
    ys = (gy.ravel() + r.uniform(0, 1, nx * ny)) * cell
    keep = (xs < C.W) & (ys < C.H)
    order = r.permutation(int(keep.sum()))
    return xs[keep][order], ys[keep][order]


class Pressure:

    def __init__(self):
        self.im = Image.new("RGB", (C.W, C.H), (255, 255, 255))
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def line(self, pts, alpha, width):
        a = int(max(0, min(255, round(alpha * 255))))
        if a > 0:
            self.d.line(pts, fill=(0, 0, 0, a), width=max(1, int(round(width))), joint="curve")

    def dot(self, x, y, rad, alpha):
        a = int(max(0, min(255, round(alpha * 255))))
        self.d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(0, 0, 0, a))

    def array(self):
        return 1.0 - np.asarray(self.im)[..., 0].astype(np.float32) / 255.0


def sample(a, x, y):
    h, w = a.shape[:2]
    xi = np.clip(np.asarray(x).astype(int), 0, w - 1)
    yi = np.clip(np.asarray(y).astype(int), 0, h - 1)
    return a[yi, xi]


def spot_stroke(xs, ys):
    x, y = xs.astype(np.float64), ys.astype(np.float64)
    cx, cy = float(x.mean()), float(y.mean())
    if x.size < 6:
        return [(cx, cy)] * 3, 1.0, 1.0
    w, v = np.linalg.eigh(np.cov(np.stack([x - cx, y - cy])))
    ux, uy = float(v[0, 1]), float(v[1, 1])
    t = (x - cx) * ux + (y - cy) * uy
    lo, hi = np.percentile(t, [10, 90])
    a, b, m = t <= lo, t >= hi, np.abs(t - 0.5 * (lo + hi)) <= 0.15 * (hi - lo) + 0.5
    pm = (float(x[m].mean()), float(y[m].mean())) if m.any() else (cx, cy)
    length = float(t.max() - t.min()) + 1.0
    return [(float(x[a].mean()), float(y[a].mean())), pm, (float(x[b].mean()), float(y[b].mean()))], length, x.size / length


def small_features(a, size, bright=True):
    f = max(1, int(size // 8))
    small = np.ascontiguousarray(a[::f, ::f], np.float32)
    n = max(3, int(round(size / f)) | 1)
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    fp = (xx ** 2 + yy ** 2) <= (n // 2) ** 2
    morphed = ndi.grey_opening(small, footprint=fp) if bright else ndi.grey_closing(small, footprint=fp)
    morphed = np.asarray(Image.fromarray(morphed).resize((a.shape[1], a.shape[0]), Image.BILINEAR))
    morphed = ndi.gaussian_filter(morphed, max(0.5, 0.5 * f))
    return np.clip(a - morphed, 0, None) if bright else np.clip(morphed - a, 0, None)


def brush_streaks(r, ang, across, along):
    f = max(1, int(across // 2))
    h, w = C.H // f + 2, C.W // f + 2
    d = int(np.hypot(h, w)) + 8
    n = ndi.gaussian_filter(r.standard_normal((d, d)).astype(np.float32), (across / f, along / f), mode="wrap")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c, s_ = float(np.cos(ang)), float(np.sin(ang))
    u = (xx - w / 2) * c + (yy - h / 2) * s_ + d / 2
    v = -(xx - w / 2) * s_ + (yy - h / 2) * c + d / 2
    a = ndi.map_coordinates(n, [v, u], order=1, mode="wrap")
    a = np.asarray(Image.fromarray(a).resize((C.W, C.H), Image.BICUBIC))
    a = a - a.mean()
    return (a / (a.std() + 1e-9)).astype(np.float32)


def fold(target, base):
    return base + np.arctan2(np.sin(2 * (target - base)), np.cos(2 * (target - base))) / 2


def paper_grain(r, fine=(0.55, 1.1, 2.2), weights=(1.0, 0.6, 0.25)):
    return uni(fbm([f * C.U for f in fine], list(weights), r))
