import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.special import erf

OUT = 1200
SS = 2
S = OUT * SS
U = S / 1000.0


def rng(seed):
    return np.random.default_rng(seed)


def znoise(sigma, r, size=None):
    size = size or S
    if sigma <= 3:
        a = r.standard_normal((size, size)).astype(np.float32)
        if sigma > 0:
            a = ndi.gaussian_filter(a, sigma, mode="wrap")
    else:
        f = sigma / 2.0
        n = int(np.ceil(size / f)) + 4
        a = r.standard_normal((n, n)).astype(np.float32)
        a = ndi.gaussian_filter(a, 2.0, mode="wrap")
        m = int(n * f) + 1
        a = np.asarray(Image.fromarray(a).resize((m, m), Image.BICUBIC))[:size, :size]
    a = a - a.mean()
    return (a / (a.std() + 1e-9)).astype(np.float32)


def fbm(sigmas, weights, r, size=None):
    a = sum(w * znoise(s, r, size) for s, w in zip(sigmas, weights))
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
    if sigma > 6:
        f = int(sigma // 3)
        h, w = a.shape
        small = np.asarray(Image.fromarray(a.astype(np.float32)).resize((w // f, h // f), Image.BOX))
        small = ndi.gaussian_filter(small, sigma / f)
        return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC)).astype(np.float32)
    return ndi.gaussian_filter(a.astype(np.float32), sigma)


def to_img(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))


def save(rgb, path):
    im = to_img(rgb)
    im = im.resize((OUT, OUT), Image.LANCZOS)
    im.save(path)
    return im


class Pressure:

    def __init__(self, size=None):
        size = size or S
        self.im = Image.new("RGB", (size, size), (255, 255, 255))
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def line(self, pts, alpha, width):
        a = int(max(0, min(255, round(alpha * 255))))
        if a <= 0:
            return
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
