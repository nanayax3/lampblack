"""
veg — brushes out of the vegetable drawer, for a sumi.Sheet.

A vegetable print is a relief print: what stands proud and wet touches the
paper, what's hollow doesn't. So every vegetable here is a small function that
returns its FILM (0..1, how much ink that bit of surface hands over) in its own
coordinates, and press() puts it on the sheet with an uneven hand. After that
the water does what it likes: call sheet.flow().

  leek_end      cut across: sheaths inside sheaths, with slits where they part
  leek_green    dragged along a path: parallel veins, a strap that runs dry
  cabbage_leaf  Chinese cabbage, underside inked: the veins stand proud, so
                they print darkest, and the blade only catches here and there
  carrot        peeled, so it has FACETS, not a round edge; core and rays.
                Pressed with tint="carrot" by default, its own juice
  celeriac      half of one, flat side down: pale flesh, a hollow, knobbly skin
  parsley       a sprig, three by three by three

    import sumi, veg
    s = sumi.Sheet(1600, 1100, seed=1)
    veg.press(s, veg.leek_end(seed=2), x=400, y=800, size=120, ink=0.8)
    veg.drag(s, [(200, 900), (210, 600), (260, 400)], width=26)
    s.flow(12); img = s.render(stick="pine")
"""

import numpy as np
from PIL import Image, ImageDraw

import lampblack as lb
import noise
import sumi

sumi.TINTS.setdefault("carrot", (np.array([0.06, 0.95, 2.30], np.float32), 0.25))

N = 900                                   # films are drawn N x N, then scaled


def _local():
    g = (np.arange(N, dtype=np.float32) + 0.5) / N * 2 - 1
    return np.meshgrid(g, g)              # x right, y DOWN, both -1..1


def _soft(d, w):
    """1 where d > 0, feathered over w."""
    return np.clip(d / w + 0.5, 0, 1)


def _ring_noise(a, seed, terms=4):
    """A closed wobble round a circle, about -1..1."""
    r = np.random.default_rng(seed)
    out = np.zeros_like(a)
    for k in range(1, terms + 1):
        out += np.sin(k * a + r.uniform(0, 6.28)) * r.uniform(0.4, 1) / k
    return out / 1.5


def _warts(a, seed, count):
    """A lumpy closed edge with about `count` lumps round it, -1..1."""
    rr = count * 10 / 6.283
    f = noise.fbm(np.cos(a) * rr + 500, np.sin(a) * rr + 500, 10.0, seed, octaves=2)
    return np.clip((f - f.mean()) / (2 * f.std() + 1e-6), -1, 1)


def leek_end(sheaths=13, oval=0.9, seed=0):
    X, Y = _local()
    r = np.random.default_rng(seed)
    a = np.arctan2(Y / oval, X)
    rad = np.hypot(X, Y / oval)
    film = np.zeros_like(X)
    edges = np.linspace(0.93, 0.10, sheaths) + r.normal(0, 0.006, sheaths)
    for i, e in enumerate(edges):
        inner = edges[i + 1] if i + 1 < sheaths else 0.0
        # neighbours share most of their wobble, or they'd cross
        bo = e * (1 + 0.035 * _ring_noise(a, seed + 7) + 0.010 * _ring_noise(a, seed + 100 + i))
        bi = inner * (1 + 0.035 * _ring_noise(a, seed + 7) + 0.010 * _ring_noise(a, seed + 101 + i))
        # the slit between two sheaths: a hairline that opens into a crescent on one side
        open_at = r.uniform(0, 6.28)
        slit = 0.007 + r.uniform(0.0, 0.032) * np.clip(np.cos(a - open_at), 0, 1) ** 3
        band = _soft(bo - rad, 0.008) * _soft(rad - bi - slit, 0.008)
        # each sheath has two skins, and the skins hold more ink than the pith
        mid = np.clip((rad - bi) / np.maximum(bo - bi, 1e-3), 0, 1)
        film = np.maximum(film, band * (0.55 + 0.45 * np.abs(mid * 2 - 1) ** 2))
    heart = np.hypot(X / 0.055, Y / 0.022)
    return film * _soft(heart - 1, 0.3)


def carrot(facets=9, core=0.40, seed=0):
    X, Y = _local()
    r = np.random.default_rng(seed)
    a, rad = np.arctan2(Y, X), np.hypot(X, Y)
    # a peeler takes flats: the edge is the nearest of a ring of straight cuts
    th = np.arange(facets) * 2 * np.pi / facets + r.uniform(-0.16, 0.16, facets)
    cut = r.uniform(0.82, 0.90, facets)
    edge = np.min([c - (X * np.cos(t) + Y * np.sin(t)) for t, c in zip(th, cut)], axis=0)
    body = _soft(edge, 0.012)
    c = core * (1 + 0.10 * _ring_noise(a, seed + 3))
    rays = noise.fbm(a * 260, rad * 60, 9, seed + 5)
    rays = (rays - rays.min()) / (np.ptp(rays) + 1e-6)
    inside = _soft(c - rad, 0.03)
    film = 0.80 - 0.10 * inside + 0.35 * (rays - 0.5) * (0.4 + inside)
    film -= 0.34 * np.exp(-((rad - c) / 0.014) ** 2)         # the cambium prints pale
    return np.clip(film, 0, 1) * body


def celeriac(seed=0, height=0.62):
    """Half, flat side down at y = +0.55."""
    X, Y = _local()
    y0 = 0.55
    a = np.arctan2(y0 - Y, X)
    R = np.hypot(X, (y0 - Y) / height)
    edge = 0.86 * (1 + 0.07 * _ring_noise(a, seed, 6) + 0.055 * _warts(a, seed + 1, 34))
    body = _soft(edge - R, 0.012) * _soft(y0 - Y, 0.01)
    skin = np.exp(-np.clip(edge - R, 0, None) / 0.030)
    grain = noise.fbm(X * 450, Y * 450, 46, seed + 2)
    lumps = noise.fbm(X * 450, Y * 450, 12, seed + 4)
    film = 0.36 + 0.5 * (grain - grain.mean()) + 0.35 * (lumps - lumps.mean()) + 0.65 * skin
    hx, hy = X - 0.10, Y - (y0 - 0.30)
    hollow = np.hypot(hx / 0.22, hy / 0.085) + 0.25 * _ring_noise(np.arctan2(hy, hx), seed + 8)
    return np.clip(film * (1 - 0.75 * _soft(1 - hollow, 0.25)), 0, 1) * body


def _line(d, pts, w0, w1, fill=255):
    """A tapering line as overlapping discs, on a PIL draw at N x N."""
    pts = np.asarray(pts, np.float32)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] * N / 2 / 1.5))
    u = np.linspace(0, s[-1], n)
    for x, y, t in zip(np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1]), u / max(s[-1], 1e-6)):
        r = (w0 + (w1 - w0) * t) * N / 2
        px, py = (x + 1) * N / 2, (y + 1) * N / 2
        d.ellipse([px - r, py - r, px + r, py + r], fill=fill)


def _curve(p, ang, length, bend, n=14):
    """Walk from p; ang 0 is right, pi/2 is UP. bend is the total turn."""
    out = [p]
    for i in range(n):
        ang += bend / n
        p = (p[0] + np.cos(ang) * length / n, p[1] - np.sin(ang) * length / n)
        out.append(p)
    return out, ang


def cabbage_leaf(seed=0, ribs=8, blade=0.22):
    """Stalk down at (0, 0.95), tip up."""
    r = np.random.default_rng(seed)
    X, Y = _local()
    im = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(im)
    mid, _ = _curve((0.0, 0.95), np.pi / 2 + r.uniform(-.08, .08), 1.72, r.uniform(-.25, .25), 40)
    _line(d, mid, 0.075, 0.006)

    def vein(p, ang, length, w, depth, side):
        pts, _ = _curve(p, ang, length, side * r.uniform(0.25, 0.6))
        _line(d, pts, w, w * 0.3)
        if depth == 0:
            return
        for k in range(r.integers(2, 5)):
            t = r.uniform(0.25, 0.92)
            i = int(t * 14)
            s2 = 1 if r.random() < 0.5 else -1
            vein(pts[i], ang + side * 0.3 * t + s2 * r.uniform(0.45, 0.85),
                 length * (1 - 0.5 * t) * r.uniform(0.35, 0.55), w * 0.5, depth - 1, s2)

    for k in range(ribs):
        t = 0.30 + 0.62 * k / ribs
        for side in (-1, 1):
            tt = np.clip(t + r.uniform(-0.03, 0.03), 0.2, 0.95)
            p = mid[int(tt * 40)]
            spread = r.uniform(0.75, 1.0) * (1 - 0.35 * tt)
            vein(p, np.pi / 2 - side * spread, 0.95 * np.sin(np.pi * min(0.95, tt * 0.9 + 0.06)) ** 0.8
                 * r.uniform(0.8, 1.05), 0.020 * (1.15 - 0.6 * tt), 2, side)
    veins = np.asarray(im, np.float32) / 255
    veins = lb.blur(veins[..., None], 1)[..., 0]
    a = np.arctan2(0.12 - Y, X)
    R = np.hypot(X / (0.74 - 0.22 * Y), (Y + 0.10) / 0.76)   # widest above the middle
    frill = 0.07 * _ring_noise(a, seed + 2, 5) + 0.06 * _warts(a, seed + 3, 46)
    neck = _soft(0.62 - Y, 0.35)
    body = _soft(1 + frill - R, 0.02) * neck
    patch = noise.fbm(X * 450, Y * 450, 70, seed + 4)
    patch = np.clip((patch - patch.mean()) / (patch.std() + 1e-6) * 0.5 + 0.35, 0, 1)
    f1, f2, _ = noise.worley(X * 450, Y * 450, 17, seed + 5)
    net = np.exp(-((f2 - f1) / 1.6) ** 2)
    return np.clip(np.maximum(veins * np.maximum(body, _soft(Y - 0.2, .2)),
                              body * patch * (blade + 0.35 * net)), 0, 1)


def parsley(seed=0):
    """Stalk down at (0, 0.95)."""
    r = np.random.default_rng(seed)
    im = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(im)

    def leaflet(p, ang, size):
        pts = [p]
        for k, (off, ln) in enumerate([(-.75, .62), (-.5, .5), (-.36, .88), (-.16, .62), (0, 1.05),
                                       (.16, .62), (.36, .88), (.5, .5), (.75, .62)]):
            an = ang + off * r.uniform(0.9, 1.2)
            L = size * ln * r.uniform(0.85, 1.1)
            pts.append((p[0] + np.cos(an) * L, p[1] - np.sin(an) * L))
        d.polygon([((x + 1) * N / 2, (y + 1) * N / 2) for x, y in pts], fill=215)

    def grow(p, ang, length, w, depth):
        pts, a2 = _curve(p, ang, length, r.uniform(-.25, .25))
        _line(d, pts, w, w * 0.7)
        if depth == 0:
            leaflet(pts[-1], a2, length * r.uniform(0.9, 1.2))
            return
        for da in (-0.85, 0, 0.85):
            grow(pts[-1], a2 + da * r.uniform(0.8, 1.15), length * r.uniform(0.50, 0.66), w * 0.6, depth - 1)

    grow((0, 0.95), np.pi / 2, 0.62, 0.014, 2)
    return lb.blur((np.asarray(im, np.float32) / 255)[..., None], 1)[..., 0]


def press(sheet, film, x, y, size, ink=0.8, water=0.35, fine=0.35, angle=0.0,
          uneven=0.45, tint=None, seed=0, stretch=1.0):
    """Press a film once. x, y: its centre. size: half its width in px.
    uneven: how badly the hand presses (a soft missing patch, plus a
    speckle where the paper's tooth stood clear of it). angle turns it, radians."""
    half = int(size * 1.45 * max(1, stretch))
    xa, xb = max(0, int(x) - half), min(sheet.w, int(x) + half)
    ya, yb = max(0, int(y) - half), min(sheet.h, int(y) + half)
    if xb <= xa or yb <= ya:
        return None
    Y, X = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    dx, dy = (X - x) / size, (Y - y) / (size * stretch)
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)
    shrink = N / 2 / size                  # blur before sampling down
    f = lb.blur(film[..., None], int(shrink / 2))[..., 0] if shrink >= 2 else film
    px, py = (u + 1) * N / 2 - 0.5, (v + 1) * N / 2 - 0.5
    ok = (px >= 0) & (py >= 0) & (px < N - 1) & (py < N - 1)
    px, py = np.clip(px, 0, N - 1.01), np.clip(py, 0, N - 1.01)
    i, j = px.astype(int), py.astype(int)
    a, b = px - i, py - j
    m = (f[j, i] * (1 - a) * (1 - b) + f[j, i + 1] * a * (1 - b)
         + f[j + 1, i] * (1 - a) * b + f[j + 1, i + 1] * a * b) * ok
    soft = noise.fbm(X, Y, max(20.0, size * 0.7), seed + 11)
    soft = (soft - soft.mean()) / (soft.std() + 1e-6)
    tooth = noise.fbm(X, Y, 3.0, seed + 12)
    tooth = (tooth - tooth.mean()) / (tooth.std() + 1e-6)
    hand = np.clip(1 - uneven * np.clip(0.35 - 0.6 * soft, 0, 1.4), 0.05, 1)
    hand = hand * np.clip(1 - uneven * np.clip(0.2 + 0.8 * tooth - 0.5 * soft, 0, 1), 0, 1)
    m = m * hand
    _lay(sheet, (slice(ya, yb), slice(xa, xb)), m, ink, water, fine, tint)
    return m


def drag(sheet, points, width=26.0, ink=0.7, water=0.25, fine=0.3, dry=0.5,
         veins=11, taper=0.6, tint=None, seed=0):
    """Drag the green end of a leek along a path. Parallel veins, each with its
    own load, running out at its own moment; taper 0..1 narrows the far end."""
    P = np.asarray(points, np.float32)
    r = np.random.default_rng(seed)
    pad = width
    xa, xb = int(max(0, P[:, 0].min() - pad)), int(min(sheet.w, P[:, 0].max() + pad))
    ya, yb = int(max(0, P[:, 1].min() - pad)), int(min(sheet.h, P[:, 1].max() + pad))
    if xb <= xa or yb <= ya:
        return None
    Y, X = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    best = np.full(X.shape, 1e9, np.float32)
    along, across = np.zeros_like(X), np.zeros_like(X)
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    for k, L in enumerate(seg):
        d = (P[k + 1] - P[k]) / max(L, 1e-6)
        rx, ry = X - P[k, 0], Y - P[k, 1]
        t = np.clip(rx * d[0] + ry * d[1], 0, L)
        dist = np.hypot(rx - t * d[0], ry - t * d[1])
        hit = dist < best
        best = np.where(hit, dist, best)
        along = np.where(hit, (s[k] + t) / s[-1], along)
        across = np.where(hit, rx * d[1] - ry * d[0], across)
    half = width / 2 * (1 - taper * along ** 1.6)
    o = across / np.maximum(half, 0.5)                       # -1..1 over the strap
    body = np.clip((half - best) / 1.2 + 0.5, 0, 1)
    v = np.clip((o + 1) / 2 * veins, 0, veins - 1e-3)
    i = v.astype(int)
    start = r.uniform(0.0, 0.07, veins)[i]                   # the cut end never lands square
    load = r.uniform(0.35, 1.0, veins)[i]
    runout = (1.15 - dry * r.uniform(0.1, 1.0, veins))[i]
    ridge = 0.35 + 0.65 * np.sin((v - i) * np.pi) ** 0.8
    grit = noise.vn(along * s[-1], i * 37.0, 14.0, seed + 5)
    live = np.clip((runout - along) * 9, 0, 1) * np.clip((along - start) * s[-1] / 4, 0, 1) \
        * np.clip((1 - along) * s[-1] / 3, 0, 1) * np.clip((grit - dry * 0.55 * (0.4 + along)) * 6, 0, 1)
    m = body * load * ridge * live
    _lay(sheet, (slice(ya, yb), slice(xa, xb)), m, ink, water, fine, tint)
    return m


def _lay(sheet, at, m, ink, water, fine, tint):
    m = m.astype(np.float32)
    if tint:
        sheet.tints.setdefault(tint, np.zeros((sheet.h, sheet.w), np.float32))[at] += m * ink
    else:
        sheet.fine[at] += m * ink * fine
        sheet.coarse[at] += m * ink * (1 - fine)
    sheet.water[at] += m * water
