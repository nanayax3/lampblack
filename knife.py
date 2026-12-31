"""
knife.py: a wide blade that knows what is already on the canvas.

Every other mark in lampblack lands on the surface as if the surface were
flat (tooth aside). This one doesn't. drag() pulls a row of contact points
across the canvas and asks, at every step, how high the paint underneath
already stands. The blade rides on the high places and bridges the low ones,
so if there is a ridge of dry paste in the way, the colour catches on the
ridge by itself, skips the ground behind it, and gets thinner as the blade
runs out. Lay the thick thing first and then pull everything past it: the
broken edge is a consequence, not something you draw.

    paste(c, points, width, thick)        a dry ridge, laid first
    drag(c, p0, p1, colour, width, ...)   one pull of the blade

The blade carries paint PER POINT along its edge. Each point has its own load
and its own colour, and both change as it travels: it leaves paint where it
touches, and it picks up a little of whatever it crossed. That is where the
streaks come from.
"""
import numpy as np
import noise
from canvas import blur


def _sm1(a, r):
    r = int(max(1, r))
    k = np.ones(2 * r + 1, np.float32) / (2 * r + 1)
    return np.convolve(np.pad(a, r, mode="edge"), k, mode="valid")


def _max1(a, r):
    r = int(max(1, r))
    p = np.pad(a, r, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1).max(1)


def paste(c, fn, x0, x1, width=16.0, thick=12.0, seed=0, ragged=0.6, colour=None):
    """
    Thick paste along y = fn(x). Torn along both sides, highest in the middle
    and pulled into little horizontal peaks, the way it stands up when a knife
    is lifted off it. Returns the mask of where it went (0..1).
    """
    yy, xx = noise.grid(c.w, c.h)
    xs = np.arange(c.w, dtype=np.float32)
    mid = np.asarray([fn(x) for x in xs], np.float32)[None, :]
    d = yy - mid
    body = noise.fbm(xx, yy * 0 + 3.0, width * 5, seed, 4, 0.6)
    w = width * (1 - ragged + 2 * ragged * body)
    edge = noise.streak(xx, yy, 0.0, width * 3.0, width * 0.40, seed + 5, 3)
    prof = np.clip(1.0 - (np.abs(d) / np.maximum(w, 1)) ** 1.6 + (edge - 0.5) * 1.5, 0, 1)
    prof *= np.clip((xx - x0) / 40, 0, 1) * np.clip((x1 - xx) / 40, 0, 1)
    peaks = noise.streak(xx, yy, 0.03, width * 2.2, width * 0.34, seed + 9, 3)
    h = prof ** 0.6 * thick * (0.35 + 1.1 * peaks)
    c.height += h
    if colour is not None:
        a = np.clip(prof * 3, 0, 1)[..., None]
        c.rgb = c.rgb * (1 - a) + np.asarray(colour, np.float32) * a
    return prof


def drag(c, p0, p1, colour, width=120.0, load=1.0, reach=1.2, press=0.3,
         give=18, pickup=0.004, body=0.35, thirst=1.0, streaks=0.35, bow=0.0,
         opacity=1.0, seed=0, allow=None, jitter=0.0):
    """
    One pull of the blade from p0 to p1.

    colour : one colour, or a list of them spread along the blade's edge
             (load two colours side by side and they stay side by side).
    load   : how much paint it starts with. Under ~0.4 it is a dry drag and
             only the high places take any.
    reach  : how far down into a hollow the paint can still touch, in height
             units. Small = catches on crests only. Large = fills.
    give   : how bendy the blade is, in px. Small = follows the surface.
    pickup : how much of the colour underneath the blade steals per step. SMALL:
             it compounds. 0.03 turned every pull into the ground colour
             within 25 px, 0.004 lasts a whole stroke.
    body   : thickness it leaves behind.
    bow    : sideways curve of the pull, px at the middle.
    allow  : optional (H, W) 0..1; multiplies what is left behind.
    jitter : px. Level or upright pulls land on some pixel rows twice and some
             once, which shows as a dotted grid when opacity is under 1. About
             0.5 breaks the grid into grain.
    """
    rng = np.random.default_rng(seed)
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    L = float(np.hypot(*(p1 - p0))) or 1.0
    t = (p1 - p0) / L
    nrm = np.array([-t[1], t[0]], np.float32)
    ds, dw = 0.75, 0.75
    m = max(4, int(width / dw))
    s = (np.arange(m, dtype=np.float32) / (m - 1) - 0.5) * width

    cols = np.atleast_2d(np.asarray(colour, np.float32))
    if len(cols) > 1:
        u = np.linspace(0, len(cols) - 1, m) + _sm1(rng.normal(0, 1.0, m), m // 14) * 1.5
        u = np.clip(u, 0, len(cols) - 1)
        i = np.minimum(u.astype(int), len(cols) - 2)
        f = (u - i)[:, None]
        paint = cols[i] * (1 - f) + cols[i + 1] * f
    else:
        paint = np.repeat(cols, m, 0)
    paint = paint.astype(np.float32)
    # uneven load along the edge: broad unevenness plus fine hairs
    un = _sm1(rng.normal(0, 1, m), max(2, m // 20))
    un = un / (np.abs(un).max() + 1e-6)
    hair = _sm1(rng.normal(0, 1, m), 1)
    ld = load * np.clip(1 + streaks * (un + 0.5 * hair), 0, None).astype(np.float32)
    # the ends of a blade lift
    end = np.clip((width / 2 - np.abs(s)) / (0.10 * width + 2), 0, 1).astype(np.float32)

    land = np.abs(_sm1(rng.normal(0, 1, m), max(1, m // 25))) * 0.12
    lift = np.abs(_sm1(rng.normal(0, 1, m), max(1, m // 40))) * 0.30

    H, W = c.h, c.w
    n = int(L / ds)
    per = 1.0 - (1.0 - 0.80) ** ds          # cover per step at full contact
    for k in range(n):
        q = k / max(1, n - 1)
        off = bow * 4 * q * (1 - q)
        cx = p0[0] + t[0] * k * ds + nrm[0] * off
        cy = p0[1] + t[1] * k * ds + nrm[1] * off
        if jitter:
            j = rng.uniform(-jitter, jitter, (2, m))
            ix = np.rint(cx + nrm[0] * s + j[0]).astype(int)
            iy = np.rint(cy + nrm[1] * s + j[1]).astype(int)
        else:
            ix = np.rint(cx + nrm[0] * s).astype(int)
            iy = np.rint(cy + nrm[1] * s).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        if not ok.any():
            continue
        jx, jy = np.clip(ix, 0, W - 1), np.clip(iy, 0, H - 1)
        h = c.height[jy, jx]
        blade = _sm1(_max1(h, give), give) - press
        gap = np.maximum(blade - h, 0)
        r = reach * np.clip(ld, 0, 1.3)
        touch = np.clip(1.0 - gap / np.maximum(r, 1e-3), 0, 1) * end * ok
        a = per * np.clip(touch * 1.6, 0, 1) * np.clip(ld * 2.2, 0, 1) * opacity
        # the blade doesn't land or lift square: every point has its own moment
        a = a * np.clip((q - land) / 0.06, 0, 1) * np.clip((1 - lift - q) / 0.10, 0, 1)
        if allow is not None:
            a = a * allow[jy, jx]
        under = c.rgb[jy, jx]
        c.rgb[jy, jx] = under * (1 - a[:, None]) + paint * a[:, None]
        # it settles: hollows fill, crests get scraped a little
        c.height[jy, jx] = h + a * body * (0.25 + np.minimum(gap, 1.5)) * np.clip(ld, 0, 1)
        g = (pickup * touch)[:, None]
        paint = paint * (1 - g) + under * g
        ld = ld - thirst * a * 0.0016
        ld = np.maximum(ld, 0)
    return c
