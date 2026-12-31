"""pour.py: molten tin dropped into cold water.

A spoonful goes in, tears into arms, and freezes before it can tidy itself up.
The shape is a crowd of balls strung along branching, wandering arms, joined
the way liquid joins (a smooth maximum of heights), beaded at the tips where
surface tension wins, wrinkled where the skin set first.

    h, a = pour(size, seed)            height in px, alpha
    rgb  = tin(h, a)                   lit as cast metal, linear 0..1
"""
import numpy as np
import noise as nz


def _arms(rng):
    """Balls (x, y, r) in units of the piece, roughly inside -1..1."""
    balls = []
    lean = rng.uniform(0, 2 * np.pi)              # the way the spoon tipped
    stretch = rng.uniform(0.0, 0.75)
    for _ in range(rng.integers(3, 7)):           # the body
        d = rng.normal(0, 0.16, 2) + stretch * rng.uniform(-.45, .45) * np.array([np.cos(lean), np.sin(lean)])
        balls.append((d[0], d[1], rng.uniform(.12, .25)))
    stack = []
    for _ in range(rng.integers(4, 10)):
        b = balls[rng.integers(0, len(balls))]
        stack.append((b[0], b[1], rng.uniform(0, 2 * np.pi), rng.uniform(.05, .13), rng.uniform(.3, 1.0), 0))
    while stack:
        x, y, th, r, left, depth = stack.pop()
        curl = rng.normal(0, .10)
        while left > 0 and r > .012:
            step = r * .55
            x += step * np.cos(th); y += step * np.sin(th)
            th += curl + rng.normal(0, .16); left -= step
            r *= rng.uniform(.93, 1.03)
            balls.append((x, y, r))
            if depth < 2 and rng.random() < .07:
                stack.append((x, y, th + rng.choice([-1, 1]) * rng.uniform(.5, 1.3), r * .8, left * rng.uniform(.4, .9), depth + 1))
        if rng.random() < .6:                     # a bead at the tip
            balls.append((x, y, r * rng.uniform(1.2, 1.9)))
    for _ in range(rng.integers(0, 6)):           # drops that got away
        t, d = rng.uniform(0, 2 * np.pi), rng.uniform(.6, .95)
        balls.append((d * np.cos(t), d * np.sin(t), rng.uniform(.012, .04)))
    b = np.array(balls)
    lo, hi = (b[:, :2] - b[:, 2:]).min(0), (b[:, :2] + b[:, 2:]).max(0)
    s = 1.72 / (hi - lo).max()                    # every spoonful fills its place
    b[:, :2] = (b[:, :2] - (lo + hi) / 2) * s
    b[:, 2] *= s
    return b


def pour(size, seed, wrinkle=1.0):
    rng = np.random.default_rng(seed)
    b = _arms(rng) * size / 2
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) - size / 2
    s = int(seed) % 9973
    e = size * .022
    wx = x + e * (nz.fbm(x, y, size * .09, s + 1) - .5) * 2
    wy = y + e * (nz.fbm(x, y, size * .09, s + 2) - .5) * 2
    k = size * .012
    acc = np.zeros((size, size), np.float32)      # sum of exp(z/k) - 1
    for bx, by, r in b:
        m = r + e * 2 + 2
        i0, i1 = (int(np.clip(v, 0, size)) for v in (by - m + size / 2, by + m + size / 2))
        j0, j1 = (int(np.clip(v, 0, size)) for v in (bx - m + size / 2, bx + m + size / 2))
        if i1 <= i0 or j1 <= j0: continue
        q = r * r - (wx[i0:i1, j0:j1] - bx) ** 2 - (wy[i0:i1, j0:j1] - by) ** 2
        z = np.sqrt(np.maximum(q, 0)) * (.8 if r < size * .06 else .55)
        acc[i0:i1, j0:j1] += np.expm1(np.minimum(z / k, 40))
    h = k * np.log1p(acc)
    a = np.clip(h / (size * .006), 0, 1)
    skin = nz.ridged(x, y, size * .05, s + 3) - .5
    fine = nz.fbm(x, y, size * .014, s + 4) - .5
    fold = nz.fbm(x, y, size * .11, s + 5) - .5
    set_ = nz.fbm(x, y, size * .16, s + 6)         # only part of the skin set early
    set_ = np.clip((set_ - .48) * 7, 0, 1)
    h = h + a * wrinkle * size * (.030 * fold + .0055 * skin * set_ + .0006 * fine) * np.clip(h / (size * .05), 0, 1)
    return h, a


def tin(h, a, warm=(1.0, .74, .42), cool=(.62, .74, .92)):
    """A candle low on the left, a grey window high on the right, a dark room."""
    gy, gx = np.gradient(h)
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    r = 2 * n[..., 2:] * n; r[..., 2] -= 1        # eye straight above
    def lamp(d, sharp):
        d = np.array(d, float); d /= np.linalg.norm(d)
        return np.exp((r @ d - 1) * sharp)
    warm, cool = np.array(warm), np.array(cool)
    up = r[..., 2]
    c = .02 + .16 * np.clip(up, 0, 1)[..., None] ** 3 * cool
    # a window is a rectangle with a bar in it, and that is most of what says 'metal'
    wu, wv = r[..., 0] - .42, r[..., 1] + .50
    edge = lambda v, w: 1 / (1 + np.exp(np.clip((np.abs(v) - w) * 38, -40, 40)))
    pane = edge(wu, .27) * edge(wv, .25) * (1 - .8 * edge(wu, .018)) * (up > 0)
    c = c + 1.25 * pane[..., None] * cool
    c = c + (.42 * lamp((-.8, .25, .45), 7)[..., None] + 3.2 * lamp((-.72, .2, .62), 160)[..., None]) * warm
    c = c + .10 * lamp((.1, .95, .2), 5)[..., None] * np.array([.75, .30, .32])   # the cloth, coming back up
    fres = (1 - n[..., 2:]) ** 3
    return c * (1 - .35 * fres)
