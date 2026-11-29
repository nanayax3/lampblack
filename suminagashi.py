"""
suminagashi — ink floated on still water, pushed by a breath, lifted on paper.

The oldest Japanese marbling (墨流し, "floating ink"; the earliest surviving
sheets are in the 12th-century Sanjūrokuninshū anthology). A brush of sumi
touches the water and the ink spreads as a thin film. A second brush, charged
with a surfactant (pine resin, traditionally), touches the same spot and
pushes the ink out into a ring. Alternate them and you get rings inside rings.
Then you blow, or fan, or draw a single hair across, and the rings go with the
water. A sheet of paper laid on the surface takes the film. One print per
bath, and the bath is never the same twice.

The physics is Aubrey Jaffer's (Lu, Jaffer, Jin, "Mathematical Marbling",
IEEE CG&A 2012; and his "Oseen Flow in Paint Marbling"). The film is an
incompressible, immiscible 2D fluid, so a new drop of radius r at C moves
every point P radially:

    P' = C + (P - C) * sqrt(1 + r^2 / |P - C|^2)

Area is preserved: an old ring keeps its area and gets thinner as it's pushed
out. That inverts cleanly, so this module works backwards per pixel: start at
the paper, undo each operation from last to first, and the first drop the
point falls inside is the ink it carries. Nothing is rasterised until the end,
so the rings stay sharp however far they're stretched.

Flows (a breath, a swirl) are divergence-free fields made from a stream
function psi: v = (dpsi/dy, -dpsi/dx). They're undone by stepping backwards
along v, which is only approximately the inverse, and fine at small steps.

Usage:
    b = Bath(w, h, ss=2, seed=3)
    b.rings(600, 500, pairs=24, r_ink=34, r_clear=30)
    b.breath(100, 520, angle=0.1, strength=180, width=140, length=700)
    b.swirl(900, 480, turn=1.2, core=160)
    dens = b.surface()              # (h, w) ink density, already downsampled
    sheet = sumi.Sheet(w, h)        # then lay it with transfer()
    transfer(sheet, dens, ...)
"""

import numpy as np

import noise


class Bath:
    def __init__(self, width, height, ss=2, seed=0):
        self.w, self.h, self.ss = int(width), int(height), int(ss)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.ops = []
        self.n_drops = 0

    # ── what the brush does ────────────────────────────────────────────────

    def drop(self, x, y, r, ink=1.0):
        """One touch of a brush. ink is the film density it leaves (0 = the
        resin brush: clear water that only pushes)."""
        self.ops.append(("drop", float(x), float(y), float(r), float(ink), self.n_drops))
        self.n_drops += 1

    def rings(self, x, y, pairs=20, r_ink=30.0, r_clear=26.0, ink=1.0,
              fade=0.0, wander=3.0, vary=0.18, ink_vary=0.12):
        """Alternate ink and resin at one spot. The hand isn't still, so the
        centre wanders by a few px a touch and the rings come out eccentric.
        fade: the ink brush runs dry, later touches thinner (0..1 over the run).
        vary: touch-to-touch spread in radius. ink_vary: spread in how much
        ink each touch carries (lognormal; a real brush is never loaded the
        same twice, and that's where the grey-to-black of the rings comes from)."""
        cx, cy = float(x), float(y)
        for i in range(pairs):
            cx += self.rng.normal(0, wander)
            cy += self.rng.normal(0, wander)
            k = 1.0 - fade * i / max(pairs - 1, 1)
            ri = r_ink * (1 + self.rng.normal(0, vary))
            rc = r_clear * (1 + self.rng.normal(0, vary))
            d = ink * k * float(np.exp(self.rng.normal(0, ink_vary)))
            self.drop(cx, cy, max(ri, 3), max(d, 0.05))
            self.drop(cx, cy, max(rc, 3), 0.0)
        return cx, cy

    def flow(self, psi, steps=30, dt=1.0):
        """A general divergence-free push. psi(x, y) -> stream function."""
        self.ops.append(("flow", psi, int(steps), float(dt)))

    def breath(self, x, y, angle=0.0, strength=150.0, width=120.0, length=600.0,
               steps=40):
        """Blowing across the bath from (x, y) along angle: a jet whose
        centreline moves `strength` px in total, falling off across its width
        and along its length. The water it moves has to go somewhere, which is
        why the rings beside it curl back."""
        ca, sa = np.cos(angle), np.sin(angle)
        U = strength / steps

        def psi(X, Y):
            s = (X - x) * ca + (Y - y) * sa           # along
            n = -(X - x) * sa + (Y - y) * ca          # across
            g = np.exp(-np.clip(s - 0.5 * length, 0, None) ** 2 / (0.35 * length) ** 2
                       - np.clip(-s, 0, None) ** 2 / (0.15 * length) ** 2)
            return U * width * np.tanh(n / width) * g
        # psi built so that v ~ +U along the jet (sign: v = (dpsi/dy, -dpsi/dx)
        # with n = rotated y gives u_along = dpsi/dn).
        self.flow(psi, steps)

    def swirl(self, x, y, turn=1.0, core=120.0, steps=30):
        """A gentle vortex, like the eddy a fan leaves. turn: radians the core
        goes round in total (outer water much less: Lamb-Oseen profile)."""
        G = turn * core * core / steps

        def psi(X, Y):
            r2 = (X - x) ** 2 + (Y - y) ** 2
            # stream function of v_theta = G/r * (1 - exp(-r^2/core^2)), roughly
            return -0.5 * G * np.log1p(r2 / (core * core))
        self.flow(psi, steps)

    def hair(self, pts, strength=40.0, reach=30.0, steps=20):
        """Drawing a single hair through the film along a polyline: points
        near it are dragged along it, falling off with distance (Jaffer's
        tine line, made smooth)."""
        pts = np.asarray(pts, np.float32)
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            L = float(np.hypot(x1 - x0, y1 - y0))
            if L < 1:
                continue
            self.breath(x0, y0, np.arctan2(y1 - y0, x1 - x0), strength * L / max(L, 1),
                        width=reach, length=L, steps=steps)

    # ── reading the surface ─────────────────────────────────────────────────

    def surface(self, film=0.22, film_scale=60.0, rim=0.35, return_ids=False):
        """Ink density on the water at the end, (h, w), downsampled from ss.
        film: how uneven a single film is (it's thicker in some places; the
        unevenness is fixed to the ink at the moment it lands, so the flow
        stretches it with the rings). rim: how much of a ring's ink sits at
        its outer edge (0 = flat tube, which reads as a computer stripe)."""
        ss = self.ss
        H, W = self.h * ss, self.w * ss
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        px = (xx + 0.5) / ss
        py = (yy + 0.5) / ss
        px, py = px.ravel(), py.ravel()
        dens = np.zeros(px.shape, np.float32)
        ids = np.full(px.shape, -1, np.int32)
        live = np.ones(px.shape, bool)
        eps = 0.75
        for op in reversed(self.ops):
            idx = np.nonzero(live)[0]
            if idx.size == 0:
                break
            X, Y = px[idx], py[idx]
            if op[0] == "drop":
                _, cx, cy, r, ink, k = op
                dx, dy = X - cx, Y - cy
                d2 = dx * dx + dy * dy
                inside = d2 < r * r
                if inside.any():
                    j = idx[inside]
                    if ink > 0:
                        # the film's own unevenness, in the drop's frame at landing
                        f = noise.fbm(X[inside] - cx, Y[inside] - cy, film_scale,
                                      self.seed * 977 + k, octaves=2)
                        # the film piles up at its front as it spreads, so
                        # a ring is darker at its outer rim than its middle
                        q = np.sqrt(d2[inside]) / r
                        dens[j] = ink * (1 + film * (f - 0.5) * 2) * (1 - rim + rim * 2.2 * q ** 4)
                    ids[j] = k
                    live[j] = False
                out = ~inside
                s = np.sqrt(np.clip(1 - r * r / np.maximum(d2[out], 1e-6), 0, 1))
                px[idx[out]] = cx + dx[out] * s
                py[idx[out]] = cy + dy[out] * s
            else:
                _, psi, steps, dt = op
                for _ in range(steps):
                    X, Y = px[idx], py[idx]
                    u = (psi(X, Y + eps) - psi(X, Y - eps)) / (2 * eps)
                    v = -(psi(X + eps, Y) - psi(X - eps, Y)) / (2 * eps)
                    px[idx] = X - u * dt
                    py[idx] = Y - v * dt
        out = dens.reshape(H, W)
        if ss > 1:
            out = out.reshape(self.h, ss, self.w, ss).mean(axis=(1, 3))
        if return_ids:
            return out, ids.reshape(H, W)[::ss, ::ss]
        return out


def transfer(sheet, dens, ink=0.55, fine=0.6, bubbles=(), hesitate=None,
             water=0.25, flow_steps=6, ground=0.0, seed=0):
    """Lay the paper on the bath. dens -> fine and coarse soot on the sheet.
    bubbles: [(x, y, rx, ry)] air caught under the paper: nothing transfers
    there, with a soft rim. hesitate: (y, strength) the paper paused while
    going down, leaving a faint straight line of extra ink across the sheet.
    A little water comes with the film and bleeds a pixel or two along the
    fibres (sheet.flow). ground: the bath is never clean, old ink hangs in
    the water as a faint uneven haze, and the paper picks that up too."""
    h, w = dens.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = dens.astype(np.float32).copy()
    for (bx, by, rx, ry) in bubbles:
        q = ((xx - bx) / rx) ** 2 + ((yy - by) / ry) ** 2
        q = q * (0.8 + 0.4 * noise.fbm(xx, yy, max(rx, ry) * 0.6, seed + int(bx), octaves=2))
        keep = np.clip((q - 0.82) / 0.36, 0, 1)
        # the edge of a bubble picks up a touch more as the paper presses round it
        rim = np.exp(-((q - 1.05) / 0.10) ** 2) * 0.25
        a = a * keep + a * rim
    if hesitate is not None:
        y0, st = hesitate
        jitter = 2.0 * noise.fbm(xx[:1], np.zeros_like(xx[:1]), 200.0, seed + 5)[0]
        line = np.exp(-((yy - y0 - jitter[None, :]) / 1.6) ** 2)
        a = a * (1 + st * line)
    if ground:
        a = a + ground * (0.4 + 1.2 * noise.fbm(xx, yy, 260.0, seed + 11, octaves=3))
    # the film breaks over the paper's own texture: fibres that stand
    # proud take a touch more, the hollows a touch less
    a = a * (0.9 + 0.2 * np.clip(sheet.conduct - 0.3, 0, 1))
    sheet.fine += a * ink * fine
    sheet.coarse += a * ink * (1 - fine)
    sheet.water += (a > 0.02) * water
    if flow_steps:
        sheet.flow(steps=flow_steps)
    return sheet
