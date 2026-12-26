"""
pen.py: pen and ink with a thin wash, on toned paper.

A painter's algorithm in ink. Every shape first RUBS OUT the ink and the colour
label beneath it, then gets its own outline, so overlaps look after themselves.
Draw far to near. The labels are then ready-made masks for the washes.

    p = Page(1500, 1200, S=1.0, seed=3)
    p.shape("cup", pts); p.pen([(x, y), ...], 2.4); p.hatch(pts, .6)
    p.write(900, 80, "a cup", 60)
    img = p.paper(); img = p.wash(img, p.region("cup"), (.6, .3, .2), .8)
    img = p.finish(img)

Coordinates are page units (1500 x 1200 by default) whatever S is.
Things it won't do for you: dark ink dies on a dark wash; a label with no wash is
bare paper; notes drawn inside an object get rubbed out by the next object, so
queue them with p.later(...) and they go on last.
write() looks for a handwriting font at refs/fonts/LaBelleAurore.ttf (Google Fonts,
not shipped here), or pass font=; without one you get PIL's default.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import canvas as cv, lampblack as lb, noise
from watercolour import Wash

FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs", "fonts", "LaBelleAurore.ttf")
INK = (.155, .100, .075)


def spline(pts, closed=False, n=14):
    p = np.array(pts, float); N = len(p); out = []
    if not closed: p = np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]])
    for i in (range(N) if closed else range(1, N)):
        a, b, c, d = (p[i-1], p[i], p[(i+1) % N], p[(i+2) % N]) if closed else (p[i-1], p[i], p[i+1], p[i+2])
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    if not closed: out.append(p[-2])
    return np.array(out)


def place(pts, cx, cy, rot=0.0, s=1.0, flip=False):
    """local coordinates onto the page: scale, mirror, turn, move"""
    c, k = np.cos(rot), np.sin(rot)
    return [(cx+s*((-x if flip else x)*c-y*k), cy+s*((-x if flip else x)*k+y*c)) for x, y in pts]


def ellipse(cx, cy, rx, ry, n=28, a0=0.0, a1=2*np.pi):
    full = abs(a1-a0-2*np.pi) < 1e-6
    return [(cx+rx*np.cos(a), cy+ry*np.sin(a)) for a in np.linspace(a0, a1, n, endpoint=not full)]


class Page:
    def __init__(self, W=1500, H=1200, S=1.0, seed=1, Q=2, ground=(0.900, 0.835, 0.715)):
        self.uw, self.uh, self.S, self.Q, self.seed, self.ground = W, H, S, Q, seed, ground
        self.W, self.H = int(W*S), int(H*S); self.rng = np.random.default_rng(seed)
        self.ink = Image.new("L", (self.W*Q, self.H*Q), 0); self.di = ImageDraw.Draw(self.ink)
        self.lab = Image.new("I", (self.W, self.H), 0); self.dl = ImageDraw.Draw(self.lab)
        self.names, self.last, self.washes = {}, [], 0
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32); self.yy, self.xx = yy/S, xx/S

    # ── ink ──
    def pen(self, pts, w=2.6, raw=False, closed=False, dark=1.0, taper=True, wob=0.7):
        """a dip pen: swells in the middle, lifts at the ends, and the hand isn't a machine"""
        q = np.array(pts, float) if raw else spline(pts, closed)
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; L = seg[-1]
        if L < 2: return
        k = self.S*self.Q; n = max(3, int(L/2.0)); s = np.linspace(0, L, n)
        x = np.interp(s, seg, q[:, 0]); y = np.interp(s, seg, q[:, 1]); ph = self.rng.uniform(0, 6.3, 4)
        x += wob*(np.sin(s/23+ph[0])+.5*np.sin(s/9+ph[1])); y += wob*(np.sin(s/27+ph[2])+.5*np.sin(s/8+ph[3]))
        u = s/L; pr = 0.72+0.28*np.sin(s/41+ph[0])
        if taper and not closed: pr *= np.clip(np.minimum(u, 1-u)*6, 0.25, 1)
        f = int(255*dark)
        for i in range(n-1):
            r = max(0.55, w*pr[i]*k); b = (x[i+1]*k, y[i+1]*k)
            self.di.line([(x[i]*k, y[i]*k), b], fill=f, width=max(1, int(round(r))))
            if r > 2: self.di.ellipse([b[0]-r/2, b[1]-r/2, b[0]+r/2, b[1]+r/2], fill=f)

    def shape(self, name, pts, w=2.8, smooth=True, outline=True, hole=None):
        """rub out, label, outline. hole: a second outline left see-through (rings, scissor loops)"""
        q = spline(pts, True) if smooth else np.array(pts, float); k = self.S*self.Q
        v = self.names.setdefault(name, len(self.names)+1)
        if hole is None:
            self.di.polygon([tuple(p*k) for p in q], fill=0); self.dl.polygon([tuple(p*self.S) for p in q], fill=v)
        else:
            h = spline(hole, True) if smooth else np.array(hole, float)
            for im, kk, val in ((self.ink, k, 0), (self.lab, self.S, v)):
                m = Image.new("1", im.size); d = ImageDraw.Draw(m)
                d.polygon([tuple(p*kk) for p in q], fill=1); d.polygon([tuple(p*kk) for p in h], fill=0)
                im.paste(val, (0, 0), m)
            if outline: self.pen(np.vstack([h, h[:1]]), w*.8, raw=True, closed=True)
        if outline: self.pen(np.vstack([q, q[:1]]), w, raw=True, closed=True)
        return q

    def hatch(self, pts, ang, gap=7, w=1.3, curve=0.0, dark=.8, skip=.06, smooth=True):
        """parallel strokes filling a patch, each one slightly its own"""
        q = spline(pts, True) if smooth else np.array(pts, float); g = self.rng
        c = q.mean(0); m = Image.new("1", (self.uw, self.uh)); ImageDraw.Draw(m).polygon([tuple(p) for p in q], fill=1); m = np.array(m)
        d = np.array([np.cos(ang), np.sin(ang)]); nrm = np.array([-d[1], d[0]]); R = np.hypot(*(q-c).T).max()
        for o in np.arange(-R, R, gap):
            o += g.normal(0, gap*.15); t = np.linspace(-R, R, 160)
            l = c+nrm*o+np.outer(t, d)+np.outer(curve*(t/R)**2*R, nrm)
            idx = np.flatnonzero([(0 <= a < self.uw and 0 <= b < self.uh and m[int(b), int(a)]) for a, b in l])
            if len(idx) > 5 and g.random() > skip:
                a, b = idx[0]+g.integers(0, 3), idx[-1]-g.integers(0, 4)
                if b-a > 3: self.pen(l[a:b], w, raw=True, dark=dark, wob=.4)

    def later(self, fn, *a, **k):
        """queue a mark for the very end, on top of everything"""
        self.last.append((fn, a, k))

    def write(self, x, y, s, size, dark=.9, rot=0, font=None, center=False):
        k = self.S*self.Q; path = font or FONT
        f = ImageFont.truetype(path, int(size*k)) if os.path.exists(path) else ImageFont.load_default(int(size*k)); b = f.getbbox(s)
        im = Image.new("L", (b[2]+20, b[3]+30), 0); ImageDraw.Draw(im).text((6, 6), s, fill=int(255*dark), font=f)
        im = im.rotate(rot, expand=True, resample=Image.BICUBIC)
        px, py = (int(x*k-im.width/2), int(y*k-im.height/2)) if center else (int(x*k), int(y*k))
        self.ink.paste(255, (px, py), im)
        right = (px+im.width)/k
        if right > self.uw-15 or px < 0: print(f"  text runs to {right:.0f} of {self.uw}: {s!r}")
        return right

    # ── colour ──
    def paper(self):
        c = cv.Canvas(self.W, self.H, background=self.ground); c.set_tooth(scale=4.5*self.S, strength=.6, weave=0., seed=self.seed)
        self.tooth = c.tooth; n = noise.fbm(self.xx*self.S, self.yy*self.S, 300*self.S, 5); self.n = n = (n-n.mean())/(n.std()+1e-9)
        img = c.rgb*(1+.020*n-.012*(1-self.tooth))[..., None]
        e = np.minimum.reduce([self.xx, self.uw-self.xx, self.yy, self.uh-self.yy])
        return img*(1-.16*np.exp(-e/55)*(1+.3*n))[..., None]

    def region(self, *names):
        return np.isin(np.array(self.lab), [self.names[k] for k in names if k in self.names]).astype(np.float32)

    def blob(self, cx, cy, rx, ry): return np.exp(-(((self.xx-cx)/rx)**2+((self.yy-cy)/ry)**2))

    def wash(self, img, a, col, st, bleed=2.2, rim=.35, gran=.28, mottle=.16, drift=110):
        w = Wash(self.W, self.H, tooth=self.tooth, seed=self.seed*7+self.washes); self.washes += 1
        w.lay(lambda c: c.rgb.__setitem__(Ellipsis, a[..., None]), mottle=mottle, drift=drift*self.S)
        w.settle(bleed=bleed*self.S, rim=rim, rim_width=2*self.S, granulation=gran)
        return w.over(img, col, st)

    def white(self, img, a, k, col=(.975, .955, .90)):
        """body colour: opaque, a bit chalky"""
        a = np.clip(lb.blur(a[..., None].astype(np.float32), 1.2*self.S, passes=2)[..., 0]*k*(.82+.18*self.tooth), 0, 1)[..., None]
        return img*(1-a)+np.array(col, np.float32)*a

    def finish(self, img, ink=INK, grain=.010):
        for fn, a, k in self.last: fn(*a, **k)
        self.last = []
        I = np.array(self.ink.resize((self.W, self.H), Image.LANCZOS)).astype(np.float32)/255
        I = np.clip(I*(.86+.05*self.n+.10*self.tooth), 0, 1)[..., None]
        return lb.grain(np.clip(img*(1-I)+np.array(ink, np.float32)*I, 0, 1), grain, seed=self.seed)
