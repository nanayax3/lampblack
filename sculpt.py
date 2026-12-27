"""
sculpt - model a lay figure in the round, then paint from it.

Every figure I drew as polygons came out as a cut-out: each part lit by hand,
no two agreeing. A sculptor's answer is a maquette: build the pose once out of
bones and eggs, put a lamp on it, and let one light fall over all of it. This
gives back per-pixel buffers (what, where, which way it faces, how shut-in it
is, whether each lamp reaches it) and leaves every COLOUR decision to the
painting. It is an underpainting, not a picture.

    s = Sculpt()
    s.group('shirt', k=.05)            # parts inside a group melt together
    s.bone(a, b, ra, rb); s.egg(c, (rx, ry, rz), R)
    b = s.render(W, H, cam=(ex,ey,ez, tx,ty,tz, tan_half_fov), lights=[...])

y is up, the ground is y = 0, the camera looks down -z. Needs gcc.
"""
import ctypes, os, subprocess
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _lib():
    src, so = os.path.join(_HERE, 'sculpt.c'), os.path.expanduser('~/.cache/lampblack/sculpt.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        subprocess.run(['gcc', '-O3', '-ffast-math', '-march=native', '-fopenmp', '-shared', '-fPIC',
                        src, '-o', so, '-lm'], check=True)
    return ctypes.CDLL(so)


def frame(forward, up):
    """Rotation rows (right, up, forward) for an egg that faces `forward`."""
    f = np.asarray(forward, float); f = f / np.linalg.norm(f)
    u = np.asarray(up, float); u = u - f * (u @ f); u = u / np.linalg.norm(u)
    return np.stack([np.cross(u, f), u, f])


class Sculpt:
    def __init__(self):
        self.names, self.mats, self.opts, self.parts = [], [], [], []

    def group(self, name, mat=None, k=0.03, fold=0.0, fold_scale=40.0):
        self.names.append(name); self.mats.append(mat or name)
        self.opts.append((k, fold, fold_scale)); self.parts.append([])
        return self

    def bone(self, a, b, ra, rb=None):
        self.parts[-1].append([0, 0, *a, *b, ra, ra if rb is None else rb] + [0] * 9)
        return self

    def chain(self, pts, radii):
        for i in range(len(pts) - 1):
            self.bone(pts[i], pts[i + 1], radii[i], radii[i + 1])
        return self

    def egg(self, c, r, R=None):
        R = np.eye(3) if R is None else R
        self.parts[-1].append([1, 0, *c, *r, 0, 0, *np.asarray(R).ravel()])
        return self

    def render(self, W, H, cam, lights):
        prims, groups = [], []
        for (k, fo, fs), ps in zip(self.opts, self.parts):
            lo, hi = np.full(3, 1e9), np.full(3, -1e9)
            for p in ps:
                a = np.array(p[2:5], float)
                if p[0] == 0:
                    b = np.array(p[5:8], float); r = max(p[8], p[9])
                    lo = np.minimum(lo, np.minimum(a, b) - r); hi = np.maximum(hi, np.maximum(a, b) + r)
                else:
                    r = max(p[5:8]); lo = np.minimum(lo, a - r); hi = np.maximum(hi, a + r)
            groups.append([len(prims), len(ps), k, *((lo + hi) / 2), np.linalg.norm(hi - lo) / 2 + k, fo, fs])
            prims += ps
        P = np.ascontiguousarray(prims, np.float32); G = np.ascontiguousarray(groups, np.float32)
        C = np.asarray(cam, np.float32); L = np.asarray(lights, np.float32)
        out = np.zeros((H, W, 10), np.float32)
        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _lib().render(ptr(P), ptr(G), len(groups), W, H, ptr(C), ptr(L), len(L), ptr(out))
        ids = out[..., 0].astype(int)
        mat = np.full((H, W), 'sky', dtype=object)
        mat[ids == -2] = 'ground'
        for i, m in enumerate(self.mats):
            mat[ids == i] = m
        return dict(id=ids, mat=mat, pos=out[..., 1:4], n=out[..., 4:7], ao=out[..., 7],
                    lit=out[..., 8:10], names=self.names)

    @staticmethod
    def project(p, W, H, cam):
        """Where a 3D point lands on the picture, in pixels."""
        o, t = np.array(cam[:3], float), np.array(cam[3:6], float)
        f = (t - o) / np.linalg.norm(t - o)
        r = np.array([-f[2], 0, f[0]]); r /= np.linalg.norm(r); u = np.cross(r, f)
        d = np.asarray(p, float) - o; z = d @ f
        return (W / 2 + d @ r / z / cam[6] * W / 2, H / 2 - d @ u / z / cam[6] * W / 2)
