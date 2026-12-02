"""
cyanotype — a sunprint, simulated from the chemistry rather than the look.

Herschel's process (1842): paper brushed with a mix of an iron(III) salt
(ferric ammonium citrate, these days) and potassium ferricyanide, dried in the
dark, then laid in the sun with things on top of it. Where UV gets through, the
iron is reduced to iron(II), which finds the ferricyanide and makes Prussian
blue. Where it doesn't, nothing happens, and the wash carries the unexposed
yellow-green salts away. The blue keeps deepening for a day afterwards as it
oxidises. A photogram, no camera: every object prints as the shadow it casts,
and the only thing the paper ever learns about it is how much light it stops.

What this module implements:

  1. THE COAT. Sensitizer goes on by brush, so the coated area is never a
     rectangle: ragged dry-brush edges, streaks along the stroke, pooling where
     a stroke stopped. Uncoated paper can't go blue however long it bakes.

  2. THE SHADOW. Each object is (opacity, height above the paper). Flat things
     print crisp. Lifted things print soft, because the sky is a big light, not
     a point: penumbra grows with height. The sun adds a sharper, offset copy.
     A translucent thing (a feather vane, a slip of paper, a wing) prints as a
     half-tone, by thickness. That's the whole vocabulary.

  3. THE RESPONSE. Density saturates with dose (1 - exp(-k*dose)), so a long
     exposure fills the shadows in from the edges and makes half-tones darker
     long before the open sky gets any bluer. Very heavy exposure bronzes.

  4. THE WASH. Underwashing leaves a yellow stain where coat met no light;
     wash water running off the tilted sheet thins the blue in vertical runs.

  5. OXIDATION. Fresh from the wash it is a lighter, greener blue; a day later
     it is the deep one.

Pure NumPy. Masks are (H, W) float arrays; the print is (H, W, 3) in [0, 1].
"""

import numpy as np
import noise
import lampblack as lb

PAPER = (0.955, 0.935, 0.885)          # a rag paper, warm
SENSITIZER = (0.86, 0.85, 0.42)        # the dried coat, chartreuse
# Prussian blue absorbs red hardest and blue least. Display-space absorbance
# per unit density, eyeballed against Atkins plates (NHM / Met scans).
PRUSSIAN = np.array([2.35, 1.55, 0.78], np.float32)
FRESH = np.array([1.95, 1.45, 0.92], np.float32)   # just washed: greener, paler


def _shift(a, dx, dy):
    """Integer translate with edge fill (shadows slide, they don't wrap)."""
    dx, dy = int(round(dx)), int(round(dy))
    out = np.empty_like(a)
    h, w = a.shape
    src = a[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    out[:] = 0
    out[max(0, dy):max(0, dy) + src.shape[0], max(0, dx):max(0, dx) + src.shape[1]] = src
    return out


class Sheet:
    def __init__(self, w, h, seed=0):
        self.w, self.h, self.seed = w, h, seed
        self.yy, self.xx = noise.grid(w, h)
        self.coat = np.zeros((h, w), np.float32)
        self.objects = []          # (block, height)
        self.dose = None

    # ── 1. the coat ─────────────────────────────────────────────────────────
    def brush_coat(self, box, strokes=7, width=None, angle=0.0, dry=0.55, load=1.0):
        """Hake brush strokes across `box` (x0, y0, x1, y1), back and forth.
        `angle` in radians: 0 = horizontal strokes. Edges dry-brush out."""
        x0, y0, x1, y1 = box
        rng = np.random.default_rng(self.seed + 11)
        xx, yy = self.xx, self.yy
        ca, sa = np.cos(angle), np.sin(angle)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        u = (xx - cx) * ca + (yy - cy) * sa          # along stroke
        v = -(xx - cx) * sa + (yy - cy) * ca         # across stroke
        half_u = abs((x1 - x0) * ca) / 2 + abs((y1 - y0) * sa) / 2
        half_v = abs((x1 - x0) * sa) / 2 + abs((y1 - y0) * ca) / 2
        if width is None:
            width = 2 * half_v / strokes * 1.7
        bristle = noise.streak(xx, yy, angle, 140.0, 3.0, self.seed + 3)
        coat = np.zeros_like(self.coat)
        centres = np.linspace(-half_v + width * 0.42, half_v - width * 0.42, strokes)
        for k, c in enumerate(centres):
            c = c + rng.normal(0, width * 0.06)
            ja = angle + rng.normal(0, 0.012)          # no two strokes quite parallel
            cj, sj = np.cos(ja), np.sin(ja)
            u = (xx - cx) * cj + (yy - cy) * sj
            v = -(xx - cx) * sj + (yy - cy) * cj
            bristle = noise.streak(xx, yy, ja, 90.0 + 60 * rng.random(), 3.0, self.seed + 3 + k)
            wob = noise.fbm(u, np.full_like(u, k * 97.0), 400.0, self.seed + 20 + k) - 0.5
            d = np.abs(v - c - wob * width * 0.25) / (width / 2)
            # where the stroke starts and lifts off: overshoot by a random amount
            s0 = -half_u - rng.uniform(-0.02, 0.05) * half_u
            s1 = half_u + rng.uniform(-0.02, 0.05) * half_u
            if k % 2:
                s0, s1 = s1, s0
            t = (u - s0) / (s1 - s0)                 # 0 at the start, 1 at lift-off
            ends = np.clip(t * 25, 0, 1) * np.clip((1 - t) * 12, 0, 1)
            # the brush runs dry: bristle gaps open up toward the end of a stroke
            dryness = np.clip((t - 0.55) / 0.45, 0, 1) * dry
            body = np.clip(1.25 - d ** 3, 0, 1)
            # bristle gaps only where the brush is thin: its edges and its dry end
            thin = np.clip((d - 0.7) * 3.3, 0, 1) + dryness
            edge_break = np.clip((bristle - thin * 0.9 + 0.35) * 2.5, 0, 1)
            stroke = body * ends * (0.9 + 0.1 * bristle) * edge_break
            # pooling where the brush set down
            pool = np.exp(-((t - 0.015) / 0.02) ** 2) * (d < 1) * 0.25
            coat = np.maximum(coat, stroke * load) + pool * (1 - coat) * 0.5
        self.coat = np.clip(np.maximum(self.coat, coat), 0, 1.15)
        return self.coat

    # ── 2. things on the paper ──────────────────────────────────────────────
    def lay(self, block, height=0.0):
        """`block` = (H, W) fraction of light the object stops (1 opaque,
        0.4 a feather vane). `height` = px above the paper, which is what
        softens its edge."""
        self.objects.append((np.clip(block, 0, 1).astype(np.float32), float(height)))

    # ── 3. the sun ──────────────────────────────────────────────────────────
    def expose(self, minutes=12.0, sun=(0.35, -0.25), sun_share=0.55,
               sky_spread=0.55, sun_spread=0.04):
        """sun = (dx, dy) shadow offset per px of height (the sun's slant).
        sky_spread: penumbra radius per px of height under the open sky."""
        light = np.ones_like(self.coat)
        sun_l = np.ones_like(self.coat)
        sky_l = np.ones_like(self.coat)
        for block, hgt in self.objects:
            if hgt <= 0.5:
                sun_l *= 1 - block
                sky_l *= 1 - block
                continue
            # a lifted object: its shadow is a blur of its outline, softer
            # under the sky than under the sun. Contact points stay sharper,
            # which the caller models by splitting an object by height.
            r_sky = max(1, int(hgt * sky_spread))
            r_sun = max(1, int(hgt * sun_spread))
            b_sky = lb.blur(block, r_sky)
            b_sun = lb.blur(_shift(block, sun[0] * hgt, sun[1] * hgt), r_sun)
            sky_l *= 1 - np.clip(b_sky, 0, 1)
            sun_l *= 1 - np.clip(b_sun, 0, 1)
        light = sun_share * sun_l + (1 - sun_share) * sky_l
        light = self._fibre_warp(light)
        self.dose = light * minutes
        return self.dose

    def _fibre_warp(self, a, amount=1.6, scale=5.0):
        """Resample through a small noise warp: paper fibres wick the
        sensitizer and break every edge a little. Nearest-pixel, cheap."""
        h, w = a.shape
        ox = (noise.fbm(self.xx, self.yy, scale, self.seed + 81, octaves=2) - 0.5) * 2 * amount
        oy = (noise.fbm(self.xx, self.yy, scale, self.seed + 82, octaves=2) - 0.5) * 2 * amount
        xi = np.clip(np.round(self.xx - 0.5 + ox).astype(int), 0, w - 1)
        yi = np.clip(np.round(self.yy - 0.5 + oy).astype(int), 0, h - 1)
        return lb.blur(a[yi, xi], 1, passes=1)

    # ── 4 + 5. develop ──────────────────────────────────────────────────────
    def develop(self, k=0.22, underwash=0.12, runs=0.10, oxidised=1.0,
                bronze=0.0, paper=PAPER, fibre=0.03):
        rng_seed = self.seed
        xx, yy = self.xx, self.yy
        coat = self.coat
        # the coat soaks unevenly into the fibres
        sink = 0.9 + 0.2 * noise.fbm(xx, yy, 7.0, rng_seed + 41, octaves=2)
        dens = coat * (1 - np.exp(-k * self.dose)) * sink
        # wash runs: the sheet is tilted in the tray, water runs down it
        run = noise.streak(xx, yy, np.pi / 2, 600.0, 9.0, rng_seed + 51)
        dens = dens * (1 - runs * np.clip(run - 0.45, 0, 1) * 2)
        # unexposed sensitizer that didn't wash out
        stain = coat * np.exp(-k * self.dose) ** 2 * underwash
        stain = stain * (0.6 + 0.8 * noise.fbm(xx, yy, 90.0, rng_seed + 61))
        absorb = FRESH + (PRUSSIAN - FRESH) * oxidised
        base = np.asarray(paper, np.float32)
        tex = 1 + fibre * (noise.fbm(xx, yy, 3.0, rng_seed + 71, octaves=2) - 0.5) * 2
        out = base[None, None, :] * tex[:, :, None]
        out = out * np.exp(-absorb[None, None, :] * dens[:, :, None])
        yel = np.asarray(SENSITIZER, np.float32)
        out = out * (1 - stain[:, :, None] * (1 - yel)[None, None, :])
        if bronze > 0:
            b = np.clip(dens - 1.0, 0, 1) * bronze
            out = out * (1 - b[:, :, None]) + b[:, :, None] * np.array([0.32, 0.30, 0.26])
        self.density = dens
        return np.clip(out, 0, 1)
