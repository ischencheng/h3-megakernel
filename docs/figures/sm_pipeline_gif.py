"""Inside one SM: loader -> smem queue -> 8 consumers -> output queue -> storer.

Usage: python3 sm_pipeline_gif.py OUT.gif [--frames DIR t1 t2 ...]
"""
import math
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, SS, FPS = 1256, 760, 2, 25          # 15.7 x 9.5 cm at 80 px/cm
FONT_PATH = "C:/Windows/Fonts/seguisb.ttf"
FONTS = {}


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= b)


def ease(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def lerp(a, b, t):
    return a + (b - a) * t


def hexc(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def bezier(p0, p1, p2, t):
    u = 1 - t
    return (u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1])


WHITE, BLACK = (255, 255, 255), (0, 0, 0)
LABEL_C = (100, 116, 139)
SM_FILL, SM_EDGE = hexc("#F8FAFC"), hexc("#CBD5E1")
GMEM_FILL, GMEM_EDGE = hexc("#F1F5F9"), hexc("#94A3B8")
QUEUE_FILL, QUEUE_EDGE, SLOT_EDGE = WHITE, hexc("#CBD5E1"), hexc("#E2E8F0")
FLOW_C = hexc("#CBD5E1")
GHOST = hexc("#E2E8F0")
SHADOW_C = hexc("#0F172A")
IN_C, OUT_C = hexc("#2563EB"), hexc("#7C3AED")

# style = (fill, border, glow colour, glow alpha)
IDLE = (WHITE, hexc("#CBD5E1"), hexc("#CBD5E1"), 0.0)
LOADING = (hexc("#DBEAFE"), hexc("#3B82F6"), hexc("#3B82F6"), 0.22)
GREEN = (hexc("#DCFCE7"), hexc("#22C55E"), hexc("#22C55E"), 0.26)
YELLOW = (hexc("#FEF9C3"), hexc("#EAB308"), hexc("#FACC15"), 0.2)
STORING = (hexc("#EDE9FE"), hexc("#8B5CF6"), hexc("#8B5CF6"), 0.22)


def blend_style(a, b, t):
    return (mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t), lerp(a[3], b[3], t))


# ---------------------------------------------------------------- layout
CX, CY = W / 2, 290
SMBOX = (40, 36, W - 40, 536)
GMEM = (40, 568, W - 40, 676)
LOADER = (80, CY - 85, 215, CY + 85)
STORER = (W - 215, CY - 85, W - 80, CY + 85)
SLOT, SLOT_GAP, Q_PAD, Q_N = 62, 10, 12, 4
Q_H = Q_N * SLOT + (Q_N - 1) * SLOT_GAP + 2 * Q_PAD
INQ = (257, CY - Q_H / 2, 257 + SLOT + 2 * Q_PAD, CY + Q_H / 2)
OUTQ = (W - INQ[2], INQ[1], W - INQ[0], INQ[3])
CONS, CONS_GAP, N_CONS = 110, 20, 8
GRID_W, GRID_H = 4 * CONS + 3 * CONS_GAP, 2 * CONS + CONS_GAP
CONS_X0, CONS_Y0 = CX - GRID_W / 2, CY - GRID_H / 2
TS_GMEM, TS_SLOT, TS_CONS = 44, 50, 70
G_GAP, G_COLS = 8, 8
G_W = G_COLS * TS_GMEM + (G_COLS - 1) * G_GAP
G_Y0 = (GMEM[1] + GMEM[3]) / 2 - (2 * TS_GMEM + G_GAP) / 2
IN_X0, OUT_X0 = GMEM[0] + 30, GMEM[2] - 30 - G_W


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def slot_center(q, k):
    return ((q[0] + q[2]) / 2, q[1] + Q_PAD + SLOT / 2 + k * (SLOT + SLOT_GAP))


def cons_box(c):
    r, k = divmod(c, 4)
    x, y = CONS_X0 + k * (CONS + CONS_GAP), CONS_Y0 + r * (CONS + CONS_GAP)
    return (x, y, x + CONS, y + CONS)


def gmem_pos(x0, i):
    r, k = divmod(i, G_COLS)
    return (x0 + TS_GMEM / 2 + k * (TS_GMEM + G_GAP), G_Y0 + TS_GMEM / 2 + r * (TS_GMEM + G_GAP))


# ---------------------------------------------------------------- data
N = 16
rng = np.random.RandomState(5)
VIN = rng.rand(N, 4, 4)
VOUT = rng.rand(N, 4, 4)
DUR = rng.uniform(1.3, 2.5, N)


def shade(c, v):
    return mix(mix(c, WHITE, 0.82), mix(c, BLACK, 0.2), v)


IN_GRID = [[[shade(IN_C, v) for v in row] for row in VIN[i]] for i in range(N)]
OUT_GRID = [[[shade(OUT_C, round(v * 3) / 3) for v in row] for row in VOUT[i]] for i in range(N)]


def mix_grid(g1, g2, t):
    return [[mix(a, b, t) for a, b in zip(r1, r2)] for r1, r2 in zip(g1, g2)]


def wave(grid, t, amp):
    """A soft highlight band sweeping slowly across the tile: 'working' without flicker."""
    n = len(grid)
    return [[mix(c, WHITE, amp * (0.5 + 0.5 * math.cos(2 * math.pi * (t * 0.45 - j / n - i / (3 * n)))) ** 6)
             for j, c in enumerate(row)] for i, row in enumerate(grid)]


# ---------------------------------------------------------------- simulation
T_START = 0.7
ISSUE_GAP, LOAD_FLY = 0.16, 0.75
TAKE_FLY, PUSH_FLY = 0.35, 0.35
STORE_GAP, STORE_FLY = 0.16, 0.75


def simulate():
    tiles = [dict() for _ in range(N)]
    in_slots, out_slots = [None] * Q_N, [None] * Q_N
    cons = [dict(tile=None, idle_since=0.0) for _ in range(N_CONS)]
    nxt, last_issue, last_store, stored = 0, -9.0, -9.0, 0
    t, dt = T_START, 0.005
    while stored < N:
        # loader: issue the next tile into the first free input page
        if nxt < N and t - last_issue >= ISSUE_GAP and None in in_slots:
            k = in_slots.index(None)
            in_slots[k] = nxt
            tiles[nxt]["load"] = (t, t + LOAD_FLY, k)
            last_issue, nxt = t, nxt + 1
        # consumers that finished hand their result to the first free output page
        for c, st in enumerate(cons):
            i = st["tile"]
            if i is not None and "push" not in tiles[i] and t >= tiles[i]["cend"] and None in out_slots:
                j = out_slots.index(None)
                out_slots[j] = i
                tiles[i]["push"] = (t, t + PUSH_FLY, j)
                st["tile"], st["idle_since"] = None, t + PUSH_FLY
        # idle consumers pop loaded pages, oldest first
        ready = sorted((tiles[i]["load"][1], k, i) for k, i in enumerate(in_slots)
                       if i is not None and tiles[i]["load"][1] <= t)
        idle = sorted((st["idle_since"], c) for c, st in enumerate(cons)
                      if st["tile"] is None and st["idle_since"] <= t)
        for (_, k, i), (_, c) in zip(ready, idle):
            in_slots[k] = None
            tiles[i]["take"] = (t, t + TAKE_FLY, c)
            tiles[i]["cend"] = t + TAKE_FLY + DUR[i]
            cons[c]["tile"] = i
        # storer: write out the oldest finished page
        if t - last_store >= STORE_GAP:
            outs = sorted((tiles[i]["push"][1], j, i) for j, i in enumerate(out_slots)
                          if i is not None and tiles[i]["push"][1] <= t)
            if outs:
                _, j, i = outs[0]
                out_slots[j] = None
                tiles[i]["store"] = (t, t + STORE_FLY, j)
                last_store, stored = t, stored + 1
        t += dt
    return tiles


TILES = simulate()
T_DONE = max(tl["store"][1] for tl in TILES)
T_END = T_DONE + 1.4
T_LOOP = (T_END - 0.6, T_END)


# ---------------------------------------------------------------- drawing
class Frame:
    def __init__(self):
        self.img = Image.new("RGB", (W * SS, H * SS), WHITE)
        self.d = ImageDraw.Draw(self.img, "RGBA")

    @staticmethod
    def P(x, y):
        return x * SS, y * SS

    def box(self, b):
        return [b[0] * SS, b[1] * SS, b[2] * SS, b[3] * SS]

    def rrect(self, b, r, fill=None, edge=None, width=0, alpha=1.0):
        a = int(255 * alpha)
        self.d.rounded_rectangle(self.box(b), radius=r * SS,
                                 fill=None if fill is None else fill + (a,),
                                 outline=None if edge is None else edge + (a,),
                                 width=max(1, int(round(width * SS))) if edge is not None else 0)

    def glow(self, b, r, color, alpha, spread):
        if alpha <= 0.01:
            return
        x0, y0, x1, y1 = self.box(b)
        m = int(spread * SS * 2.6) + 2
        f = 4
        bw, bh = int(x1 - x0) + 2 * m, int(y1 - y0) + 2 * m
        mask = Image.new("L", (bw // f + 1, bh // f + 1), 0)
        ImageDraw.Draw(mask).rounded_rectangle([m / f, m / f, (bw - m) / f, (bh - m) / f],
                                               radius=r * SS / f, fill=int(255 * clamp(alpha)))
        mask = mask.filter(ImageFilter.GaussianBlur(spread * SS / f)).resize((bw, bh), Image.BILINEAR)
        self.img.paste(Image.new("RGB", (bw, bh), color), (int(x0) - m, int(y0) - m), mask)

    def shadow(self, cx, cy, s, alpha=0.16):
        self.glow((cx - s / 2, cy - s / 2 + 5, cx + s / 2, cy + s / 2 + 5), 4, SHADOW_C, alpha, 6)

    def tile(self, cx, cy, s, grid, edge):
        n = len(grid)
        cw = s / n
        g = cw * 0.08
        x0, y0 = cx - s / 2, cy - s / 2
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                self.d.rectangle(self.box((x0 + j * cw + g, y0 + i * cw + g,
                                           x0 + (j + 1) * cw - g, y0 + (i + 1) * cw - g)), fill=c + (255,))
        self.rrect((x0 - 1.5, y0 - 1.5, x0 + s + 1.5, y0 + s + 1.5), 3, edge=edge, width=2)

    def arrow(self, p0, p1, color, width=2.5, head=9):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        bx, by = p1[0] - ux * head, p1[1] - uy * head
        px, py = -uy, ux
        self.d.line([self.P(*p0), self.P(bx + ux, by + uy)], fill=color + (255,), width=int(width * SS))
        hw = head * 0.6
        self.d.polygon([self.P(*p1), self.P(bx + px * hw, by + py * hw), self.P(bx - px * hw, by - py * hw)],
                       fill=color + (255,))

    def text(self, x, y, s, size, color, anchor="mt"):
        px = int(round(size * SS))
        if px not in FONTS:
            FONTS[px] = ImageFont.truetype(FONT_PATH, px)
        self.d.text(self.P(x, y), s, font=FONTS[px], fill=color + (255,), anchor=anchor)

    def final(self):
        return self.img.resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- state
def activity(t, a, b, ramp=0.15):
    return ease(prog(t, a - 0.1, a + ramp)) * (1 - ease(prog(t, b - 0.1, b + ramp)))


def loader_style(t):
    lvl = max(activity(t, tl["load"][0], tl["load"][1]) for tl in TILES)
    return blend_style(IDLE, LOADING, lvl)


def storer_style(t):
    lvl = max(activity(t, tl["store"][0], tl["store"][1]) for tl in TILES)
    return blend_style(IDLE, STORING, lvl)


def consumer_style(c, t):
    g = y = 0.0
    for tl in TILES:
        if tl["take"][2] != c:
            continue
        te, ce, ps = tl["take"][1], tl["cend"], tl["push"][0]
        g = max(g, activity(t, te, ce))
        if ps > ce + 0.05:
            y = max(y, activity(t, ce, ps))
    return blend_style(blend_style(IDLE, GREEN, g), YELLOW, y)


def tile_state(i, t, fi):
    """Returns (cx, cy, size, grid, edge, flying) or None."""
    tl = TILES[i]
    ls, le, k = tl["load"]
    ts, te, c = tl["take"]
    ce = tl["cend"]
    ps, pe, j = tl["push"]
    ss, se, _ = tl["store"]
    gin, gout = gmem_pos(IN_X0, i), gmem_pos(OUT_X0, i)
    sin_, sout = slot_center(INQ, k), slot_center(OUTQ, j)
    cc = center(cons_box(c))
    if t < ls:
        return (*gin, TS_GMEM, IN_GRID[i], IN_C, False)
    if t < le:
        e = ease(prog(t, ls, le))
        return (*bezier(gin, center(LOADER), sin_, e), lerp(TS_GMEM, TS_SLOT, e), IN_GRID[i], IN_C, True)
    if t < ts:
        return (*sin_, TS_SLOT, IN_GRID[i], IN_C, False)
    if t < te:
        e = ease(prog(t, ts, te))
        return (lerp(sin_[0], cc[0], e), lerp(sin_[1], cc[1], e), lerp(TS_SLOT, TS_CONS, e), IN_GRID[i], IN_C, True)
    if t < ps:
        q = ease(prog(t, te + 0.6 * (ce - te), ce))
        grid = mix_grid(IN_GRID[i], OUT_GRID[i], q)
        if t < ce:
            grid = wave(grid, t - te, 0.45 * (1 - q))
        return (*cc, TS_CONS, grid, mix(IN_C, OUT_C, q), False)
    if t < pe:
        e = ease(prog(t, ps, pe))
        return (lerp(cc[0], sout[0], e), lerp(cc[1], sout[1], e), lerp(TS_CONS, TS_SLOT, e), OUT_GRID[i], OUT_C, True)
    if t < ss:
        return (*sout, TS_SLOT, OUT_GRID[i], OUT_C, False)
    if t < se:
        e = ease(prog(t, ss, se))
        return (*bezier(sout, center(STORER), gout, e), lerp(TS_SLOT, TS_GMEM, e), OUT_GRID[i], OUT_C, True)
    return (*gout, TS_GMEM, OUT_GRID[i], OUT_C, False)


def render(t, fi):
    F = Frame()
    F.rrect(SMBOX, 22, fill=SM_FILL, edge=SM_EDGE, width=2.5)
    F.text(SMBOX[0] + 20, SMBOX[1] + 14, "SM", 30, LABEL_C, anchor="lt")
    F.rrect(GMEM, 16, fill=GMEM_FILL, edge=GMEM_EDGE, width=2.5)
    F.text(CX, GMEM[3] + 10, "Global Memory", 30, LABEL_C)

    # static flow arrows
    lc, sc = center(LOADER), center(STORER)
    F.arrow((lc[0], GMEM[1] - 8), (lc[0], LOADER[3] + 8), FLOW_C)
    F.arrow((LOADER[2] + 8, CY), (INQ[0] - 8, CY), FLOW_C)
    F.arrow((INQ[2] + 8, CY), (CONS_X0 - 8, CY), FLOW_C)
    F.arrow((CONS_X0 + GRID_W + 8, CY), (OUTQ[0] - 8, CY), FLOW_C)
    F.arrow((OUTQ[2] + 8, CY), (STORER[0] - 8, CY), FLOW_C)
    F.arrow((sc[0], STORER[3] + 8), (sc[0], GMEM[1] - 8), FLOW_C)

    # warp boxes with glows
    boxes = [(LOADER, loader_style(t))] + [(cons_box(c), consumer_style(c, t)) for c in range(N_CONS)] + \
            [(STORER, storer_style(t))]
    for b, st in boxes:
        F.glow(b, 16, st[2], st[3], 12)
    for q in (INQ, OUTQ):
        F.rrect(q, 12, fill=QUEUE_FILL, edge=QUEUE_EDGE, width=2)
        for k in range(Q_N):
            x, y = slot_center(q, k)
            F.rrect((x - SLOT / 2 + 4, y - SLOT / 2 + 4, x + SLOT / 2 - 4, y + SLOT / 2 - 4), 6,
                    edge=SLOT_EDGE, width=1.5)
    for b, st in boxes:
        F.rrect(b, 16, fill=st[0], edge=st[1], width=3)
    F.text(lc[0], LOADER[1] - 52, "Loader", 36, LABEL_C)
    F.text(CX, CONS_Y0 - 52, "Consumers", 36, LABEL_C)
    F.text(sc[0], STORER[1] - 52, "Storer", 36, LABEL_C)

    # gmem ghosts: launched inputs and not-yet-written outputs
    for i in range(N):
        tl = TILES[i]
        for pos, show in ((gmem_pos(IN_X0, i), t >= tl["load"][0]), (gmem_pos(OUT_X0, i), t < tl["store"][1])):
            if show:
                x, y = pos
                F.rrect((x - TS_GMEM / 2, y - TS_GMEM / 2, x + TS_GMEM / 2, y + TS_GMEM / 2), 4,
                        edge=GHOST, width=1.5)

    # tiles: resting first, flying on top with shadows
    flying = []
    for i in range(N):
        cx, cy, s, grid, edge, fly = tile_state(i, t, fi)
        if fly:
            flying.append((cx, cy, s, grid, edge))
        else:
            F.tile(cx, cy, s, grid, edge)
    for cx, cy, s, _, _ in flying:
        F.shadow(cx, cy, s)
    for cx, cy, s, grid, edge in flying:
        F.tile(cx, cy, s, grid, edge)
    return F.final()


# ---------------------------------------------------------------- encoding
def encode(frames, out):
    # Global palette: exact white plus 255 colours fit to the non-white pixels, each distinct colour weighted by
    # min(count, cap) so faint glow gradients get entries; then exact nearest-colour mapping per frame.
    def pack(a):
        a = a.reshape(-1, 3).astype(np.uint32)
        return (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]

    def unpack(k):
        return np.stack([(k >> 16) & 255, (k >> 8) & 255, k & 255], axis=1).astype(np.uint8)

    keys = np.concatenate([pack(np.asarray(im)) for im in frames[::5]])
    keys, counts = np.unique(keys[keys != 0xFFFFFF], return_counts=True)
    uniq = unpack(keys)
    sample_px = np.repeat(uniq, np.minimum(counts, 40), axis=0)
    side = int(math.ceil(math.sqrt(len(sample_px))))
    buf = np.full((side * side, 3), sample_px[0], dtype=np.uint8)
    buf[:len(sample_px)] = sample_px
    fitted = Image.fromarray(buf.reshape(side, side, 3)).quantize(colors=255, method=Image.MEDIANCUT, kmeans=3)
    colours = fitted.getpalette()[:255 * 3] + [255, 255, 255]
    table = np.array(colours, dtype=np.int32).reshape(256, 3)
    pframes = []
    for im in frames:
        k, inv = np.unique(pack(np.asarray(im)), return_inverse=True)
        u = unpack(k)
        d = ((u[:, None, :].astype(np.int32) - table[None, :, :]) ** 2).sum(-1)
        p = Image.fromarray(d.argmin(1).astype(np.uint8)[inv].reshape(H, W), "P")
        p.putpalette(colours)
        pframes.append(p)
    pframes[0].save(out, save_all=True, append_images=pframes[1:], duration=1000 // FPS, loop=0,
                    optimize=False, disposal=1)


def main():
    out = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "--frames":
        for ts in sys.argv[4:]:
            t = float(ts)
            render(t, int(t * FPS)).save(f"{sys.argv[3]}/sm_{t:05.2f}.png")
        print("T_END", round(T_END, 2))
        return
    n = int(round(T_END * FPS))
    frames, first = [], None
    for fi in range(n):
        t = fi / FPS
        im = render(t, fi)
        if fi == 0:
            first = im
        lp = ease(prog(t, *T_LOOP))
        if lp > 0:
            im = Image.blend(im, first, lp)
        frames.append(im)
    encode(frames, out)
    print("frames", n, "seconds", round(T_END, 2), "->", out)


if __name__ == "__main__":
    main()
