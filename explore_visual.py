"""
Visualization of a run on a graph G (nodes at G.nodes[v]['pos']).
Unknown nodes grey, known white; d orange, p aqua, s blue; robot red, footprint N_x^h blue.
"""
import io
import json
import math
import os
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter  # noqa: E402
from matplotlib.collections import LineCollection                  # noqa: E402
from matplotlib.lines import Line2D                                # noqa: E402
from matplotlib.patches import Polygon                             # noqa: E402
import matplotlib.patheffects as pe                                # noqa: E402
import networkx as nx                                              # noqa: E402
import numpy as np                                                 # noqa: E402

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#9a978f'
FOG = '#8f8c86'          # unexplored floor / cells
FOG_DOT = '#6c6964'      # nodes inside the fog
FOG_EDGE = '#7c7973'     # edges inside the fog
KNOWN_EDGE = '#c9c6be'
WALL = '#1f1e1c'
ROBOT = '#e34948'
FOOT = '#2a78d6'         # sensing footprint outline
FOOT_FILL = '#cfe0f7'    # sensing footprint fill
OBST = '#5f5c57'         # obstacles
# proposition -> (colour, marker, legend name)
PROP_STYLE = {
    's': ('#2a78d6', 's', 'exit (s)'),
    'p': ('#1baf7a', 'D', 'person (p)'),
    'd': ('#eb6834', 'o', 'lower level (d)'),
}


def _rgb(c):
    return matplotlib.colors.to_rgb(c)


def _mix(a, b, t):
    a, b = _rgb(a), _rgb(b)
    return tuple(t * x + (1 - t) * y for x, y in zip(a, b))


# fixed colour + marker per proposition; other names by hash; overrides in COLOR_FILE
PALETTE = [('#eda100', '^'), ('#e87ba4', 'v'), ('#6250d6', 'P'), ('#008300', 'X'), ('#0f9fb0', 'h'),
           ('#d63a3a', '*'), ('#9c5b2e', 'p'), ('#8a9a1b', '<'), ('#52514e', '>'), ('#c04fd0', 'd')]
FIXED = {'a': 4, 'b': 5, 'c': 0, 'g': 1, 'k': 2, 'o': 3, 'r': 6, 'w': 7, 'e': 8, 'f': 9,
         'h': 3, 'l': 6, 'm': 7, 'n': 9, 'q': 8, 't': 4, 'u': 5, 'v': 2, 'x': 1, 'y': 0, 'z': 3, 'i': 9, 'j': 8}
DEFAULT_STYLE = dict(PROP_STYLE)
PRIORITY = ('s', 'p', 'd')
MAX_EDGES = 60000                        # draw roadmap edges only up to this many
COLOR_FILE = os.path.join(os.path.expanduser('~'), '.config', 'tl-explorer', 'colors.json')


def _load_overrides():
    try:
        with open(COLOR_FILE) as f:
            return {str(k): str(v) for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


OVERRIDES = _load_overrides()


def default_colour(p):
    if p in DEFAULT_STYLE:
        return DEFAULT_STYLE[p][0]
    i = FIXED[p] if p in FIXED else zlib.crc32(p.encode()) % len(PALETTE)
    return PALETTE[i][0]


def _area_groups(polys):
    """Merge touching areas with the same labels: one (props, bbox) per group."""
    items = []
    for o in polys:
        xs, ys = zip(*o['polygon'])
        items.append((frozenset(o['props']), [min(xs), min(ys), max(xs), max(ys)]))
    groups = []
    for props, bb in items:
        merged = True
        cur = [props, list(bb)]
        while merged:
            merged = False
            for g in groups:
                if g[0] == props and not (cur[1][0] > g[1][2] + 1e-6 or g[1][0] > cur[1][2] + 1e-6 or
                                          cur[1][1] > g[1][3] + 1e-6 or g[1][1] > cur[1][3] + 1e-6):
                    cur[1] = [min(cur[1][0], g[1][0]), min(cur[1][1], g[1][1]),
                              max(cur[1][2], g[1][2]), max(cur[1][3], g[1][3])]
                    groups.remove(g)
                    merged = True
                    break
        groups.append(cur)
    return [(g[0], g[1]) for g in groups]


def _ink_on(colour):
    """Black or white text, whichever reads better on this colour."""
    r, g, b = _rgb(colour)
    return '#1f1e1c' if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else 'white'


def register(p, name=None):
    if p not in PROP_STYLE:
        if p in DEFAULT_STYLE:
            PROP_STYLE[p] = DEFAULT_STYLE[p]
        else:
            i = FIXED[p] if p in FIXED else zlib.crc32(p.encode()) % len(PALETTE)
            PROP_STYLE[p] = (PALETTE[i][0], PALETTE[i][1], name or p)
        if p in OVERRIDES:
            PROP_STYLE[p] = (OVERRIDES[p],) + PROP_STYLE[p][1:]
    return PROP_STYLE[p]


def set_colour(p, colour=None):
    """Set the colour of p (None = default) and save it."""
    register(p)
    if colour is None:
        OVERRIDES.pop(p, None)
        colour = default_colour(p)
    else:
        OVERRIDES[p] = colour
    PROP_STYLE[p] = (colour,) + PROP_STYLE[p][1:]
    try:
        os.makedirs(os.path.dirname(COLOR_FILE), exist_ok=True)
        with open(COLOR_FILE, 'w') as f:
            json.dump(OVERRIDES, f, indent=1)
    except OSError:
        pass


for _p in list(PROP_STYLE):
    PROP_STYLE.pop(_p)
    register(_p)


def prio(p):
    return (PRIORITY.index(p) if p in PRIORITY else len(PRIORITY), p)


def _area(poly):
    return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
               for i in range(len(poly))) / 2


def _main_prop(props):
    if not props:
        return None
    p = min(props, key=prio)
    register(p)
    return p


def prop_kinds(nodes, labels):
    """Area-like and point-like props (point-like: on at most max(3, 4% of the nodes))."""
    from collections import Counter
    cnt = Counter(p for v in nodes for p in labels.get(v, ()))
    for p in cnt:
        register(p)
    lim = max(3, 0.04 * len(nodes))
    order = sorted(cnt, key=prio)
    return [p for p in order if cnt[p] > lim], [p for p in order if cnt[p] <= lim]


class _Scene:
    """Artists for one panel; update() repaints in place."""

    def __init__(self, ax, G, true_labels, result, meta, grid, h, task, sensor=None, plain_nodes=False):
        self.ax, self.G, self.L, self.r, self.task, self.h = ax, G, true_labels, result, task, h
        self.plain = plain_nodes and not grid          # graph: roadmap nodes white
        self.sensor = sensor
        self.nodes = list(G.nodes)
        self.idx = {v: i for i, v in enumerate(self.nodes)}
        self.pos = {v: G.nodes[v]['pos'] for v in self.nodes}
        xs = [p[0] for p in self.pos.values()]
        ys = [p[1] for p in self.pos.values()]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1)
        n = len(self.nodes)
        # marker sizes (points^2) scale with node spacing
        fig_w_pt = ax.figure.get_size_inches()[0] * 72 * ax.get_position().width
        if grid or n < 2:
            spacing = 1.0
        else:                                          # median nearest-neighbour distance
            from scipy.spatial import cKDTree
            pts = np.array([self.pos[v] for v in self.nodes])
            dd, _ = cKDTree(pts).query(pts, k=2)
            spacing = float(np.median(dd[:, 1])) or 0.85
        cell_pt = fig_w_pt * spacing / (max(xs) - min(xs) + 1.2)
        self.s_known = (cell_pt * (0.92 if grid else 0.42)) ** 2
        self.s_fog = self.s_known * (1.0 if grid else 0.55)
        self.s_lab = self.s_known * (1.0 if grid else 2.4 if n < 3000 else 7.0)
        self.ring = 1.8 if n < 3000 else 0.9
        self.s_obj = max(self.s_known * 2.2, 95.0)    # fits a 2-letter label
        self.grid = grid
        ax.set_facecolor(SURFACE)
        ax.set_aspect('equal')
        ax.axis('off')
        pad = 0.8 if not grid else 0.6
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)

        # floor raster: each pixel takes the state of its nearest node in the same room
        self.floor = None
        if not grid and meta and meta.get('rooms'):
            self._build_floor(ax, meta, true_labels)
        if meta and meta.get('outlines'):
            segs = [o['segment'] for o in meta['outlines']]
            cols = [_mix(register(_main_prop(o['props']))[0], INK, 0.75) for o in meta['outlines']]
            ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.1, zorder=2.5))
        if meta:
            for room in meta['rooms']:
                if n < 1500 and room['name']:
                    rx, ry = zip(*room['polygon'])
                    lx, ly = room.get('label_at', ((min(rx) + max(rx)) / 2, max(ry) - 0.25))
                    ax.text(lx, ly, room['name'], ha='center', va='top', fontsize=6.5, color=INK2, zorder=10,
                            path_effects=[pe.withStroke(linewidth=2, foreground='white')])
            ax.add_collection(LineCollection(meta['walls'], colors=WALL, linewidths=1.8 if n < 3000 else 1.1,
                                             capstyle='round', zorder=8))

        # edges (no self-loops); not drawn above MAX_EDGES
        self.edges = [(u, v) for u, v in G.edges if u < v]
        if len(self.edges) > MAX_EDGES:
            self.edges = []
        self.ecol = LineCollection([(self.pos[u], self.pos[v]) for u, v in self.edges],
                                   linewidths=0.45 if n < 3000 else 0.3, zorder=1)
        if not grid and self.edges:
            ax.add_collection(self.ecol)

        # footprint, nodes, labelled overlays
        if grid:   # grid: sensed cells tinted and outlined
            self.foot = ax.scatter([], [], marker='s', color=FOOT_FILL, linewidths=0, zorder=3.5)
            self.foot_line = LineCollection([], colors=FOOT, linewidths=2.4, capstyle='round', zorder=4.5)
            ax.add_collection(self.foot_line)
        # graph: sensed nodes get a blue outline
        base_marker = 's' if grid else 'o'
        self.base = ax.scatter(xs, ys, marker=base_marker, zorder=3, linewidths=0.5)
        self.area_props, self.point_props = prop_kinds(self.nodes, true_labels)
        self.lab_nodes = {p: [] for p in self.point_props}
        for v in self.nodes:                           # one marker per node: its first point prop
            pp = [q for q in self.point_props if q in true_labels.get(v, ())]
            if pp:
                self.lab_nodes[pp[0]].append(v)
        self.lab_sc = {}
        for p, vs in self.lab_nodes.items():
            col, mk, _ = PROP_STYLE[p]
            # graph: objects as circles
            self.lab_sc[p] = ax.scatter([self.pos[v][0] for v in vs], [self.pos[v][1] for v in vs],
                                        marker=mk if grid else 'o',
                                        s=self.s_lab * 0.45 if grid else self.s_obj, zorder=5,
                                        linewidths=1.0)

        # proposition letters, faded while unexplored
        self.ann = []
        fs = max(4.0, min(9.0, cell_pt * (0.42 if grid else 0.9)))
        if grid:
            for v in self.nodes:
                lab = set(true_labels.get(v, ())) - {'obstacle'}          # obstacles: dark cell, no text
                if lab:
                    p = _main_prop(lab)
                    self.ann.append((v, ax.text(*self.pos[v], ','.join(sorted(lab)), ha='center', va='center',
                                                fontsize=fs if len(lab) == 1 else fs * 0.75, zorder=5.5,
                                                color=_ink_on(PROP_STYLE[p][0]), fontweight='bold')))
        else:
            for p, vs in self.lab_nodes.items():
                for v in vs:
                    self.ann.append((v, ax.text(*self.pos[v], p, ha='center', va='center', fontsize=max(fs * 0.8, 6.5),
                                                zorder=5.5, color=_ink_on(PROP_STYLE[p][0]), fontweight='bold')))
            for props, (x0_, y0_, x1_, y1_) in _area_groups([r_ for r_ in (meta or {}).get('rooms', [])
                                                             if r_.get('props')] + list((meta or {}).get('regions', []))):
                p = _main_prop(props)
                inside = frozenset(v for v in self.nodes if x0_ - 1e-6 <= self.pos[v][0] <= x1_ + 1e-6
                                   and y0_ - 1e-6 <= self.pos[v][1] <= y1_ + 1e-6 and set(props) & set(true_labels.get(v, ())))
                self.ann.append((inside, ax.text((x0_ + x1_) / 2, (y0_ + y1_) / 2, ','.join(sorted(props)),
                                               ha='center', va='center', fontsize=fs * 1.1, zorder=2.7, alpha=0.75,
                                               color=_mix(PROP_STYLE[p][0], INK, 0.45), fontweight='bold')))

        # hidden obstacles / objects: what exists at step k
        self.dyn = any(e.get('graph') for e in result['hist'])
        self.added_at, self.removed_at, self.cut_at, self.obs_at, self.piece_at = {}, {}, {}, {}, {}
        for j, e in enumerate(result['hist']):
            for c in e.get('graph', ()):
                for v in c['added']:
                    self.added_at.setdefault(v, j)
                for v in c['removed']:
                    self.removed_at.setdefault(v, j)
                for a_, b_ in c['removed_edges']:
                    self.cut_at.setdefault((min(a_, b_), max(a_, b_)), j)
                for i in c['obstacles']:
                    self.obs_at.setdefault(i, j)
                for i, ks in c.get('pieces', ()):
                    for kk in ks:
                        self.piece_at.setdefault((i, kk), j)
        self.obs_patches = []
        for i, o in enumerate((meta or {}).get('obstacles', [])):
            hid = bool(o.get('hidden'))
            patch = Polygon(o['polygon'], closed=True, facecolor=OBST, edgecolor=WALL, lw=1.0,
                            ls=(0, (3, 2)) if hid else '-', fill=not hid, zorder=2.6)
            ax.add_patch(patch)
            self.obs_patches.append((i, hid, patch))
        # seen pieces of hidden outlines
        self.piece_keys, segs = [], []
        if self.piece_at:
            from world import obstacle_pieces
            for i, o in enumerate((meta or {}).get('obstacles', [])):
                if o.get('hidden'):
                    for kk, sg in enumerate(obstacle_pieces(o['polygon'])):
                        self.piece_keys.append((i, kk))
                        segs.append(sg)
        self.n_pieces = {}
        for i, kk in self.piece_keys:
            self.n_pieces[i] = self.n_pieces.get(i, 0) + 1
        self.piece_col = LineCollection(segs, linewidths=2.4, capstyle='round', zorder=8.5)
        if segs:
            ax.add_collection(self.piece_col)
        for o in ([] if self.plain else (meta or {}).get('hidden_objects', [])):   # true place
            col = register(_main_prop(o['props']))[0]
            ax.scatter([o['at'][0]], [o['at'][1]], s=self.s_obj, facecolors='none', edgecolors=[col],
                       linewidths=1.2, linestyles='--', zorder=4.5)
            ax.text(o['at'][0], o['at'][1], _main_prop(o['props']), ha='center', va='center', fontsize=6.5,
                    color=col, alpha=0.8, fontweight='bold', zorder=4.6)  # not found yet: dashed

        # trail, plan, robot, start
        self.trail = LineCollection([], colors=[], linewidths=1.8 if n < 3000 else 1.3, capstyle='round', zorder=6)
        ax.add_collection(self.trail)
        self.plan, = ax.plot([], [], ls=(0, (2.5, 2)), color=INK, lw=1.1, alpha=0.8, zorder=6)
        self.target, = ax.plot([], [], 'X', ms=10, color=INK, mec='white', mew=0.8, zorder=7)   # next frontier
        x0 = self.pos[result['traj'][0]]
        ax.plot(*x0, marker='o', ms=9, mfc='white', mec=INK, mew=1.5, zorder=7)
        self.robot, = ax.plot([], [], 'o', ms=13 if grid else 9, color=ROBOT, mec='white', mew=2, zorder=9)

    def _build_floor(self, ax, meta, labels):
        from matplotlib.path import Path
        from scipy.spatial import cKDTree
        rooms = sorted(meta['rooms'], key=lambda r_: abs(_area(r_['polygon'])))     # innermost first
        allp = [p for r_ in rooms for p in r_['polygon']]
        x0, x1 = min(p[0] for p in allp), max(p[0] for p in allp)
        y0, y1 = min(p[1] for p in allp), max(p[1] for p in allp)
        res = min(20.0, (1.6e6 / max((x1 - x0) * (y1 - y0), 1e-6)) ** 0.5)          # pixels per metre
        nx_, ny_ = max(int((x1 - x0) * res), 2), max(int((y1 - y0) * res), 2)
        gx = x0 + (np.arange(nx_) + 0.5) * (x1 - x0) / nx_
        gy = y0 + (np.arange(ny_) + 0.5) * (y1 - y0) / ny_
        PX, PY = np.meshgrid(gx, gy)
        pts = np.column_stack([PX.ravel(), PY.ravel()])
        N = len(self.nodes)
        near = np.full(len(pts), N)                     # N = no node
        inside = np.zeros(len(pts), dtype=bool)
        by_room = {}
        for v in self.nodes:
            by_room.setdefault(self.G.nodes[v].get('room'), []).append(self.idx[v])

        def in_poly(poly, cand):
            xs_, ys_ = zip(*poly)
            box = (pts[cand, 0] >= min(xs_)) & (pts[cand, 0] <= max(xs_)) & (pts[cand, 1] >= min(ys_)) & (pts[cand, 1] <= max(ys_))
            sub = cand[box]
            return sub[Path(poly).contains_points(pts[sub])]
        free = np.arange(len(pts))
        room_px = np.full(len(pts), -1)
        self.room_index = {}
        for ri, room in enumerate(rooms):              # assign pixels to the innermost room
            self.room_index[room['name']] = ri
            hit = in_poly(room['polygon'], free)
            if len(hit) == 0:
                continue
            inside[hit] = True
            room_px[hit] = ri
            ids = by_room.get(room['name'], [])
            if ids:
                P = np.array([self.pos[self.nodes[k]] for k in ids])
                _, nn = cKDTree(P).query(pts[hit])
                near[hit] = np.array(ids)[nn]
            mask = np.ones(len(pts), dtype=bool)
            mask[hit] = False
            free = free[mask[free]]
        # area colours; first prop by priority wins
        prop_px = np.full(len(pts), -1)
        plist = []
        areas = [r_ for r_ in meta['rooms'] if r_.get('props')] + list(meta.get('regions', []))
        for poly_obj in areas:
            p = _main_prop(poly_obj['props'])
            if p not in plist:
                plist.append(p)
        order = sorted(plist, key=prio)
        for poly_obj in areas:
            p = _main_prop(poly_obj['props'])
            hit = in_poly(poly_obj['polygon'], np.arange(len(pts)))
            k = order.index(p)
            cur = prop_px[hit]
            prop_px[hit] = np.where((cur < 0) | (cur > k), k, cur)
        fog = np.tile(np.array(_rgb(FOG)), (len(pts), 1))
        lit = np.ones((len(pts), 3))
        for k, p in enumerate(order):
            m = prop_px == k
            if not self.plain:                         # knowledge views: unexplored = plain grey
                fog[m] = _mix(PROP_STYLE[p][0], FOG, 0.30)
            lit[m] = _mix(PROP_STYLE[p][0], '#ffffff', 0.22)
        sh = (ny_, nx_)
        img = ax.imshow(np.zeros(sh + (4,)), extent=(x0, x1, y0, y1), origin='lower', interpolation='nearest',
                        zorder=0.4)
        self.floor = (img, near.reshape(sh), fog.reshape(sh + (3,)), lit.reshape(sh + (3,)),
                      inside.reshape(sh).astype(float))
        # geometry for the metric sensing disc
        self.px_grid = (gx, gy, pts, room_px, sh)
        self.disc_cache = {}
        self.revealed = np.zeros(len(pts), dtype=bool)
        self.revealed_k = -1
        self.cur_disc = np.zeros(len(pts), dtype=bool)
        r_s = getattr(self.sensor, 'r', None)
        self.metric = self.sensor is not None and getattr(self.sensor, 'mode', 'hops') in ('path', 'euclid', 'cone', 'sight')
        self.cone = getattr(self.sensor, 'mode', None) == 'cone' or getattr(self.sensor, 'directional', False)
        if self.metric:                                # outline of the sensing range
            from matplotlib.patches import Circle
            from matplotlib.patches import Wedge
            if self.cone:                              # wedge facing the last move
                self.range_circle = Wedge((0, 0), r_s, 0, self.sensor.fov, fill=False, ec=FOOT, lw=1.3,
                                          ls=(0, (4, 2)), zorder=7.5)
            else:
                self.range_circle = Circle((0, 0), r_s, fill=False, ec=FOOT, lw=1.3, ls=(0, (4, 2)), zorder=7.5)
            ax.add_patch(self.range_circle)

    def _disc(self, x, heading=None):
        """Pixel indices sensed from x; 'cone' keeps +-fov/2 around the heading."""
        if self.cone:
            if heading is None:                        # start: 360 deg look
                return self._disc_full(x)
            key = (x, round(heading, 6))
            if key not in self.disc_cache:
                full = self._disc_full(x)
                gx, gy, pts, room_px, sh = self.px_grid
                cx, cy = self.pos[x]
                P = pts[full]
                d = (np.arctan2(P[:, 1] - cy, P[:, 0] - cx) - heading + np.pi) % (2 * np.pi) - np.pi
                self.disc_cache[key] = full[np.abs(d) <= np.radians(self.sensor.fov) / 2]
            return self.disc_cache[key]
        return self._disc_full(x)

    def _disc_full(self, x):
        if ('full', x) in self.disc_cache:
            return self.disc_cache[('full', x)]
        gx, gy, pts, room_px, sh = self.px_grid
        r = self.sensor.r + 0.75 * (gx[1] - gx[0])      # one-pixel tolerance
        cx, cy = self.pos[x]
        i0, i1 = np.searchsorted(gx, cx - r), np.searchsorted(gx, cx + r)
        j0, j1 = np.searchsorted(gy, cy - r), np.searchsorted(gy, cy + r)
        jj, ii = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1), indexing='ij')
        flat = (jj * sh[1] + ii).ravel()
        flat = flat[room_px[flat] >= 0]
        P = pts[flat]
        if self.sensor.mode == 'sight':                # line of sight
            ok = self.sensor.visible((cx, cy), P, None)
        elif self.sensor.mode == 'euclid':
            ok = np.hypot(P[:, 0] - cx, P[:, 1] - cy) <= r
        else:
            Gd = getattr(self.sensor, 'G', None) or self.G         # repaired graph (hidden obstacles)
            if x not in Gd:
                Gd = self.G
            reach = nx.single_source_dijkstra_path_length(Gd, x, cutoff=self.sensor.r + 1e-9, weight='weight')
            best = np.full(len(flat), np.inf)
            for v, dv in reach.items():
                rv = self.room_index.get(self.G.nodes[v].get('room'), -2)
                m = room_px[flat] == rv
                if m.any():
                    vx, vy = self.pos[v]
                    best[m] = np.minimum(best[m], dv + np.hypot(P[m, 0] - vx, P[m, 1] - vy))
            ok = best <= r
        out = flat[ok]
        self.disc_cache[('full', x)] = out
        return out

    def _alive(self, v, k):
        return self.added_at.get(v, -1) <= k < self.removed_at.get(v, 10 ** 9)

    def _edge_alive(self, u, v, k):
        return self._alive(u, k) and self._alive(v, k) and self.cut_at.get((min(u, v), max(u, v)), 10 ** 9) > k

    def _base_prop(self, v):
        lab = self.L.get(v, ())
        for q in self.area_props:
            if q in lab:
                return q
        return _main_prop(lab)

    def _area_of(self, v):
        lab = self.L.get(v, ())
        return next((q for q in self.area_props if q in lab), None)

    def _hint(self, v):
        p = self._base_prop(v)
        if self.grid:
            return _mix(PROP_STYLE[p][0], FOG, 0.30) if p else _rgb(FOG)
        return _mix(PROP_STYLE[p][0], FOG_DOT, 0.45) if p else _rgb(FOG_DOT)

    def update(self, known, k, new=()):
        r, G = self.r, self.G
        fc, ec, sz = [], [], []
        for v in self.nodes:
            p = self._base_prop(v)
            if v in known:
                fc.append(_rgb(PROP_STYLE[p][0]) if (p and not self.plain) else (1, 1, 1))
                ec.append(_rgb(MUTED) if not self.grid else _rgb('#dcd9d2'))
                sz.append(self.s_known)
            else:
                hint = _rgb(FOG_DOT) if self.plain else self._hint(v)
                fc.append(hint)
                ec.append(hint if not self.grid else _rgb('#827f79'))
                sz.append(self.s_fog)
        if self.dyn:                                   # nodes not (yet / any more) in the roadmap
            for v in self.nodes:
                if not self._alive(v, k):
                    sz[self.idx[v]] = 0
        self.base.set_facecolors(fc)
        self.base.set_edgecolors(ec)
        self.base.set_sizes(sz)
        if self.piece_keys:
            seen = [self.piece_at.get(key, 10 ** 9) <= k for key in self.piece_keys]
            self.piece_col.set_colors([(*_rgb(WALL), 1.0) if sn else (0, 0, 0, 0) for sn in seen])
            n_seen = {}
            for key, sn in zip(self.piece_keys, seen):
                n_seen[key[0]] = n_seen.get(key[0], 0) + sn
        for v, txt in self.ann:                        # letters: full once explored, faded before
            if isinstance(v, frozenset):               # area: knowledge views show it once seen
                txt.set_visible(not self.plain or bool(v & known))
            elif v is not None:
                txt.set_alpha(1.0 if v in known else 0.35)
                if self.dyn or self.plain:
                    txt.set_visible(self._alive(v, k) and (not self.plain or v in known))
        for i, hid, patch in self.obs_patches:
            if hid:
                if self.piece_keys:                    # filled once the whole outline is seen
                    found = n_seen.get(i, 0) == self.n_pieces.get(i, -1)
                else:
                    found = self.obs_at.get(i, 10 ** 9) <= k
                patch.set_fill(found)
                patch.set_linestyle('-' if found else (0, (3, 2)))
                patch.set_visible(found or not self.plain)   # knowledge views: hidden until seen
        for p, vs in self.lab_nodes.items():
            col = PROP_STYLE[p][0]
            self.lab_sc[p].set_facecolors([_rgb(col) if v in known else _mix(col, FOG, 0.40) for v in vs])
            # ring in the area colour if inside a labelled area
            self.lab_sc[p].set_edgecolors([_rgb(PROP_STYLE[self._area_of(v)][0]) if self._area_of(v) and v in known
                                           else (_rgb(INK) if v in known else _mix(col, FOG, 0.40)) for v in vs])
            self.lab_sc[p].set_linewidths([self.ring if self._area_of(v) else 0.8 for v in vs])
            if self.dyn or self.plain:                 # knowledge views: an object appears once known
                self.lab_sc[p].set_sizes([self.s_obj if (self._alive(v, k) and (not self.plain or v in known))
                                          else 0 for v in vs])
        if not self.grid:
            if self.edges:
                self.ecol.set_colors([(0, 0, 0, 0) if self.dyn and not self._edge_alive(u, v, k) else
                                      KNOWN_EDGE if (u in known and v in known) else FOG_EDGE for u, v in self.edges])
            if self.floor is not None:
                img, near, fog, lit, inside = self.floor
                rgba = np.zeros(near.shape + (4,))
                if self.metric:
                    # explored floor = union of the sensing discs so far
                    if k < self.revealed_k:
                        self.revealed[:] = False
                        self.revealed_k = -1
                    for j in range(self.revealed_k + 1, k + 1):
                        # multi-robot: all sensing events known to this robot at step j
                        for xx, hh in r['hist'][j].get('looks') or [(r['hist'][j]['x'], r['hist'][j].get('h'))]:
                            self.revealed[self._disc(xx, hh)] = True
                    self.revealed_k = k
                    cur = np.zeros(self.revealed.shape, dtype=bool)
                    cur[self._disc(r['hist'][k]['x'], r['hist'][k].get('h'))] = True
                    on = self.revealed.reshape(near.shape)
                    col = np.where(on[..., None], lit, fog)
                    c2 = cur.reshape(near.shape)
                    if not getattr(self, 'no_focus', False):       # team view: no single-robot highlight
                        col[c2] = 0.55 * col[c2] + 0.45 * np.array(_rgb(FOOT_FILL))   # current range, light blue
                    rgba[..., :3] = col
                    self.range_circle.center = self.pos[r['hist'][k]['x']]
                    if self.cone:                      # start: full circle, then the wedge
                        hk = r['hist'][k].get('h')
                        a = np.degrees(hk) if hk is not None else 0.0
                        half = self.sensor.fov / 2 if hk is not None else 180.0
                        self.range_circle.set_theta1(a - half)
                        self.range_circle.set_theta2(a + half)
                else:
                    kn = np.zeros(len(self.nodes) + 1, dtype=bool)    # last slot: 'no node' = never known
                    kn[[self.idx[v] for v in known if v in self.idx]] = True
                    rgba[..., :3] = np.where(kn[near][..., None], lit, fog)
                rgba[..., 3] = inside
                img.set_data(rgba)

        e = r['hist'][k]
        x = e['x']
        try:
            if getattr(self, 'no_focus', False):
                raise KeyError('team view')
            foot = set(self.sensor(x, e.get('h'))) if self.sensor is not None else \
                set(nx.single_source_shortest_path_length(G, x, cutoff=self.h))
        except (KeyError, IndexError, nx.NodeNotFound):
            foot = set()                               # x was removed later by a repair
        if self.grid:
            free = [v for v in foot if not self.L.get(v)]
            self.foot.set_offsets(np.array([self.pos[v] for v in free]).reshape(-1, 2))
            self.foot.set_sizes([self.s_known] * len(free))
            # a cell spans centre +- 0.5
            cells = {(int(round(self.pos[v][0])), int(round(self.pos[v][1]))) for v in foot}
            segs = []
            for (cx, cy) in cells:
                x0, x1, y0, y1 = cx - 0.5, cx + 0.5, cy - 0.5, cy + 0.5
                if (cx - 1, cy) not in cells: segs.append([(x0, y0), (x0, y1)])
                if (cx + 1, cy) not in cells: segs.append([(x1, y0), (x1, y1)])
                if (cx, cy - 1) not in cells: segs.append([(x0, y0), (x1, y0)])
                if (cx, cy + 1) not in cells: segs.append([(x0, y1), (x1, y1)])
            self.foot_line.set_segments(segs)
        else:
            fv = [v for v in self.nodes if v in foot]
            ec = self.base.get_edgecolors()
            lw = np.full(len(self.nodes), 0.5)
            ec = np.array(ec if len(ec) == len(self.nodes) else [ec[0]] * len(self.nodes), dtype=float)
            for v in fv:                               # sensed: blue outline
                ec[self.idx[v]] = (*_rgb(FOOT), 1.0)
                lw[self.idx[v]] = 1.5 if len(self.nodes) < 3000 else 1.0
            self.base.set_edgecolors(ec)
            self.base.set_linewidths(lw)

        pts = [self.pos[v] for v in r['traj'][:k + 1]]
        segs = list(zip(pts[:-1], pts[1:]))
        n = len(segs)
        self.trail.set_segments(segs)
        self.trail.set_colors([(*_rgb(INK), 0.18 + 0.72 * (i + 1) / n) for i in range(n)] if n else [])
        self.robot.set_data([pts[-1][0]], [pts[-1][1]])

        # dashed line: rest of the current plan, or the next one at its start
        di = e.get('plan')
        path = None
        self.cur_dec = None                            # decision whose plan this frame shows
        if di is not None and di >= 0:
            pth = r['decisions'][di]['path']
            j = pth.index(x) if x in pth else 0
            if len(pth) - j >= 2:
                path = pth[j:]
                self.cur_dec = di
        if path is None:
            nxt = (di + 1) if di is not None and di >= 0 else 0
            decs = r['decisions']
            if nxt < len(decs) and decs[nxt]['at'] == x and len(decs[nxt]['path']) >= 2:
                path = decs[nxt]['path']
                self.cur_dec = nxt
        if path is not None:
            rest = [self.pos[v] for v in path]
            self.plan.set_data([p[0] for p in rest], [p[1] for p in rest])
            tgt = self.pos[path[-1]]
            self.target.set_data([tgt[0]], [tgt[1]])
        else:
            self.plan.set_data([], [])
            self.target.set_data([], [])
        return self


def _caption(r, k, known_frac, task):
    e = r['hist'][k]
    q = e['q']
    tag = ''
    if task is not None and q in task.commit_states:
        tag = '  ·  commit state'
    if task is not None and q in task.accepting_states:
        tag = '  ·  task satisfied'
    what = {'start': 'start', 'to frontier': 'exploring → frontier', 'accepting path': 'executing accepting path',
            'turning to look': 'turning to look'}[e['event']]
    return f"step {k}   {what}   DFA {q}{tag}   ·   {100 * known_frac:.0f}% known"


def _legend(fig, grid, y=0.01, G=None, labels=None, extra=(), max_cols=None):
    """Legend for the propositions on this map."""
    if G is not None and labels is not None:
        area, point = prop_kinds(list(G.nodes), labels)
    else:
        area, point = ['d'], ['p', 's']
    h = [Line2D([], [], marker='o', ls='', ms=8, color=ROBOT, mec='white', mew=1.5, label='robot'),
         Line2D([], [], marker='o', ls='', ms=8, mfc='white', mec=INK, mew=1.3, label='start'),
         Line2D([], [], marker='s', ls='', ms=9, mfc='white', mec='#c9c6be', label='explored'),
         Line2D([], [], marker='s', ls='', ms=9, mfc=FOG, mec=FOG, label='unexplored')]
    h += [Line2D([], [], marker='s', ls='', ms=8, mfc=PROP_STYLE[p][0], mec=MUTED, label=PROP_STYLE[p][2])
          for p in area]
    h += [Line2D([], [], marker=PROP_STYLE[p][1] if grid else 'o', ls='', ms=7, mfc=PROP_STYLE[p][0], mec=INK,
                 label=PROP_STYLE[p][2]) for p in point]
    h += [(Line2D([], [], marker='s', ls='', ms=10, mfc=FOOT_FILL, mec=FOOT, mew=1.8, label='sensed now') if grid
           else Line2D([], [], marker='o', ls='', ms=7, mfc='white', mec=FOOT, mew=1.5, label='sensed node')),
          Line2D([], [], ls=(0, (2.5, 2)), color=INK, lw=1.1, label='plan'),
          Line2D([], [], marker='X', ls='', ms=7, color=INK, mec='white', mew=0.6, label='next frontier')]
    if not grid:
        h.insert(-1, Line2D([], [], marker='o', ls='', ms=13, mfc=FOOT_FILL, mec=FOOT, mew=1.2, label='sensing range'))
    h += list(extra)
    ncol = len(h) if len(h) <= 8 else math.ceil(len(h) / 2)       # long legends wrap to 2 rows
    if max_cols:                                                    # narrow figures: more rows
        ncol = min(ncol, max_cols)
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=7.5,
               frameon=False, handletextpad=0.3, columnspacing=1.0, labelcolor=INK2)


def _fig_size(G, width):
    xs = [G.nodes[v]['pos'][0] for v in G.nodes]
    ys = [G.nodes[v]['pos'][1] for v in G.nodes]
    aspect = (max(ys) - min(ys) + 1.6) / (max(xs) - min(xs) + 1.6)
    return width, width * aspect, aspect


def animate(G, true_labels, result, out_path, meta=None, task=None, h=3, grid=False,
            title='', width=8.0, fps=8, max_frames=200, dpi=90, sensor=None):
    """GIF/MP4, one frame per step (subsampled to <= max_frames)."""
    w, hgt, _ = _fig_size(G, width)
    fig = plt.figure(figsize=(w, hgt + 0.9), facecolor=SURFACE)
    ax = fig.add_axes([0.01, 0.09, 0.98, 0.98 * hgt / (hgt + 0.9) - 0.04])
    sc = _Scene(ax, G, true_labels, result, meta, grid, h, task, sensor)
    fig.text(0.5, 0.985, title, ha='center', va='top', fontsize=10, color=INK, weight='bold')
    cap = fig.text(0.5, 0.985 - 0.32 / (hgt + 0.9), '', ha='center', va='top', fontsize=8.5, color=INK2)
    _legend(fig, grid, G=G, labels=true_labels)
    n = len(result['hist'])
    stride = max(1, math.ceil(n / max_frames))
    frames = list(range(0, n, stride))
    if frames[-1] != n - 1:
        frames.append(n - 1)
    frames += [n - 1] * (2 * fps)
    known = set()
    last = [-1]
    N = G.number_of_nodes()

    def update(k):
        for j in range(last[0] + 1, k + 1):
            known.update(result['hist'][j]['new'])
        last[0] = max(last[0], k)
        sc.update(known, k)
        cap.set_text(_caption(result, k, len(known) / N, task))
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    writer = PillowWriter(fps=fps) if out_path.endswith('.gif') else FFMpegWriter(fps=fps)
    anim.save(out_path, writer=writer, dpi=dpi, savefig_kwargs=dict(facecolor=SURFACE))
    plt.close(fig)


def snapshots(G, true_labels, result, out_path, steps, meta=None, task=None, h=3, grid=False,
              title='', panel_width=4.6, dpi=130, sensor=None):
    """Panels at the given steps (paper Fig. 5)."""
    _, _, aspect = _fig_size(G, 1)
    ncol = len(steps) if (aspect > 0.75 or G.number_of_nodes() < 600) else 2
    nrow = math.ceil(len(steps) / ncol)
    pw = panel_width if ncol > 2 else panel_width * 1.6
    ph = pw * aspect
    fig = plt.figure(figsize=(pw * ncol, (ph + 0.45) * nrow + 0.9), facecolor=SURFACE)
    H = (ph + 0.45) * nrow + 0.9
    N = G.number_of_nodes()
    for i, k in enumerate(steps):
        rr, cc = divmod(i, ncol)
        bottom = 0.55 / H + (nrow - 1 - rr) * (ph + 0.45) / H
        ax = fig.add_axes([cc / ncol + 0.005, bottom, 1 / ncol - 0.01, ph / H])
        known = set()
        for e in result['hist'][:k + 1]:
            known.update(e['new'])
        _Scene(ax, G, true_labels, result, meta, grid, h, task, sensor).update(known, k)
        ax.set_title(_caption(result, k, len(known) / N, task), fontsize=7.5, color=INK2, pad=3)
    fig.text(0.5, 1 - 0.12 / H, title, ha='center', va='top', fontsize=11, color=INK, weight='bold')
    _legend(fig, grid, y=0.0, G=G, labels=true_labels)
    fig.savefig(out_path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
