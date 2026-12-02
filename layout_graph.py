"""
Layout (JSON, metres: rooms, doors, regions, objects) -> weighted TS G (Def. 1) + labels L.
Poisson-disk nodes, edges up to `radius` not crossing walls, split at region boundaries.
"""
import json
import math

import numpy as np
import random

import networkx as nx

EPS = 1e-9


# ── geometry ──────────────────────────────────────────────────────────────────
def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def point_in_polygon(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xin > x:
                inside = not inside
    return inside


def seg_cross_t(p, q, a, b):
    """t in [0,1] along p->q where it meets a-b, None if no contact (collinear: 0.5)."""
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    den = _cross(rx, ry, sx, sy)
    apx, apy = a[0] - p[0], a[1] - p[1]
    if abs(den) < EPS:
        if abs(_cross(apx, apy, rx, ry)) > EPS:
            return None                                   # parallel, not collinear
        rr = rx * rx + ry * ry
        t0 = (apx * rx + apy * ry) / rr
        t1 = t0 + (sx * rx + sy * ry) / rr
        lo, hi = min(t0, t1), max(t0, t1)
        return 0.5 if hi >= -EPS and lo <= 1 + EPS else None
    t = _cross(apx, apy, sx, sy) / den
    u = _cross(apx, apy, rx, ry) / den
    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        return t
    return None


def point_seg_dist(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    L2 = ax * ax + ay * ay
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / L2))
    return math.hypot(p[0] - a[0] - t * ax, p[1] - a[1] - t * ay)


def _polygon_edges(poly):
    return [(tuple(poly[i]), tuple(poly[(i + 1) % len(poly)])) for i in range(len(poly))]


def build_walls(rooms, doors):
    """Room polygon edges with the door gaps cut out (doors must lie on a wall line)."""
    walls = []
    for room in rooms:
        for a, b in _polygon_edges(room['polygon']):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            cuts = []
            for d in doors:
                p1, p2 = d['segment']
                if point_seg_dist(p1, a, b) < 1e-6 and point_seg_dist(p2, a, b) < 1e-6:
                    t1 = ((p1[0] - a[0]) * dx + (p1[1] - a[1]) * dy) / L2
                    t2 = ((p2[0] - a[0]) * dx + (p2[1] - a[1]) * dy) / L2
                    cuts.append((min(t1, t2), max(t1, t2)))
            t = 0.0
            for c0, c1 in sorted(cuts) + [(1.0, 1.0)]:
                if c0 > t + EPS:
                    walls.append(((a[0] + t * dx, a[1] + t * dy), (a[0] + c0 * dx, a[1] + c0 * dy)))
                t = max(t, c1)
    return walls


# ── spatial buckets ───────────────────────────────────────────────────────────
class _Buckets:
    """Uniform grid; an item is stored in every cell its bbox touches."""

    def __init__(self, cell):
        self.cell = cell
        self.cells = {}

    def _range(self, x0, y0, x1, y1):
        c = self.cell
        return (range(math.floor(x0 / c), math.floor(x1 / c) + 1),
                range(math.floor(y0 / c), math.floor(y1 / c) + 1))

    def add(self, item, x0, y0, x1, y1):
        xs, ys = self._range(x0, y0, x1, y1)
        for i in xs:
            for j in ys:
                self.cells.setdefault((i, j), []).append(item)

    def query(self, x0, y0, x1, y1):
        out = {}
        xs, ys = self._range(x0 - 1e-6, y0 - 1e-6, x1 + 1e-6, y1 + 1e-6)
        for i in xs:
            for j in ys:
                for it in self.cells.get((i, j), ()):
                    out[id(it)] = it
        return out.values()


def _seg_bbox(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def _poly_area(poly):
    return abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly)))) / 2


def _poly_bbox(poly):
    xs, ys = zip(*poly)
    return min(xs), min(ys), max(xs), max(ys)


# ── sampling / pair filtering ─────────────────────────────────────────────────
def _pip_np(x, y, poly):
    """point_in_polygon for arrays."""
    inside = np.zeros(len(x), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        m = (y1 > y) != (y2 > y)
        if y2 != y1:
            xin = x1 + (y[m] - y1) * (x2 - x1) / (y2 - y1)
            flip = np.zeros(len(x), dtype=bool)
            flip[np.flatnonzero(m)[xin > x[m]]] = True
            inside ^= flip
    return inside


def _sample(seeds, rooms, room_bb, walls, x0, x1, y0, y1, n_tries, seed, d_min, clearance, holes=()):
    """Dart throwing: keep points in a room, >= clearance from walls, >= d_min apart."""
    rng = random.Random(seed)
    r = np.array([rng.random() for _ in range(2 * n_tries)]).reshape(n_tries, 2)
    X = x0 + (x1 - x0) * r[:, 0]
    Y = y0 + (y1 - y0) * r[:, 1]
    ok = np.zeros(n_tries, dtype=bool)
    for bb, room in room_bb:
        m = ~ok & (bb[0] <= X) & (X <= bb[2]) & (bb[1] <= Y) & (Y <= bb[3])
        idx = np.flatnonzero(m)
        ok[idx[_pip_np(X[idx], Y[idx], room['polygon'])]] = True
    for poly in holes:                                  # inside an obstacle
        bb = _poly_bbox(poly)
        idx = np.flatnonzero(ok & (bb[0] <= X) & (X <= bb[2]) & (bb[1] <= Y) & (Y <= bb[3]))
        ok[idx[_pip_np(X[idx], Y[idx], poly)]] = False
    for a, b in walls:                                  # clearance to every wall
        bx0, by0, bx1, by1 = _seg_bbox(a, b)
        idx = np.flatnonzero(ok & (X >= bx0 - clearance - 1e-6) & (X <= bx1 + clearance + 1e-6)
                             & (Y >= by0 - clearance - 1e-6) & (Y <= by1 + clearance + 1e-6))
        if not len(idx):
            continue
        ax, ay = b[0] - a[0], b[1] - a[1]
        L2 = ax * ax + ay * ay
        px, py = X[idx], Y[idx]
        t = np.zeros(len(idx)) if L2 == 0 else np.clip(((px - a[0]) * ax + (py - a[1]) * ay) / L2, 0.0, 1.0)
        d = np.hypot(px - a[0] - t * ax, py - a[1] - t * ay)
        close = d < clearance - 1e-9
        unsure = np.flatnonzero(np.abs(d - clearance) <= 1e-9)
        for k in unsure:                                # exact check at the threshold
            close[k] = point_seg_dist((float(px[k]), float(py[k])), a, b) < clearance
        ok[idx[close]] = False
    # d_min test on a grid of cell d_min
    cells = {}
    hyp, fl = math.hypot, math.floor
    for u in seeds:
        cells.setdefault((fl(u[0] / d_min), fl(u[1] / d_min)), []).append(u)
    out = []
    for k in np.flatnonzero(ok):
        px, py = float(X[k]), float(Y[k])
        ci, cj = fl(px / d_min), fl(py / d_min)
        hit = False
        for i in (ci - 1, ci, ci + 1):
            for j in (cj - 1, cj, cj + 1):
                for u in cells.get((i, j), ()):
                    if hyp(px - u[0], py - u[1]) < d_min:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            continue
        p = (px, py)
        out.append(p)
        cells.setdefault((ci, cj), []).append(p)
    return out


def _near_segments(pts, pairs, segs, pad=1e-6):
    """For each pair (i, j): does its bbox overlap the bbox of any segment?"""
    near = np.zeros(len(pairs), dtype=bool)
    if not pairs or not segs:
        return near
    P = np.asarray(pts, dtype=float)
    I, J = np.asarray(pairs).T
    lx, hx = np.minimum(P[I, 0], P[J, 0]), np.maximum(P[I, 0], P[J, 0])
    ly, hy = np.minimum(P[I, 1], P[J, 1]), np.maximum(P[I, 1], P[J, 1])
    order = np.argsort(lx)
    lx_s = lx[order]
    span = float((hx - lx).max())
    for a, b in segs:
        x0, y0, x1, y1 = _seg_bbox(a, b)
        lo = np.searchsorted(lx_s, x0 - span - pad, 'left')
        hi = np.searchsorted(lx_s, x1 + pad, 'right')
        cand = order[lo:hi]
        m = (hx[cand] >= x0 - pad) & (ly[cand] <= y1 + pad) & (hy[cand] >= y0 - pad)
        near[cand[m]] = True
    return near


# ── layout -> graph ───────────────────────────────────────────────────────────
def load_layout(path):
    with open(path) as f:
        return json.load(f)


def layout_to_graph(layout, d_min=0.75, radius=1.3, clearance=0.25, door_offset=0.35,
                    stay_weight=1.0, seed=0, n_tries=None, keep_largest=False, object_labels='add',
                    object_nodes='sensed'):
    """
    keep_largest: drop disconnected pockets instead of raising.
    object_labels: 'add' (area + object props) or 'replace' (object props only).
    object_nodes: 'sensed' (found by sensing, world.World) or 'nearest' (label nearest visible node).
    """
    if object_labels not in ('add', 'replace'):
        raise ValueError("object_labels must be 'add' or 'replace'")
    from scipy.spatial import cKDTree

    rooms = layout['rooms']
    doors = layout.get('doors', [])
    regions = layout.get('regions', [])
    objects = layout.get('objects', [])
    walls = build_walls(rooms, doors)
    # known obstacles block like walls; hidden ones are found by sensing
    obstacles = layout.get('obstacles', [])
    holes = [o['polygon'] for o in obstacles if not o.get('hidden')]
    blockers = walls + [e for poly in holes for e in _polygon_edges(poly)]
    if object_nodes == 'sensed':
        hidden_objects, objects = list(objects), []
    else:
        hidden_objects = [o for o in objects if o.get('hidden')]
        objects = [o for o in objects if not o.get('hidden')]
    labelled = [r for r in rooms + regions if r.get('props')]
    # innermost room first
    room_bb = sorted([(_poly_bbox(r['polygon']), r) for r in rooms], key=lambda br: _poly_area(br[1]['polygon']))
    lab_bb = [(_poly_bbox(r['polygon']), r) for r in labelled]

    wall_b = _Buckets(2.0)
    for w in blockers:
        wall_b.add(w, *_seg_bbox(*w))
    bnd_b = _Buckets(2.0)
    for r in labelled:
        for e in _polygon_edges(r['polygon']):
            bnd_b.add(e, *_seg_bbox(*e))

    def _in(bb, p):
        return bb[0] <= p[0] <= bb[2] and bb[1] <= p[1] <= bb[3]

    def room_of(p):
        for bb, r in room_bb:
            if _in(bb, p) and point_in_polygon(p, r['polygon']):
                return r['name']
        return None

    def region_props(p):
        s = set()
        for bb, r in lab_bb:
            if _in(bb, p) and point_in_polygon(p, r['polygon']):
                s.update(r['props'])
        return frozenset(s)

    def blocked(p, q):
        x0, y0, x1, y1 = _seg_bbox(p, q)
        return any(seg_cross_t(p, q, a, b) is not None for a, b in wall_b.query(x0, y0, x1, y1))

    # 1. nodes
    pts = []
    for d in doors:
        (x1, y1), (x2, y2) = d['segment']
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        L = math.hypot(x2 - x1, y2 - y1)
        nx_, ny_ = -(y2 - y1) / L, (x2 - x1) / L
        pts += [(mx + door_offset * nx_, my + door_offset * ny_),
                (mx - door_offset * nx_, my - door_offset * ny_)]
    xs = [p[0] for r in rooms for p in r['polygon']]
    ys = [p[1] for r in rooms for p in r['polygon']]
    if n_tries is None:
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        n_tries = max(30000, int(60 * area / d_min ** 2))
    pts += _sample(pts, rooms, room_bb, blockers, min(xs), max(xs), min(ys), max(ys), n_tries, seed, d_min,
                   clearance, holes)

    G = nx.DiGraph()
    for i, p in enumerate(pts):
        G.add_node(i, pos=p, room=room_of(p), region=region_props(p))

    # 2.+4. edges, split at labelled-region boundaries
    n_split = 0
    next_id = len(pts)
    pairs = sorted(cKDTree(pts).query_pairs(radius))
    near_wall = _near_segments(pts, pairs, blockers)
    near_bnd = _near_segments(pts, pairs, [e for r in labelled for e in _polygon_edges(r['polygon'])])
    edges = []
    for k_pair, (i, j) in enumerate(pairs):
        p, q = pts[i], pts[j]
        if math.hypot(p[0] - q[0], p[1] - q[1]) > radius or (near_wall[k_pair] and blocked(p, q)):
            continue
        if not near_bnd[k_pair]:                        # no region boundary nearby
            w = math.hypot(p[0] - q[0], p[1] - q[1])
            edges.append((i, j, w))
            edges.append((j, i, w))
            continue
        ts = sorted({round(t, 9) for (a, b) in bnd_b.query(*_seg_bbox(p, q))
                     for t in [seg_cross_t(p, q, a, b)] if t is not None and EPS < t < 1 - EPS})
        cuts = [0.0] + ts + [1.0]
        mids = [(cuts[k] + cuts[k + 1]) / 2 for k in range(len(cuts) - 1)]
        pm = [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in mids]
        labs = [region_props(x) for x in pm]
        labs[0], labs[-1] = G.nodes[i]['region'], G.nodes[j]['region']
        runs = []                                      # runs of equal labels along p->q
        for k, lab in enumerate(labs):
            if not runs or runs[-1][0] != lab:
                runs.append((lab, k))
        chain = [i]
        for lab, k in runs[1:-1]:                      # one node per intermediate region
            G.add_node(next_id, pos=pm[k], room=room_of(pm[k]), region=lab, split=True)
            chain.append(next_id)
            next_id += 1
            n_split += 1
        chain.append(j)
        for u, v in zip(chain, chain[1:]):
            pu, pv = G.nodes[u]['pos'], G.nodes[v]['pos']
            w = math.hypot(pu[0] - pv[0], pu[1] - pv[1])
            edges.append((u, v, w))
            edges.append((v, u, w))
    G.add_weighted_edges_from(edges)
    for v in G.nodes:
        G.add_edge(v, v, weight=stay_weight)           # Stay

    # connectivity
    warnings = []
    comps = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    n_dropped = 0
    if len(comps) > 1:
        if not keep_largest:
            raise ValueError(f'layout graph is disconnected, component sizes {[len(c) for c in comps]}; '
                             f'increase radius or decrease d_min, or pass keep_largest=True')
        drop = set().union(*comps[1:])
        n_dropped = len(drop)
        lost = {}
        for v in drop:
            lost[G.nodes[v]['room']] = lost.get(G.nodes[v]['room'], 0) + 1
        G.remove_nodes_from(drop)
        kept = {G.nodes[v]['room'] for v in G.nodes}
        for room, k in sorted(lost.items(), key=lambda kv: -kv[1]):
            if room not in kept:
                warnings.append(f"room '{room}' is not connected to the rest (no door?): its {k} nodes were removed")
            elif k >= 3:
                warnings.append(f"{k} nodes in room '{room}' are cut off (narrow corner or blocked doorway) and were removed")

    # 3. labels: regions + objects (nearest visible node)
    true_labels = {v: set(G.nodes[v]['region']) for v in G.nodes}
    ids = list(G.nodes)
    tree = cKDTree([G.nodes[v]['pos'] for v in ids])
    obj_nodes = {}
    obj_props, replace = {}, set()                     # node -> props from objects; nodes to replace
    for o in objects:
        _, order = tree.query(o['at'], k=len(ids))
        v = next((ids[k] for k in order if not blocked(o['at'], G.nodes[ids[k]]['pos'])), None)
        if v is None:
            where = room_of(o['at'])
            warnings.append(f"object '{o['name']}' ({','.join(o['props'])}) is ignored: " +
                            ('it is outside every room' if where is None else
                             f"room '{where}' has no reachable nodes (add a door)"))
            continue
        obj_props.setdefault(v, set()).update(o['props'])
        if o.get('mode', object_labels) == 'replace':
            replace.add(v)
        obj_nodes[o['name']] = v
    for v, props in obj_props.items():
        if v in replace and true_labels[v] - props:
            warnings.append(f"object on node {v} replaces the area label(s) {','.join(sorted(true_labels[v] - props))}: "
                            f"that node can be reached without entering the area (edges up to {radius:g} m long)")
        true_labels[v] = set(props) if v in replace else true_labels[v] | props

    meta = dict(walls=walls, rooms=rooms, regions=regions, objects=objects,
                obj_nodes=obj_nodes, n_split=n_split, doors=doors, n_dropped=n_dropped,
                outlines=layout.get('outlines', []), warnings=warnings, room_of=room_of,
                obstacles=obstacles, hidden_objects=hidden_objects, blockers=blockers, room_bb=room_bb,
                region_props=region_props, boundaries=[e for r in labelled for e in _polygon_edges(r['polygon'])],
                params=dict(d_min=d_min, radius=radius, clearance=clearance, seed=seed, stay_weight=stay_weight,
                            object_labels=object_labels))
    return G, true_labels, meta


# ── grid map -> continuous layout ─────────────────────────────────────────────
def grid_map_to_layout(n, m, labels, x0_cell=0, cell=1.0, point_props='auto', object_mode='add'):
    """
    n x m cell map {cell id: props} -> one open room with a rectangular region per run of equal cells.
    point_props: props that become point objects ('auto' = on at most 3 cells).
    """
    from collections import Counter
    labels = {int(k): set(v) for k, v in labels.items() if v}
    cnt = Counter(p for v in labels.values() for p in v)
    pts_props = {p for p, k in cnt.items() if k <= 3} if point_props == 'auto' else set(point_props or ())
    objects, area_labels = [], {}
    for cell_id, props in labels.items():
        obj = props & pts_props
        rest = props - pts_props
        if obj:
            r, c = divmod(cell_id, m)
            for p in sorted(obj):
                objects.append(dict(name=f'{p}_cell{cell_id}', at=[(c + 0.5) * cell, (n - 1 - r + 0.5) * cell],
                                    props=[p], mode=object_mode))
            if not rest:                               # fill with the surrounding area
                nb = [frozenset(labels.get(rr * m + cc, set()) - pts_props)
                      for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= rr < n and 0 <= cc < m]
                nb = [x for x in nb if x]
                rest = set(Counter(nb).most_common(1)[0][0]) if nb else set()
        if rest:
            area_labels[cell_id] = rest
    labels = area_labels
    regions = []
    for r in range(n):
        c = 0
        while c < m:
            props = sorted(labels.get(r * m + c, ()))
            c1 = c
            while c1 + 1 < m and sorted(labels.get(r * m + c1 + 1, ())) == props:
                c1 += 1
            if props:
                y0, y1 = (n - 1 - r) * cell, (n - r) * cell
                regions.append(dict(name=f'r{r}c{c}-{c1}', props=props,
                                    polygon=[[c * cell, y0], [(c1 + 1) * cell, y0],
                                             [(c1 + 1) * cell, y1], [c * cell, y1]]))
            c = c1 + 1
    outlines = []                                      # boundaries of labelled areas
    for r in range(n):
        for c in range(m):
            S = sorted(labels.get(r * m + c, ()))
            if not S:
                continue
            x0, y0 = c * cell, (n - 1 - r) * cell
            sides = {(r - 1, c): [[x0, y0 + cell], [x0 + cell, y0 + cell]], (r + 1, c): [[x0, y0], [x0 + cell, y0]],
                     (r, c - 1): [[x0, y0], [x0, y0 + cell]], (r, c + 1): [[x0 + cell, y0], [x0 + cell, y0 + cell]]}
            for (rr, cc), seg in sides.items():
                inside = 0 <= rr < n and 0 <= cc < m
                if not inside or sorted(labels.get(rr * m + cc, ())) != S:
                    outlines.append(dict(props=S, segment=seg))
    r0, c0 = divmod(x0_cell, m)
    return dict(description=f'{n}x{m} cell map as a continuous layout', outlines=outlines,
                rooms=[dict(name='', polygon=[[0, 0], [m * cell, 0], [m * cell, n * cell], [0, n * cell]], props=[])],
                doors=[], regions=regions, objects=objects,
                start=[(c0 + 0.5) * cell, (n - 1 - r0 + 0.5) * cell])
