"""
Hidden obstacles and objects, found by sensing; the roadmap is repaired around them.
Obstacles are revealed piece by piece (5 cm outline pieces); a found object gets a new node.
"""
import math
import random

import numpy as np

from layout_graph import (EPS, _polygon_edges, _poly_bbox, point_in_polygon, point_seg_dist,
                          seg_cross_t)


def _boundary_points(poly, step):
    """Corners of the polygon plus points every `step` metres along its edges."""
    out = []
    for a, b in _polygon_edges(poly):
        n = max(1, int(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    return out


def obstacle_pieces(poly, step=0.05):
    """The outline cut into pieces of at most `step` metres."""
    pts = _boundary_points(poly, step)
    return [(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))]


def circle_polygon(c, r, n=24):
    return [[round(c[0] + r * math.cos(2 * math.pi * k / n), 4), round(c[1] + r * math.sin(2 * math.pi * k / n), 4)]
            for k in range(n)]


class World:
    def __init__(self, G, labels, meta, G_all=None):
        self.G, self.L, self.meta = G, labels, meta
        p = meta['params']
        self.d_min, self.radius, self.clear = p['d_min'], p['radius'], p['clearance']
        self.stay, self.seed, self.mode = p['stay_weight'], p['seed'], p['object_labels']
        self.blockers = list(meta['blockers'])
        self.holes = [o['polygon'] for o in meta['obstacles'] if not o.get('hidden')]
        self.hidden = [(i, o) for i, o in enumerate(meta['obstacles']) if o.get('hidden')]
        self.objects = list(meta['hidden_objects'])
        self.found_obs, self.found_obj = [], []
        # outline pieces of each hidden obstacle, and which are seen
        self.pieces = {i: obstacle_pieces(o['polygon']) for i, o in self.hidden}
        self.seen = {i: np.zeros(len(self.pieces[i]), dtype=bool) for i, _ in self.hidden}
        self.next_id = max(G.nodes) + 1 if G.number_of_nodes() else 0
        self.G_all = G_all if G_all is not None else G.copy()     # every node / edge that ever existed
        self.rev = 0                                               # bumps on every repair
        self.sensor = None                                         # set by the run
        self.backup_hits = 0

    # ── geometry ──────────────────────────────────────────────────────────
    def _blocked(self, p, q, segs=None):
        x0, x1 = min(p[0], q[0]) - 1e-6, max(p[0], q[0]) + 1e-6
        y0, y1 = min(p[1], q[1]) - 1e-6, max(p[1], q[1]) + 1e-6
        for a, b in (segs if segs is not None else self.blockers):
            if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
                continue
            if seg_cross_t(p, q, a, b) is not None:
                return True
        return False

    def _touches(self, poly, edges, p, pad):
        return point_in_polygon(p, poly) or any(point_seg_dist(p, a, b) < pad for a, b in edges)

    def _crosses(self, poly, edges, p, q):
        return point_in_polygon(p, poly) or point_in_polygon(q, poly) or self._blocked(p, q, edges)

    # ── one sensing step ──────────────────────────────────────────────────
    def step(self, sensed, x, heading=None):
        """Find what is seen from x and repair G. Returns None or a dict of the changes."""
        G, pos = self.G, self.G.nodes
        sen = self.sensor
        metric = sen is not None and getattr(sen, 'mode', 'hops') in ('path', 'euclid', 'cone')
        sight = sen is not None and getattr(sen, 'mode', '') == 'sight'
        if sight:                                      # line of sight
            xp = pos[x]['pos']
            r = sen.r

            def seen_any(P):
                return bool(sen.visible(xp, P, heading).any())
        elif metric:
            xp = pos[x]['pos']
            r = sen.r
            fov = getattr(sen, 'fov', 360.0) if getattr(sen, 'mode', '') == 'cone' else 360.0
            half = math.radians(fov) / 2 + 1e-9

            def seen(p):
                d = math.dist(xp, p)
                if d > r + 1e-9:
                    return False
                if heading is not None and fov < 360 and d > 1e-9:
                    a = (math.atan2(p[1] - xp[1], p[0] - xp[0]) - heading + math.pi) % (2 * math.pi) - math.pi
                    if abs(a) > half:
                        return False
                return not self._blocked(xp, p)

            def seen_any(P):
                return any(seen(p) for p in P)
        metric = sight or metric
        found, newly = [], {}
        for i, o in self.hidden:
            poly = o['polygon']
            if sight:                                  # pieces seen now
                bx0, by0, bx1, by1 = _poly_bbox(poly)
                if bx0 > xp[0] + r or bx1 < xp[0] - r or by0 > xp[1] + r or by1 < xp[1] - r:
                    continue
                mids = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in self.pieces[i]]
                vis = sen.visible(xp, mids, heading) & ~self.seen[i]
                if vis.any():
                    newly[i] = np.flatnonzero(vis)
                continue
            if metric:
                bx0, by0, bx1, by1 = _poly_bbox(poly)
                if bx0 > xp[0] + r or bx1 < xp[0] - r or by0 > xp[1] + r or by1 < xp[1] - r:
                    continue
                hit = seen_any(_boundary_points(poly, 0.05))
                if not hit and not sight and self._touched_by_nodes(poly, sensed):
                    hit = True                         # a sensed node is inside it
                    self.backup_hits += 1
            else:
                hit = self._touched_by_nodes(poly, sensed)
            if hit:
                found.append((i, o))
        objs = []
        for o in self.objects:
            if metric:
                if seen_any([tuple(o['at'])]):
                    objs.append(o)
            elif any(v in G and math.dist(pos[v]['pos'], o['at']) <= self.radius
                     and not self._blocked(pos[v]['pos'], o['at']) for v in sensed):
                objs.append(o)
        if not found and not objs and not newly:
            return None
        ch = dict(removed=[], removed_edges=[], added=[], added_edges=[], obstacles=[], objects=[], pieces=[])
        if newly:
            self._repair_pieces(newly, x, ch)
        for i, o in found:
            self.hidden.remove((i, o))
            self.found_obs.append(i)
            ch['obstacles'].append(i)
            self._repair(o['polygon'], x, ch, salt=i)
        for o in objs:
            self.objects.remove(o)
            self.found_obj.append(o['name'])
            ch['objects'].append(o['name'])
            self._add_object(o, ch)
        self.rev += 1
        return ch

    def _repair_pieces(self, newly, x, ch):
        """Seen pieces block like walls: cut crossing edges, drop nodes cut off from x."""
        G = self.G
        segs = []
        for i, ks in newly.items():
            if not self.seen[i].any():                 # first piece of this obstacle
                self.found_obs.append(i)
                ch['obstacles'].append(i)
            self.seen[i][ks] = True
            ch['pieces'].append((i, [int(k) for k in ks]))
            segs += [self.pieces[i][k] for k in ks]
        self.blockers += segs
        xs = [p[0] for s_ in segs for p in s_]
        ys = [p[1] for s_ in segs for p in s_]
        pad = self.radius
        near = [v for v in G.nodes if min(xs) - pad <= G.nodes[v]['pos'][0] <= max(xs) + pad
                and min(ys) - pad <= G.nodes[v]['pos'][1] <= max(ys) + pad]
        from graph_env import segments_block
        A = np.array([s_[0] for s_ in segs], dtype=float)
        B = np.array([s_[1] for s_ in segs], dtype=float)
        cut = []
        for v in near:
            ws = [w for w in G.successors(v) if w != v]
            if ws:
                hit = segments_block(G.nodes[v]['pos'], [G.nodes[w]['pos'] for w in ws], A, B, shrink=0.0)
                cut += [(v, w) for w, h in zip(ws, hit) if h]
        cut += [(w, v) for v, w in cut if (w, v) not in set(cut)]
        cut = list(dict.fromkeys(cut))
        for v, w in cut:
            if G.has_edge(v, w):
                G.remove_edge(v, w)
        ch['removed_edges'] += cut
        if cut:                                        # keep the robot's component
            import networkx as nx
            keep = nx.node_connected_component(G.to_undirected(as_view=True), x)
            gone = [v for v in G.nodes if v not in keep]
            for v in gone:
                G.remove_node(v)
                self.L.pop(v, None)
            ch['removed'] += gone

    def _touched_by_nodes(self, poly, sensed):
        """Hop sensing: a sensed node inside poly, or one of its edges crossing it."""
        G, pos = self.G, self.G.nodes
        edges = _polygon_edges(poly)
        for v in sensed:
            if v not in G:
                continue
            pv = pos[v]['pos']
            if point_in_polygon(pv, poly) or any(w != v and self._crosses(poly, edges, pv, pos[w]['pos'])
                                                 for w in G.successors(v)):
                return True
        return False

    # ── repair around a found obstacle ────────────────────────────────────
    def _repair(self, poly, x, ch, salt=0):
        G = self.G
        edges = _polygon_edges(poly)
        self.blockers += edges
        self.holes.append(poly)
        bx0, by0, bx1, by1 = _poly_bbox(poly)
        pad = self.radius + self.clear
        near = [v for v in G.nodes if bx0 - pad <= G.nodes[v]['pos'][0] <= bx1 + pad
                and by0 - pad <= G.nodes[v]['pos'][1] <= by1 + pad]
        gone = [v for v in near if v != x and point_in_polygon(G.nodes[v]['pos'], poly)]
        for v in gone:
            G.remove_node(v)
            self.L.pop(v, None)
        ch['removed'] += gone
        cut = []
        for v in near:
            if v not in G:
                continue
            for w in list(G.successors(v)):
                if w != v and self._crosses(poly, edges, G.nodes[v]['pos'], G.nodes[w]['pos']):
                    cut.append((v, w))
        for v, w in cut:
            if G.has_edge(v, w):
                G.remove_edge(v, w)
        ch['removed_edges'] += cut
        # drop nodes left with only the Stay loop
        touched = {u for e in cut for u in e} | {w for v in gone for w in self.G_all.successors(v)}
        lone = [v for v in touched if v != x and v in G and all(w == v for w in G.successors(v))]
        for v in lone:
            G.remove_node(v)
            self.L.pop(v, None)
        ch['removed'] += lone

    def _add_object(self, o, ch):
        p = tuple(o['at'])
        v = self._new_node(p)
        props = set(o['props'])
        if o.get('mode', self.mode) != 'replace':
            props |= set(self.G.nodes[v]['region'])
        self.L[v] = props
        ch['added'].append(v)
        r = self.radius
        self._connect(v, ch, self._around(p[0] - r, p[0] + r, p[1] - r, p[1] + r), set())

    def _around(self, x0, x1, y0, y1):
        return [w for w in self.G.nodes if x0 <= self.G.nodes[w]['pos'][0] <= x1
                and y0 <= self.G.nodes[w]['pos'][1] <= y1]

    def _new_node(self, p):
        v = self.next_id
        self.next_id += 1
        attrs = dict(pos=tuple(p), room=self.meta['room_of'](p), region=self.meta['region_props'](p), added=True)
        self.G.add_node(v, **attrs)
        self.G_all.add_node(v, **attrs)
        self.G.add_edge(v, v, weight=self.stay)
        self.L[v] = set(attrs['region'])
        return v

    def _connect(self, v, ch, cand, done):
        """Edges from v to candidates within radius with a clear line, split at region boundaries."""
        G = self.G
        pv = G.nodes[v]['pos']
        for w in cand:
            if w == v or w not in G or G.has_edge(v, w) or G.nodes[w].get('split') or frozenset((v, w)) in done:
                continue
            done.add(frozenset((v, w)))
            pw = G.nodes[w]['pos']
            if math.dist(pv, pw) > self.radius or self._blocked(pv, pw):
                continue
            self._edge_chain(v, w, ch)

    def _edge_chain(self, i, j, ch):
        G = self.G
        p, q = G.nodes[i]['pos'], G.nodes[j]['pos']
        ts = sorted({round(t, 9) for (a, b) in self.meta['boundaries']
                     for t in [seg_cross_t(p, q, a, b)] if t is not None and EPS < t < 1 - EPS})
        chain = [i]
        if ts:
            cuts = [0.0] + ts + [1.0]
            mids = [(cuts[k] + cuts[k + 1]) / 2 for k in range(len(cuts) - 1)]
            pm = [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in mids]
            labs = [self.meta['region_props'](m) for m in pm]
            labs[0], labs[-1] = G.nodes[i]['region'], G.nodes[j]['region']
            runs = []
            for k, lab in enumerate(labs):
                if not runs or runs[-1][0] != lab:
                    runs.append((lab, k))
            for lab, k in runs[1:-1]:
                u = self._new_node(pm[k])
                G.nodes[u]['split'] = True
                self.G_all.nodes[u]['split'] = True
                ch['added'].append(u)
                chain.append(u)
        chain.append(j)
        for a, b in zip(chain, chain[1:]):
            w = math.hypot(G.nodes[a]['pos'][0] - G.nodes[b]['pos'][0], G.nodes[a]['pos'][1] - G.nodes[b]['pos'][1])
            for u, t in ((a, b), (b, a)):
                G.add_edge(u, t, weight=w)
                self.G_all.add_edge(u, t, weight=w)
                ch['added_edges'].append((u, t))

    def true_layout(layout):                           # noqa: N805
        """The layout with nothing hidden."""
        import copy
        lay = copy.deepcopy(layout)
        for o in lay.get('obstacles', []):
            o['hidden'] = False
        for o in lay.get('objects', []):
            o['hidden'] = False
        return lay
    true_layout = staticmethod(true_layout)


def has_hidden(layout):
    """Any hidden obstacle or object."""
    return bool(layout.get('objects')) or any(o.get('hidden') for o in layout.get('obstacles', []))
