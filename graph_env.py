"""
Environment as a weighted TS (Def. 1): DiGraph G, node attr pos, edge attr weight, self-loop = Stay.
Labels L(x) are kept outside G and revealed by sensing (Assumption 1).
"""
import networkx as nx


# ── Grid adapter ──────────────────────────────────────────────────────────────
def grid_to_graph(n, m, stay=True):
    """n x m grid, node id = row*m + col, 4-neighbour moves + Stay, weight 1 (Sec. VI)."""
    G = nx.DiGraph()
    for r in range(n):
        for c in range(m):
            G.add_node(r * m + c, pos=(c, n - 1 - r))
    for r in range(n):
        for c in range(m):
            u = r * m + c
            for rr, cc in ((r, c + 1), (r + 1, c)):
                if rr < n and cc < m:
                    v = rr * m + cc
                    G.add_edge(u, v, weight=1)
                    G.add_edge(v, u, weight=1)
            if stay:
                G.add_edge(u, u, weight=1)
    return G


# ── Sensing and frontiers (graph versions) ────────────────────────────────────
def sense(G, x, h):
    """N_x^h (Assumption 1)."""
    return set(nx.single_source_shortest_path_length(G, x, cutoff=h))


def _fast_ball(G, cutoff, hops=False):
    """x -> nodes within `cutoff` of x (edge weights or hops), via scipy."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    ids = list(G.nodes)
    idx = {v: i for i, v in enumerate(ids)}
    rows, cols, w = [], [], []
    for u, v, d in G.edges(data='weight', default=1):
        if u != v:                                     # self-loops never shorten a path
            rows.append(idx[u])
            cols.append(idx[v])
            w.append(1.0 if hops else float(d))
    if any(x <= 0 for x in w):                         # csgraph drops zero weights
        if hops:
            return lambda x: set(nx.single_source_shortest_path_length(G, x, cutoff=cutoff))
        return lambda x: set(nx.single_source_dijkstra_path_length(G, x, cutoff=cutoff, weight='weight'))
    M = csr_matrix((w, (rows, cols)), shape=(len(ids), len(ids)))
    lim = float(cutoff) + (0.5 if hops else 0.0)

    def f(x):
        d = dijkstra(M, directed=True, indices=idx[x], limit=lim)
        return {ids[i] for i in np.flatnonzero(d <= lim)}
    return f


def make_sensor(G, mode='hops', h=3, r=2.0, fov=60.0, near=False):
    """
    sensor(x) -> nodes revealed at x. mode: 'hops' (N_x^h), 'path' (walking distance r),
    'euclid' (straight line r), 'cone' ('path' within +-fov/2 of the heading; near: + neighbours).
    """
    if mode == 'hops':
        f = _fast_ball(G, h, hops=True)
        label = f'h = {h} hops'
    elif mode == 'path':
        f = _fast_ball(G, r + 1e-9)
        label = f'distance ≤ {r:g} m'
    elif mode == 'euclid':
        from scipy.spatial import cKDTree
        ids = list(G.nodes)
        tree = cKDTree([G.nodes[v]['pos'] for v in ids])
        f = lambda x: {ids[i] for i in tree.query_ball_point(G.nodes[x]['pos'], r + 1e-9)}
        label = f'straight line ≤ {r:g} m'
    elif mode == 'cone':
        import math
        f = _fast_ball(G, r + 1e-9)
        label = f'distance ≤ {r:g} m, {fov:g}° view' + (' + near field' if near else '')
        half = math.radians(fov) / 2 + 1e-9
        base, cache2 = {}, {}

        fbox = [f]

        def sensor(x, heading=None):
            ring = set(G.successors(x)) | {x} if near else {x}
            if heading is None:                        # start: 360 deg
                if x not in base:
                    base[x] = fbox[0](x)
                return base[x] | ring
            key = (x, round(heading, 6))
            if key not in cache2:
                if x not in base:
                    base[x] = fbox[0](x)
                px, py = G.nodes[x]['pos']
                out = set(ring)
                for v in base[x]:
                    vx, vy = G.nodes[v]['pos']
                    if v != x:
                        d = (math.atan2(vy - py, vx - px) - heading + math.pi) % (2 * math.pi) - math.pi
                        if abs(d) <= half:
                            out.add(v)
                cache2[key] = out
            return cache2[key]
        def refresh():
            base.clear()
            cache2.clear()
            fbox[0] = _fast_ball(G, r + 1e-9)
        sensor.mode, sensor.h, sensor.r, sensor.fov, sensor.near, sensor.label = mode, h, r, fov, near, label
        sensor.f, sensor.refresh = f, refresh
        return sensor
    else:
        raise ValueError(f'unknown sensing mode {mode!r}')
    cache = {}
    fbox = [f]

    def sensor(x, heading=None):                       # omnidirectional
        if x not in cache:
            cache[x] = fbox[0](x)
        return cache[x]

    def refresh():                                     # G changed
        cache.clear()
        fbox[0] = make_sensor(G, mode, h=h, r=r, fov=fov, near=near).f
    sensor.mode, sensor.h, sensor.r, sensor.label, sensor.f, sensor.refresh = mode, h, r, label, f, refresh
    return sensor


def frontiers(G, known):
    """Known states with an unknown out-neighbour (Sec. V-B.1)."""
    return {x for x in known if any(y not in known for y in G.successors(x) if y != x)}


# ── line-of-sight sensing ────────────────────────────────────────────────────
def segments_block(p0, P, A, B, shrink=1e-6):
    """For each P[i]: does p0 -> P[i] (end pulled back by `shrink`) cross any A[j]-B[j]?"""
    import numpy as np
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    if len(P) == 0 or len(A) == 0:
        return np.zeros(len(P), dtype=bool)
    p0 = np.asarray(p0, dtype=float)
    D = P - p0
    L = np.hypot(D[:, 0], D[:, 1])
    k = np.where(L > shrink, (L - shrink) / np.maximum(L, 1e-12), 0.0)
    Q = p0 + D * k[:, None]                            # shortened end points
    out = np.zeros(len(P), dtype=bool)
    for s in range(0, len(A), 256):                    # chunks of segments (memory)
        a, b = A[s:s + 256], B[s:s + 256]
        e = b - a                                      # (m, 2)
        def cross(u, v):
            return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        d1 = cross(e[None, :, :], (p0 - a)[None, :, :])                    # (1, m)
        d2 = cross(e[None, :, :], Q[:, None, :] - a[None, :, :])           # (n, m)
        r_ = Q - p0                                                         # (n, 2)
        d3 = cross(r_[:, None, :], (a - p0)[None, :, :])
        d4 = cross(r_[:, None, :], (b - p0)[None, :, :])
        hit = (d1 * d2 <= 0) & (d3 * d4 <= 0)
        out |= hit.any(axis=1)
    return out


def make_sight_sensor(G, r, fov=360.0, blockers=(), near=False):
    """Line-of-sight sensing: |v - x| <= r, within +-fov/2 of the heading, not blocked by `blockers`."""
    import math
    import numpy as np
    from scipy.spatial import cKDTree
    segs = list(blockers)
    A = np.array([s[0] for s in segs], dtype=float).reshape(-1, 2)
    B = np.array([s[1] for s in segs], dtype=float).reshape(-1, 2)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    state = {}
    half = math.radians(fov) / 2 + 1e-9
    directional = fov < 360

    def rebuild():
        ids = list(G.nodes)
        state['ids'] = ids
        state['P'] = np.array([G.nodes[v]['pos'] for v in ids], dtype=float).reshape(-1, 2)
        state['tree'] = cKDTree(state['P']) if ids else None
        state['cache'] = {}
    rebuild()

    def near_segs(xp):
        m = (lo[:, 0] <= xp[0] + r) & (hi[:, 0] >= xp[0] - r) & (lo[:, 1] <= xp[1] + r) & (hi[:, 1] >= xp[1] - r)
        return A[m], B[m]

    def visible(xp, P, heading=None):
        """Which points P are seen from xp."""
        P = np.asarray(P, dtype=float).reshape(-1, 2)
        d = np.hypot(P[:, 0] - xp[0], P[:, 1] - xp[1])
        ok = d <= r + 1e-9
        if directional and heading is not None:
            ang = (np.arctan2(P[:, 1] - xp[1], P[:, 0] - xp[0]) - heading + np.pi) % (2 * np.pi) - np.pi
            ok &= (np.abs(ang) <= half) | (d < 1e-9)
        if ok.any():
            a, b = near_segs(xp)
            idx = np.flatnonzero(ok)
            ok[idx] = ~segments_block(xp, P[idx], a, b)
        return ok

    def sensor(x, heading=None):
        key = (x, None if (heading is None or not directional) else round(heading, 6))
        c = state['cache']
        if key not in c:
            xp = G.nodes[x]['pos']
            idx = state['tree'].query_ball_point(xp, r + 1e-9)
            P = state['P'][idx]
            vis = visible(xp, P, key[1])
            out = {state['ids'][i] for i, s in zip(idx, vis) if s} | {x}
            if near:
                out |= set(G.successors(x))
            c[key] = out
        return c[key]

    sensor.mode, sensor.r, sensor.fov, sensor.near, sensor.h = 'sight', r, fov, near, None
    sensor.directional = directional
    sensor.blockers = segs
    sensor.visible = visible
    sensor.refresh = rebuild
    sensor.label = (f'distance ≤ {r:g} m, line of sight' + (f', {fov:g}° view' if directional else '')
                    + (' + near field' if near else ''))
    return sensor
