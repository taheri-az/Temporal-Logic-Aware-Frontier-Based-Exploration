"""
Random house layouts by recursive splitting (BSP); doors on a random spanning tree plus loops.
Objects as in building_gen (task phi_1).
"""
import random


def _split(rect, rng, min_room, out, depth=0):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    can_v = w >= 2 * min_room
    can_h = h >= 2 * min_room
    stop = (not can_v and not can_h) or (depth >= 2 and rng.random() < 0.25 and w * h < 40)
    if stop:
        out.append(rect)
        return
    vertical = can_v and (not can_h or (w >= h if rng.random() < 0.8 else rng.random() < 0.5))
    if vertical:
        cut = round(rng.uniform(x0 + min_room, x1 - min_room) * 2) / 2
        _split((x0, y0, cut, y1), rng, min_room, out, depth + 1)
        _split((cut, y0, x1, y1), rng, min_room, out, depth + 1)
    else:
        cut = round(rng.uniform(y0 + min_room, y1 - min_room) * 2) / 2
        _split((x0, y0, x1, cut), rng, min_room, out, depth + 1)
        _split((x0, cut, x1, y1), rng, min_room, out, depth + 1)


def _shared(a, b):
    """Shared wall: ('v', x, y_lo, y_hi), ('h', y, x_lo, x_hi) or None."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    for xa, xb in ((ax1, bx0), (ax0, bx1)):
        if abs(xa - xb) < 1e-9:
            lo, hi = max(ay0, by0), min(ay1, by1)
            if hi > lo:
                return ('v', xa, lo, hi)
    for ya, yb in ((ay1, by0), (ay0, by1)):
        if abs(ya - yb) < 1e-9:
            lo, hi = max(ax0, bx0), min(ax1, bx1)
            if hi > lo:
                return ('h', ya, lo, hi)
    return None


def make_house(W=18.0, H=12.0, seed=0, min_room=3.0, door_w=1.0, margin=0.3, p_extra=0.25,
               n_traps=None):
    rng = random.Random(seed)
    rects = []
    _split((0.0, 0.0, float(W), float(H)), rng, min_room, rects)
    n = len(rects)
    nbrs = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            s = _shared(rects[i], rects[j])
            if s and s[3] - s[2] >= door_w + 2 * margin:
                nbrs[i].append((j, s))
                nbrs[j].append((i, s))

    def door_on(s):
        kind, c, lo, hi = s
        t = round(rng.uniform(lo + margin, hi - margin - door_w), 2)
        return [[c, t], [c, t + door_w]] if kind == 'v' else [[t, c], [t + door_w, c]]

    doors, seen, used = [], {0}, set()
    frontier = [0]
    while frontier:                                    # random spanning tree
        i = frontier.pop(rng.randrange(len(frontier)))
        opts = [(j, s) for j, s in nbrs[i] if j not in seen]
        rng.shuffle(opts)
        for j, s in opts:
            if j in seen:
                continue
            seen.add(j)
            frontier.append(j)
            doors.append(dict(segment=door_on(s)))
            used.add((min(i, j), max(i, j)))
    for i in range(n):                                 # a few extra doors (loops)
        for j, s in nbrs[i]:
            if i < j and (i, j) not in used and rng.random() < p_extra:
                doors.append(dict(segment=door_on(s)))
                used.add((i, j))
    if len(seen) < n:
        raise ValueError('random house: some rooms could not be connected; try another seed')

    rooms = [dict(name=f'room{i}', polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], props=[])
             for i, (x0, y0, x1, y1) in enumerate(rects)]

    def inside(i, m=0.7):
        x0, y0, x1, y1 = rects[i]
        return [round(rng.uniform(x0 + m, x1 - m), 2), round(rng.uniform(y0 + m, y1 - m), 2)]

    # sunken rooms must not disconnect the ordinary rooms (Assumption 2)
    adj = {i: set() for i in range(n)}
    for i, j in used:
        adj[i].add(j)
        adj[j].add(i)

    def ordinary_connected(sunken):
        rest = [i for i in range(n) if i not in sunken]
        seen_, stack = {rest[0]}, [rest[0]]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in sunken and v not in seen_:
                    seen_.add(v)
                    stack.append(v)
        return len(seen_) == len(rest)

    order = list(range(n))
    rng.shuffle(order)
    n_traps = n_traps if n_traps is not None else max(1, n // 5)
    start_room = order[0]
    sunken = []
    for i in order[1:]:
        if len(sunken) == n_traps + 1:
            break
        if ordinary_connected(set(sunken) | {i}):
            sunken.append(i)
    if len(sunken) < 2:
        raise ValueError('random house: too few rooms for traps; try another seed or a larger floor')
    traps, rescue = sunken[:-1], sunken[-1]
    ordinary = [i for i in order[1:] if i not in sunken]
    normal_p = ordinary[0] if ordinary else start_room
    normal_s = ordinary[1] if len(ordinary) > 1 else normal_p
    objects = []
    for k, i in enumerate(traps):
        rooms[i]['props'] = ['d']
        objects.append(dict(name=f'person_trap{k}', at=inside(i), props=['p']))
    rooms[rescue]['props'] = ['d']
    objects.append(dict(name='person_rescue', at=inside(rescue), props=['p']))
    objects.append(dict(name='exit_rescue', at=inside(rescue), props=['s']))
    objects.append(dict(name='person_room', at=inside(normal_p), props=['p']))
    objects.append(dict(name='exit_room', at=inside(normal_s), props=['s']))
    return dict(description=f'random house {W}x{H} seed {seed}', rooms=rooms, doors=doors, regions=[],
                objects=objects, start=inside(start_room), size=[W, H])
