"""
Random house / office environments: bands of corridor + room strips, rooms by BSP split.
Optional labels for task phi_1; sunken rooms keep the rest connected (Assumption 2).
"""
import random

from random_house import _split, _shared


def _split_to(rects, n_target, rng, min_room):
    """Split the largest splittable room until there are n_target rooms."""
    rooms = list(rects)
    while len(rooms) < n_target:
        cand = [r for r in rooms if r[2] - r[0] >= 2 * min_room or r[3] - r[1] >= 2 * min_room]
        if not cand:
            break
        r = max(cand, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]) * rng.uniform(0.8, 1.2))
        x0, y0, x1, y1 = r
        w, h = x1 - x0, y1 - y0
        vertical = (w >= h) if (w >= 2 * min_room and h >= 2 * min_room) else (w >= 2 * min_room)
        if vertical:
            c = round(rng.uniform(x0 + min_room, x1 - min_room) * 2) / 2
            parts = [(x0, y0, c, y1), (c, y0, x1, y1)]
        else:
            c = round(rng.uniform(y0 + min_room, y1 - min_room) * 2) / 2
            parts = [(x0, y0, x1, c), (x0, c, x1, y1)]
        rooms.remove(r)
        rooms += parts
    return rooms


def make_environment(W=18.0, H=12.0, seed=0, min_room=3.0, corr=2.0, spine=2.0, band=10.0,
                     door_w=1.0, margin=0.3, p_extra=0.2, n_traps=None, n_rescues=None, labels=True,
                     n_rooms=None, n_corridors=None, min_doors=1, all_doors=False):
    """n_rooms: exact room count (None = random split); n_corridors: None = round(H / band)."""
    rng = random.Random(seed)
    W, H = float(W), float(H)
    rects, kinds, names = [], [], []                  # kind: 'room' | 'corridor'

    def add(rect, kind, name):
        rects.append(tuple(round(c * 2) / 2 for c in rect))
        kinds.append(kind)
        names.append(name)

    n_b = max(1, round(H / band)) if n_corridors is None else int(n_corridors)
    bh = H / max(n_b, 1)
    strip = round(((bh - corr) / 2) * 2) / 2
    if n_corridors is not None and n_b > 0 and strip < min_room:
        raise ValueError(f'floor height {H:g} m is too low for {n_b} corridor(s) with rooms of at least '
                         f'{min_room:g} m on both sides (needs >= {n_b * (2 * min_room + corr):g} m)')
    if n_b == 0 or strip < min_room:                  # no corridor: plain house split
        if n_rooms:
            out = _split_to([(0.0, 0.0, W, H)], n_rooms, rng, min_room)
        else:
            out = []
            _split((0.0, 0.0, W, H), rng, min_room, out)
        for i, r in enumerate(out):
            add(r, 'room', f'room{i}')
    else:
        xs = spine if n_b > 1 else 0.0
        if n_b > 1:
            add((0.0, 0.0, spine, H), 'corridor', 'spine')
        strips = []
        for b in range(n_b):
            y0 = b * bh
            y1 = y0 + bh if b < n_b - 1 else H
            yc0, yc1 = y0 + strip, y0 + strip + corr
            add((xs, yc0, W, yc1), 'corridor', f'corridor{b}')
            strips += [(xs, y0, W, yc0), (xs, yc1, W, y1)]
        if n_rooms:
            out = _split_to(strips, n_rooms, rng, min_room)
        else:
            out = []
            for sr in strips:
                _split(sr, rng, min_room, out)
        for k, r in enumerate(out):
            add(r, 'room', f'room{k}')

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

    doors, used = [], set()

    on_pair = {}                                      # (i, j) -> door segments between them

    def link(i, j, s, full=False):
        kind, c, lo, hi = s
        seg = ([[c, lo], [c, hi]] if kind == 'v' else [[lo, c], [hi, c]]) if full else door_on(s)
        doors.append(dict(segment=seg))
        used.add((min(i, j), max(i, j)))
        on_pair.setdefault((min(i, j), max(i, j)), []).append(seg)

    corridors = [i for i in range(n) if kinds[i] == 'corridor']
    for i in corridors:                               # corridors open fully onto each other
        for j, s in nbrs[i]:
            if kinds[j] == 'corridor' and (min(i, j), max(i, j)) not in used:
                link(i, j, s, full=True)
    for i in range(n):                                # every room on a corridor gets a corridor door
        if kinds[i] == 'room':
            opts = [(j, s) for j, s in nbrs[i] if kinds[j] == 'corridor']
            if opts:
                j, s = max(opts, key=lambda js: js[1][3] - js[1][2])
                link(i, j, s)
    # random spanning tree over shared walls
    comp = list(range(n))

    def find(a):
        while comp[a] != a:
            comp[a] = comp[comp[a]]
            a = comp[a]
        return a
    for i, j in used:
        comp[find(i)] = find(j)
    pairs = [(i, j, s) for i in range(n) for j, s in nbrs[i] if i < j]
    rng.shuffle(pairs)
    for i, j, s in pairs:
        if find(i) != find(j):
            link(i, j, s)
            comp[find(i)] = find(j)
    for i, j, s in pairs:                             # a few loops
        if (i, j) not in used and kinds[i] == kinds[j] == 'room' and rng.random() < p_extra:
            link(i, j, s)
    if len({find(i) for i in range(n)}) > 1:
        raise ValueError('random environment: some rooms could not be connected; try another seed')
    if all_doors:                                     # door between all adjacent rooms
        for i, j, s in sorted(pairs, key=lambda p: (p[0], p[1])):
            if (min(i, j), max(i, j)) not in used and 'room' in (kinds[i], kinds[j]):
                link(i, j, s)
    if min_doors > 1:                                 # more doors per room
        def n_doors(i):
            return sum(len(v) for (a, b), v in on_pair.items() if i in (a, b))
        for i in range(n):
            if kinds[i] != 'room':
                continue
            free = [(j, s) for j, s in nbrs[i] if (min(i, j), max(i, j)) not in used]
            rng.shuffle(free)
            free.sort(key=lambda js: kinds[js[0]] != 'corridor')          # corridors first
            while n_doors(i) < min_doors and free:
                j, s = free.pop(0)
                link(i, j, s)
            if n_doors(i) < min_doors:                # second door on a used wall
                walls = sorted(((j, s) for j, s in nbrs[i] if (min(i, j), max(i, j)) in used),
                               key=lambda js: -(js[1][3] - js[1][2]))
                for j, s in walls:
                    kind, c, lo, hi = s
                    taken = [sorted((p[1], q[1]) if kind == 'v' else (p[0], q[0]))
                             for p, q in on_pair[(min(i, j), max(i, j))]]
                    for _ in range(50):
                        t = round(rng.uniform(lo + margin, hi - margin - door_w), 2)
                        if all(t + door_w + margin <= a or t >= b + margin for a, b in taken):
                            seg = [[c, t], [c, t + door_w]] if kind == 'v' else [[t, c], [t + door_w, c]]
                            doors.append(dict(segment=seg))
                            on_pair[(min(i, j), max(i, j))].append(seg)
                            break
                    if n_doors(i) >= min_doors:
                        break

    rooms = []
    for i, (x0, y0, x1, y1) in enumerate(rects):
        r = dict(name=names[i], polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], props=[])
        if kinds[i] == 'corridor' and names[i] != 'spine':
            r['label_at'] = [x0 + 2.0, y1 - 0.15]
        rooms.append(r)
    room_ids = [i for i in range(n) if kinds[i] == 'room']

    def inside(i, m=0.7):
        x0, y0, x1, y1 = rects[i]
        return [round(rng.uniform(x0 + m, x1 - m), 2), round(rng.uniform(y0 + m, y1 - m), 2)]

    start_at = inside(corridors[-1] if corridors else room_ids[0], m=0.6)
    objects = []
    if labels and len(room_ids) >= 4:
        adj = {i: set() for i in range(n)}
        for i, j in used:
            adj[i].add(j)
            adj[j].add(i)

        def ordinary_connected(sunken):
            rest = [i for i in range(n) if i not in sunken]
            seen, stack = {rest[0]}, [rest[0]]
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in sunken and v not in seen:
                        seen.add(v)
                        stack.append(v)
            return len(seen) == len(rest)

        order = room_ids[:]
        rng.shuffle(order)
        n_r = len(room_ids)
        n_traps = n_traps if n_traps is not None else max(1, n_r // 6)
        n_rescues = n_rescues if n_rescues is not None else max(1, n_r // 16)
        sunken = []
        for i in order:
            if len(sunken) == n_traps + n_rescues:
                break
            if ordinary_connected(set(sunken) | {i}):
                sunken.append(i)
        traps, rescues = sunken[:n_traps], sunken[n_traps:]
        ordinary = [i for i in order if i not in sunken]
        for i in sunken:
            rooms[i]['props'] = ['d']
        for k, i in enumerate(traps):
            objects.append(dict(name=f'person_trap{k}', at=inside(i), props=['p']))
        for k, i in enumerate(rescues):
            objects.append(dict(name=f'person_rescue{k}', at=inside(i), props=['p']))
            objects.append(dict(name=f'exit_rescue{k}', at=inside(i), props=['s']))
        if len(ordinary) >= 2:
            objects.append(dict(name='person_room', at=inside(ordinary[0]), props=['p']))
            objects.append(dict(name='exit_room', at=inside(ordinary[1]), props=['s']))
    return dict(description=f'random environment {W:g}x{H:g} m seed {seed}', rooms=rooms, doors=doors,
                regions=[], objects=objects, start=start_at, size=[W, H])
