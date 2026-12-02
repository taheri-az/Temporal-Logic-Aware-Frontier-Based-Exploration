"""
Procedural office-floor layouts for scaling tests (task phi_1).
Blocks of two room rows around a corridor, joined by two spine corridors.
Traps: sunken rooms with a person and no exit; rescues: with a person and an exit.
"""
import random


def make_office(blocks, cols, seed=0, room_w=5.0, room_h=4.0, corr=2.0, spine=2.0,
                p_side=0.3, n_traps=None, n_rescues=None):
    rng = random.Random(seed)
    W = spine * 2 + cols * room_w
    block_h = 2 * room_h + corr
    H = blocks * block_h
    rooms, doors, objects = [], [], []

    def rect(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    rooms.append(dict(name='spine_L', polygon=rect(0, 0, spine, H), props=[]))
    rooms.append(dict(name='spine_R', polygon=rect(W - spine, 0, W, H), props=[]))
    grid = {}                                         # (block, row, col) -> room dict
    for b in range(blocks):
        y0 = b * block_h
        yc = y0 + room_h
        rooms.append(dict(name=f'corr{b}', polygon=rect(spine, yc, W - spine, yc + corr), props=[],
                          label_at=[W / 2, yc + corr - 0.2]))
        # corridor fully open to both spines
        doors.append(dict(segment=[[spine, yc], [spine, yc + corr]]))
        doors.append(dict(segment=[[W - spine, yc], [W - spine, yc + corr]]))
        for row, (ry0, door_y) in enumerate(((y0, yc), (yc + corr, yc + corr))):
            for c in range(cols):
                x0 = spine + c * room_w
                r = dict(name=f'r{b}{row}{c}', polygon=rect(x0, ry0, x0 + room_w, ry0 + room_h), props=[])
                rooms.append(r)
                grid[(b, row, c)] = r
                dx = rng.uniform(x0 + 0.8, x0 + room_w - 1.8)
                doors.append(dict(segment=[[dx, door_y], [dx + 1.0, door_y]]))
                if c > 0 and rng.random() < p_side:
                    dy = rng.uniform(ry0 + 0.8, ry0 + room_h - 1.8)
                    doors.append(dict(segment=[[x0, dy], [x0, dy + 1.0]]))

    keys = sorted(grid)
    n_rooms = len(keys)
    n_traps = n_traps if n_traps is not None else max(1, n_rooms // 6)
    n_rescues = n_rescues if n_rescues is not None else max(1, n_rooms // 16)
    chosen = rng.sample(keys, n_traps + n_rescues + 1)
    traps, rescues, normal_p = chosen[:n_traps], chosen[n_traps:-1], chosen[-1]
    # empty sunken rooms
    others = [k for k in keys if k not in chosen]
    empty_sunken = rng.sample(others, min(len(others), n_rooms // 8))

    def inside(r, margin=0.7):
        (x0, y0), _, (x1, y1), _ = r['polygon']
        return [round(rng.uniform(x0 + margin, x1 - margin), 2), round(rng.uniform(y0 + margin, y1 - margin), 2)]

    for k in traps + rescues + empty_sunken:
        grid[k]['props'] = ['d']
    for i, k in enumerate(traps):
        objects.append(dict(name=f'person_trap{i}', at=inside(grid[k]), props=['p']))
    for i, k in enumerate(rescues):
        objects.append(dict(name=f'person_rescue{i}', at=inside(grid[k]), props=['p']))
        objects.append(dict(name=f'exit_rescue{i}', at=inside(grid[k]), props=['s']))
    objects.append(dict(name='person_room', at=inside(grid[normal_p]), props=['p']))
    objects.append(dict(name='exit_SW', at=[spine / 2, 0.8], props=['s']))
    objects.append(dict(name='exit_NE', at=[W - spine / 2, H - 0.8], props=['s']))

    start = [spine / 2, H / 2 + 0.3]
    return dict(description=f'office {blocks}x{cols} seed {seed}', rooms=rooms, doors=doors,
                regions=[], objects=objects, start=start, size=[W, H])
