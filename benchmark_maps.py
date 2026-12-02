"""
Random 20x20 grid maps as in paper Sec. VI-B (Table I): 5x5 blocks of L, two P, two S.
One P and one S reachable from the start without entering L (Assumption 2).
"""
import random
from collections import deque


def make_map(seed, n_blocks, n=20, m=20, block=5, x0=0, L='d', P='p', S='s'):
    rng = random.Random(seed)
    labels = {}
    for _ in range(n_blocks):
        while True:
            r0, c0 = rng.randint(0, n - block), rng.randint(0, m - block)
            cells = [(r0 + i) * m + (c0 + j) for i in range(block) for j in range(block)]
            if x0 not in cells:
                break
        for c in cells:
            labels[c] = {L}

    # cells reachable from x0 without entering L
    free, queue = {x0}, deque([x0])
    while queue:
        v = queue.popleft()
        r, c = divmod(v, m)
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            u = rr * m + cc
            if 0 <= rr < n and 0 <= cc < m and u not in free and L not in labels.get(u, ()):
                free.add(u)
                queue.append(u)
    free.discard(x0)

    p1, s1 = rng.sample(sorted(free), 2)                       # Assumption 2
    rest = [v for v in range(n * m) if v not in (x0, p1, s1)]
    p2, s2 = rng.sample(rest, 2)
    labels[p1], labels[s1], labels[p2], labels[s2] = {P}, {S}, {P}, {S}
    return labels
