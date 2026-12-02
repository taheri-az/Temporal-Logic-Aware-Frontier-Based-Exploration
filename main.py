"""python main.py [--env grid|house|office] [--size BxC] [--seed S] [--ignore-commit] [--no-video]
--ignore-commit: ablation, Alg. 1 with S_c = {} (Fig. 6).
"""
import argparse
import math
import os

import config as C
from explorer import Task, explore, PAPER
from graph_env import grid_to_graph, make_sensor
from layout_graph import load_layout, layout_to_graph, grid_map_to_layout
from building_gen import make_office
from random_env import make_environment
import explore_visual as V


def build_env(env, size='3x12', seed=0):
    if env == 'grid':
        G = grid_to_graph(C.N, C.M)
        labels = {int(k): set(v) for k, v in C.NODE_LABELS.items()}
        return G, labels, C.INITIAL_PHYSICAL_STATE, C.H, None
    if env == 'gridgraph':
        layout = grid_map_to_layout(C.N, C.M, C.NODE_LABELS, C.INITIAL_PHYSICAL_STATE)
        G, labels, meta = layout_to_graph(layout, **C.GRIDGRAPH, object_nodes='nearest')
        x0 = min(G.nodes, key=lambda v: math.dist(G.nodes[v]['pos'], layout['start']))
        return G, labels, x0, C.H, meta
    if env == 'house':
        layout = load_layout(C.HOUSE_LAYOUT)
        G, labels, meta = layout_to_graph(layout, **C.HOUSE_GRAPH, object_nodes='nearest')
    elif env == 'random':                              # --size W x H in metres, e.g. 30x20
        W, H = map(float, size.split('x'))
        layout = make_environment(W, H, seed)
        G, labels, meta = layout_to_graph(layout, **dict(C.HOUSE_GRAPH, keep_largest=True), object_nodes='nearest')
    else:
        b, c = map(int, size.split('x'))
        layout = make_office(b, c, seed)
        G, labels, meta = layout_to_graph(layout, **dict(C.HOUSE_GRAPH, keep_largest=True), object_nodes='nearest')
    x0 = min(G.nodes, key=lambda v: math.dist(G.nodes[v]['pos'], layout['start']))
    return G, labels, x0, C.HOUSE_H, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default=C.ENV, choices=['grid', 'gridgraph', 'house', 'office', 'random'])
    ap.add_argument('--size', default='3x12', help='office: blocks x rooms per row')
    ap.add_argument('--seed', type=int, default=0, help='office: layout seed')
    ap.add_argument('--ignore-commit', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()

    G, labels, x0, h, meta = build_env(args.env, args.size, args.seed)
    sensor = (make_sensor(G, 'hops', h=h) if args.env == 'grid' else
              make_sensor(G, C.GRAPH_SENSING['mode'], h=h, r=C.GRAPH_SENSING['r']))
    task = Task(C.FORMULA_STR, C.ACCEPTING_STATES, C.TRASH_STATE)
    if args.ignore_commit:
        task.commit_states = []
    print(f'env={args.env}  |X|={G.number_of_nodes()}  sensing: {sensor.label}  start={x0}')
    print('DFA distances to accepting:', {q: task.dfa_distances[q] for q in task.dfa_states})
    print('commit states:', task.commit_states)

    r = explore(G, labels, x0, task, h, C.ALPHA1, C.ALPHA2, C.ALPHA3, opts=PAPER, record=True,
                tie_seed=C.TIE_SEED, sensor=sensor)

    for d in r['decisions']:
        if d['kind'] == 'frontier':
            print(f"  at {d['at']:>4} (q={d['q']}): frontier {d['target']:>4}  V={d['V']:8.2f}  "
                  f"planned q={d['q_planned']}{'  COMMIT' if d['commit'] else ''}   "
                  f"[{d['n_valid']} valid frontiers, {d['n_commit_only']} end in a commit state]")
        else:
            print(f"  at {d['at']:>4} (q={d['q']}): accepting path found -> {d['target']}")
    print(f"\nstatus={r['status']}  steps={r['steps']}  total weight W={r['cost']:.2f}  "
          f"final DFA state={r['final_q']}  commit while exploring={r['commit_while_exploring']}")
    print('trajectory:', r['traj'])

    if not args.no_video:
        os.makedirs('results', exist_ok=True)
        name = args.env if args.env != 'office' else f'office{args.size}_s{args.seed}'
        if args.env == 'gridgraph':
            name = 'grid 20x20 map as a graph'
        tag = (args.env if args.env == 'gridgraph' else name) + ('_nocommit' if args.ignore_commit else '')
        how = 'commit states ignored (ablation)' if args.ignore_commit else 'TL-aware frontier exploration'
        title = f"{name}: {how}   |X| = {G.number_of_nodes()},  sensing: {sensor.label}"
        grid = args.env == 'grid'
        big = G.number_of_nodes() > 3000
        V.animate(G, labels, r, f'results/explore_{tag}.gif', meta=meta, task=task, h=h, grid=grid, title=title,
                  dpi=60 if big else 90, max_frames=150 if big else 200, sensor=sensor)
        V.animate(G, labels, r, f'results/explore_{tag}.mp4', meta=meta, task=task, h=h, grid=grid,
                  title=title, dpi=110 if big else 120, max_frames=300, width=12 if big else 7.5, fps=5,
                  sensor=sensor)
        n = len(r['hist']) - 1
        k = 4 if (meta and G.number_of_nodes() > 600) else 5
        steps = sorted({round(i * n / (k - 1)) for i in range(k)})
        V.snapshots(G, labels, r, f'results/snapshots_{tag}.png', steps=steps, meta=meta, task=task,
                    h=h, grid=grid, title=title, sensor=sensor)
        print(f'saved results/explore_{tag}.gif, .mp4 and results/snapshots_{tag}.png')


if __name__ == '__main__':
    main()
