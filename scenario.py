"""
Scenario: everything needed to reproduce one run (mode, grid, layout, formula, params).
"""
import copy
import json
import math
import os
import time

import config as C
from explorer import Task, explore, PAPER
from graph_env import grid_to_graph, make_sensor, make_sight_sensor
from layout_graph import layout_to_graph, _polygon_edges

DEFAULT_PARAMS = dict(
    h_grid=C.H, h_graph=C.HOUSE_H, alpha1=C.ALPHA1, alpha2=C.ALPHA2, alpha3=C.ALPHA3,
    tie_seed=C.TIE_SEED, ignore_commit=False,
    d_min=C.HOUSE_GRAPH['d_min'], radius=C.HOUSE_GRAPH['radius'], clearance=C.HOUSE_GRAPH['clearance'],
    door_offset=C.HOUSE_GRAPH['door_offset'], node_seed=C.HOUSE_GRAPH['seed'],
    object_labels='add',            # 'add': person in d -> {d,p};  'replace': -> {p}
    sensing=C.GRAPH_SENSING['mode'],  # graph mode: 'path' (walking distance), 'euclid', 'hops'
    r_sense=C.GRAPH_SENSING['r'],     # metres, for 'path' / 'euclid' / 'cone'
    fov=360.0,                        # field of view in degrees; < 360: cone facing the last move
    near=False,                       # cone: also sense neighbours one edge away
)


def default_scenario(mode='grid'):
    return dict(
        mode=mode,
        grid=dict(n=C.N, m=C.M, labels={int(k): sorted(v) for k, v in C.NODE_LABELS.items()},
                  start=C.INITIAL_PHYSICAL_STATE),
        layout=dict(rooms=[], doors=[], regions=[], objects=[], start=[1.0, 1.0], size=[18.0, 12.0]),
        formula=C.FORMULA_STR,
        params=dict(DEFAULT_PARAMS),
    )


# ── save / load ───────────────────────────────────────────────────────────────
def save(scn, path):
    s = copy.deepcopy(scn)
    s['grid']['labels'] = {str(k): v for k, v in s['grid']['labels'].items()}
    with open(path, 'w') as f:
        json.dump(s, f, indent=1)


def load(path):
    with open(path) as f:
        s = json.load(f)
    if 'mode' not in s:                                # bare layout file
        base = default_scenario('graph')
        base['layout'] = s
        s = base
    s['grid']['labels'] = {int(k): v for k, v in s['grid']['labels'].items()}
    full = default_scenario(s['mode'])
    full.update(s)
    full['params'] = dict(DEFAULT_PARAMS, **s.get('params', {}))
    return full


def layout_size(layout):
    if layout.get('size'):
        return layout['size']
    xs = [p[0] for r in layout['rooms'] for p in r['polygon']] or [18.0]
    ys = [p[1] for r in layout['rooms'] for p in r['polygon']] or [12.0]
    return [max(xs), max(ys)]


# ── build / check / run ───────────────────────────────────────────────────────
def h_of(scn):
    p = scn['params']
    return int(p['h_grid'] if scn['mode'] == 'grid' else p['h_graph'])


def build(scn):
    """-> dict(G, labels, x0, meta, grid, t_build)"""
    t = time.perf_counter()
    if scn['mode'] == 'grid':
        g = scn['grid']
        G = grid_to_graph(int(g['n']), int(g['m']))
        labels = {int(k): set(v) for k, v in g['labels'].items() if v}
        x0, meta, grid = int(g['start']), None, True
    else:
        p, lay = scn['params'], scn['layout']
        if not lay['rooms']:
            raise ValueError('the layout has no rooms: draw rooms or generate a layout first')
        G, labels, meta = layout_to_graph(lay, d_min=float(p['d_min']), radius=float(p['radius']),
                                          clearance=float(p['clearance']), door_offset=float(p['door_offset']),
                                          seed=int(p['node_seed']), keep_largest=True,
                                          object_labels=p.get('object_labels', 'add'))
        x0 = min(G.nodes, key=lambda v: math.dist(G.nodes[v]['pos'], lay['start']))
        grid = False
    warnings = []
    if grid:
        sensor = make_sensor(G, 'hops', h=h_of(scn))
    else:
        mode, r = p.get('sensing', 'path'), float(p.get('r_sense', 2.0))
        fov = max(0.0, min(360.0, float(p.get('fov', 360.0))))
        if mode in ('path', 'cone', 'sight'):          # line of sight
            mode = 'sight'
        kw = dict(h=h_of(scn), r=r, fov=fov, near=bool(p.get('near', False)))
        if mode == 'sight':                             # walls and obstacles block the view
            kw['blockers'] = list(meta['walls']) + [e for o in meta.get('obstacles', [])
                                                    for e in _polygon_edges(o['polygon'])]
        sensor = new_sensor(G, mode, kw)
        sensor.args = (mode, kw)
        if mode != 'hops' and r < float(p['radius']):
            warnings.append(f"sensing range r = {r:g} m is shorter than the longest edge (radius {float(p['radius']):g} m):"
                            f" a neighbour of the robot may stay unseen, so exploration can stall. Use r >= radius.")
    return dict(G=G, labels=labels, x0=x0, meta=meta, grid=grid, t_build=time.perf_counter() - t,
                sensor=sensor, sense_label=sensor.label, warnings=warnings)


def new_sensor(G, mode, kw):
    if mode == 'sight':
        return make_sight_sensor(G, kw['r'], kw['fov'], kw['blockers'], kw['near'])
    return make_sensor(G, mode, **{k: v for k, v in kw.items() if k != 'blockers'})


def make_task(scn):
    task = Task(scn['formula'])
    if scn['params'].get('ignore_commit'):
        task.commit_states = []
    return task


def check(scn, env, task):
    """Task propositions vs map labels, and the commit states."""
    L = env['labels']
    on_map = set().union(*L.values()) if L else set()
    if scn['mode'] == 'graph':                         # objects get their node when found
        on_map |= {p for o in scn['layout'].get('objects', []) for p in o['props']}
    aps = set(task.atomic_props)
    return dict(aps=sorted(aps), on_map=sorted(on_map), missing=sorted(aps - on_map),
                ignored=sorted(on_map - aps), commit_states=task.commit_states)


def run(scn, env=None, task=None, record=True):
    env = env or build(scn)
    task = task or make_task(scn)
    p = scn['params']
    from world import World, has_hidden
    G, labels, sensor, world = env['G'], env['labels'], env.get('sensor'), None
    if scn['mode'] == 'graph' and has_hidden(scn['layout']):
        # repair a copy; env['G'] stays the prior roadmap
        G, labels = env['G'].copy(), {v: set(s) for v, s in env['labels'].items()}
        mode, kw = sensor.args
        sensor = new_sensor(G, mode, kw)
        world = World(G, labels, env['meta'])
        world.sensor = sensor
    t = time.perf_counter()
    r = explore(G, labels, env['x0'], task, h_of(scn), float(p['alpha1']), float(p['alpha2']),
                float(p['alpha3']), opts=PAPER, record=record, sensor=sensor, world=world,
                tie_seed=None if p.get('tie_seed') in (None, '') else int(p['tie_seed']))
    if world is not None:                              # for drawing: every node / edge that existed
        sensor.G = G                                   # sensing distances on the repaired graph
        env = dict(env, G_prior=env['G'], G=world.G_all, G_final=G, labels={**env['labels'], **labels},
                   sensor=sensor)
    r['t_run'] = time.perf_counter() - t
    return env, task, r


def summary(scn, env, task, r, chk=None):
    pt = r.get('plan_times') or [0]
    s = dict(mode=scn['mode'], nodes=env.get('G_final', env['G']).number_of_nodes(), status=r['status'],
             moves=r['steps'],
             length=round(r['cost'], 3), unit='moves' if env['grid'] else 'm', decisions=len(r['decisions']),
             planning_total_s=round(sum(pt), 4), planning_mean_ms=round(1e3 * sum(pt) / len(pt), 3),
             planning_min_ms=round(1e3 * min(pt), 3), planning_max_ms=round(1e3 * max(pt), 3),
             commit_while_exploring=r['commit_while_exploring'], known_at_end=r['n_known'],
             product_states=r.get('n_product'), product_transitions=r.get('n_product_edges'),
             product_states_full=env.get('G_final', env['G']).number_of_nodes() * len(task.dfa_states),
             build_s=round(env['t_build'], 3), final_dfa_state=r['final_q'], sensing=env.get('sense_label'))
    if 'G_final' in env:
        s['hidden_found'] = dict(obstacles=len(r['found_obstacles']), objects=len(r['found_objects']),
                                 nodes_added=sum(len(c['added']) for e in r['hist'] for c in e.get('graph', ())),
                                 nodes_removed=sum(len(c['removed']) for e in r['hist'] for c in e.get('graph', ())))
    return s


def render(scn, env, task, r, outdir, title=None):
    """Save MP4 + GIF + snapshot panel into outdir."""
    import explore_visual as V
    os.makedirs(outdir, exist_ok=True)
    G, L, meta, grid, h = env['G'], env['labels'], env['meta'], env['grid'], h_of(scn)
    title = title or (f"{scn['mode']}: {'planning without commit states' if scn['params'].get('ignore_commit') else 'TL-aware frontier exploration'}"
                      f"   |X| = {G.number_of_nodes()},  sensing: {env.get('sense_label', f'h = {h}')}")
    big = G.number_of_nodes() > 3000
    sen = env.get('sensor')
    V.animate(G, L, r, os.path.join(outdir, 'explore.mp4'), meta=meta, task=task, h=h, grid=grid, title=title,
              dpi=110 if big else 120, max_frames=300, width=12 if big else 7.5, fps=5, sensor=sen)
    V.animate(G, L, r, os.path.join(outdir, 'explore.gif'), meta=meta, task=task, h=h, grid=grid, title=title,
              dpi=60 if big else 90, max_frames=150 if big else 200, sensor=sen)
    n = len(r['hist']) - 1
    k = 4 if (meta and G.number_of_nodes() > 600) else 5
    V.snapshots(G, L, r, os.path.join(outdir, 'snapshots.png'),
                steps=sorted({round(i * n / (k - 1)) for i in range(k)}), meta=meta, task=task, h=h,
                grid=grid, title=title, sensor=sen)
