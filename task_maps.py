"""
Random maps for a given scLTL task: each proposition is an 'area' (whole rooms)
or an 'object' (a point in a room); labels placed at random, no satisfiability check.
"""
import copy
import math
import random
import re

import spot

import scenario as S
from random_env import make_environment

AREA_NAMES = {'d', 'r', 'w', 'c', 'g', 'wet', 'carpet', 'garage', 'kitchen', 'room', 'zone', 'lower', 'hall'}
OBJECT_NAMES = {'p', 's', 'k', 'o', 'h', 'phone', 'person', 'exit', 'keys', 'key', 'cup', 'table', 'goal', 'target'}
# defaults for known names (kind, count, where)
NAME_SPECS = {}


def formula_props(formula):
    return sorted(str(a) for a in spot.atomic_prop_collect(spot.formula(formula)))


def default_specs(formula):
    """Guess area / object per proposition (negated in the formula -> area)."""
    specs = {}
    for ap in formula_props(formula):
        if ap in NAME_SPECS:
            specs[ap] = dict(NAME_SPECS[ap])
            continue
        if re.search(r'!\s*' + re.escape(ap) + r'\s*U\s*\(\s*' + re.escape(ap) + r'\b', formula):
            specs[ap] = dict(kind='object', count=1)  # '!x U (x & ...)': x is picked up
            continue
        if ap.lower() in AREA_NAMES:
            kind = 'area'
        elif ap.lower() in OBJECT_NAMES:
            kind = 'object'
        else:
            kind = 'area' if re.search(r'!\s*' + re.escape(ap) + r'\b', formula) else 'object'
        specs[ap] = dict(kind=kind, count=2 if kind == 'area' else 1)
    return specs


def _room_number(r):
    m = re.fullmatch(r'room(\d+)', r['name'])
    return int(m.group(1)) if m else None


def _where(where, rooms, area_props):
    """Rooms allowed by a 'where' rule: 'any', 'in X', 'not in X', 'outside', or room numbers/names."""
    w = (where or 'any').strip().lower()
    if w in ('', 'any', 'any room'):
        return list(rooms)
    if w.startswith('not in '):
        x = w[7:].strip()
        return [r for r in rooms if x not in r['props']]
    if w.startswith('in '):
        x = w[3:].strip()
        return [r for r in rooms if x in r['props']]
    if w.startswith('outside'):
        return [r for r in rooms if not set(r['props']) & area_props]
    names = {t.strip() for t in re.split(r'[,\s]+', w) if t.strip()}
    out = [r for r in rooms if r['name'].lower() in names or str(_room_number(r)) in names]
    if not out:
        raise ValueError(f"'{where}': no such room (use numbers like 3, 7 or names like room3)")
    return out


def _point_in_room(r, rng, m=0.7):
    xs, ys = zip(*r['polygon'])
    for _ in range(200):
        p = [round(rng.uniform(min(xs) + m, max(xs) - m), 2), round(rng.uniform(min(ys) + m, max(ys) - m), 2)]
        if _inside(p, r['polygon']):
            return p
    return [round((min(xs) + max(xs)) / 2, 2), round((min(ys) + max(ys)) / 2, 2)]


def _place(layout, specs, rng, start):
    """Labels placed into a copy of the bare layout: areas first, then objects."""
    lay = copy.deepcopy(layout)
    rooms = [r for r in lay['rooms'] if not r['name'].startswith(('corridor', 'spine'))] or lay['rooms']
    start_room = next((r for r in rooms if _inside(start, r['polygon'])), None)
    for r in lay['rooms']:
        r['props'] = []
    lay['objects'], lay['regions'] = [], []
    lay.pop('outlines', None)
    area_props = {ap for ap, sp in specs.items() if sp['kind'] == 'area'}
    areas = sorted((ap for ap in specs if specs[ap]['kind'] == 'area'),
                   key=lambda ap: ('in ' in (specs[ap].get('where') or '').lower()))
    for ap in areas:
        sp = specs[ap]
        pool = _where(sp.get('where'), rooms, area_props)
        w = (sp.get('where') or 'any').strip().lower()
        if w in ('', 'any', 'any room'):
            pool = [r for r in pool if r is not start_room] or pool
        if not w.startswith('in '):                    # no overlap unless 'in X'
            free = [r for r in pool if not set(r['props']) & area_props]
            if len(free) < int(sp['count']):
                raise ValueError(f"not enough rooms without another area label for {sp['count']} × {ap}; "
                                 f"lower the count, or use where 'in X' to allow overlap")
            pool = free
        if not pool:
            raise ValueError(f"no room satisfies '{sp.get('where')}' for area {ap}")
        for r in rng.sample(pool, min(int(sp['count']), len(pool))):
            r['props'] = sorted(set(r['props']) | {ap})
    for ap, sp in specs.items():
        if sp['kind'] != 'object':
            continue
        pool = _where(sp.get('where'), rooms, area_props)
        if not pool:
            raise ValueError(f"no room satisfies '{sp.get('where')}' for object {ap}")
        for k in range(int(sp['count'])):
            r = rng.choice(pool)
            lay['objects'].append(dict(name=f'{ap}{k}', props=[ap], at=_point_in_room(r, rng)))
    return lay


def _inside(p, poly):
    from layout_graph import point_in_polygon
    return point_in_polygon(p, poly)


def _relabel(env, lay, object_mode='add'):
    """Roadmap labels for a new placement; an object labels the nearest node of its room."""
    G = env['G']
    props = {r['name']: set(r.get('props', [])) for r in lay['rooms']}
    labels = {v: set(props.get(G.nodes[v].get('room'), ())) for v in G.nodes}
    room_of = env['meta']['room_of']
    for o in lay['objects']:
        rn = room_of(o['at'])
        cand = [v for v in G.nodes if G.nodes[v].get('room') == rn] or list(G.nodes)
        v = min(cand, key=lambda u: math.dist(G.nodes[u]['pos'], o['at']))
        labels[v] = set(o['props']) if object_mode == 'replace' else labels[v] | set(o['props'])
    return labels


def generate_for_task(W, H, seed, formula, specs, params=None, env_opts=None, base_layout=None, label_seed=None,
                      **_ignored):
    """-> (scenario, info). base_layout: label this layout instead of a new one."""
    base = copy.deepcopy(base_layout) if base_layout else make_environment(W, H, seed, labels=False, **(env_opts or {}))
    scn = S.default_scenario('graph')
    scn['formula'] = formula
    if params:
        scn['params'].update(params)
    rng = random.Random((seed if label_seed is None else label_seed) * 7919 + 1)   # label placement
    scn['layout'] = _place(base, specs, rng, base['start'])
    env = S.build(scn)
    return scn, dict(nodes=env['G'].number_of_nodes())
