"""TL-aware frontier-based exploration (Alg. 1) on a graph G."""
from dataclasses import dataclass

from Helper import (
    extract_dfa_transitions_with_trash_expanded, extract_atomic_props_from_dfa,
    prune_dfa_transitions_single_ap_only, compute_dfa_distances_to_accepting,
    compute_commit_states, get_next_dfa_state, build_dfa_table,
    build_product_automaton, path_to_accepting, frontier_values, omega,
    IncrementalProduct, dijkstra, path_from_parent, frontier_values_fast,
)
import math
import random
import time
from graph_env import sense, frontiers as find_frontiers


@dataclass(frozen=True)
class Options:
    """Default = paper, LEGACY = old grid code."""
    known_only: bool = True        # Def. 8: S_p = X_k x S
    weighted: bool = True          # W_p = sum of w
    read_start_label: bool = True  # start in delta_a(s0, L(x(0)))


PAPER = Options()
LEGACY = Options(known_only=False, weighted=False, read_start_label=False)


class Task:
    """Offline phase (Sec. V-A): DFA, distances, commit states."""

    def __init__(self, formula, accepting_states=('accept_all',), trash_state='Trash',
                 commit_dot_file=None):
        self.formula = formula
        self.dfa_transitions, self.initial_state, trash_set = \
            extract_dfa_transitions_with_trash_expanded(formula)
        self.atomic_props = extract_atomic_props_from_dfa(self.dfa_transitions)
        states = set()
        for s1, _, s2 in self.dfa_transitions:
            states.update([s1, s2])
        self.dfa_states = sorted(states)
        self.accepting_states = set(accepting_states)
        self.trash_state = trash_state
        self.dfa_table = build_dfa_table(self.dfa_transitions)
        pruned = prune_dfa_transitions_single_ap_only(self.dfa_transitions, self.atomic_props)
        self.dfa_distances = compute_dfa_distances_to_accepting(
            self.dfa_states, pruned, self.accepting_states)
        commit = compute_commit_states(formula, dot_file=commit_dot_file)
        self.commit_states = [str(s) for s in commit if s not in trash_set]

    def step(self, q, label):
        return get_next_dfa_state(q, label, self.dfa_transitions, self.atomic_props)


def explore(G, true_labels, x0, task, h, alpha1=1, alpha2=20, alpha3=1,
            opts=PAPER, max_iters=10000, record=False, impl='fast', tie_seed=None, sensor=None,
            world=None):
    """
    Alg. 1. true_labels: node -> propositions, revealed by sensor(x) (None = N_x^h).
    tie_seed: None = lowest id among equal V(x), int = random tie. world: hidden obstacles.
    """
    tie_rng = None if tie_seed is None else random.Random(tie_seed)
    cone = getattr(sensor, 'mode', None) == 'cone' or getattr(sensor, 'directional', False)
    sense_at = sensor if sensor is not None else (lambda x, heading=None: sense(G, x, h))
    fast = impl == 'fast' and opts.known_only and opts.weighted
    if (cone or world is not None) and not fast:
        raise ValueError("cone sensing / hidden obstacles need the paper setting with impl='fast'")
    # heading of the last move (cone sensing); None = 360 deg
    hd = [None]

    def angle(a, b):
        (ax, ay), (bx, by) = G.nodes[a]['pos'], G.nodes[b]['pos']
        return math.atan2(by - ay, bx - ax)
    PA = IncrementalProduct(G, task.dfa_states, task.dfa_table, task.atomic_props) if fast else None
    timing = dict(product=0.0, search=0.0, frontier=0.0)
    plan_times = []
    pending_product = [0.0]                            # product updates since last decision
    n_states = G.number_of_nodes()                     # |X| in Eq. (2)
    known = set()
    labels = {}                                        # revealed part of L
    if not opts.known_only:
        labels = {v: set() for v in G.nodes}           # unknown = no label

    hist = []

    changes = []                                       # graph repairs since the last hist entry

    def repair(x, heading):
        """Repair G until nothing new is found."""
        hit = False
        for _ in range(20):
            ch = world.step(sense_at(x, heading), x, heading)
            if not ch:
                break
            hit = True
            gone = set(ch['removed'])
            t = time.perf_counter()
            PA.remove(gone & known, ch['removed_edges'])
            known.difference_update(gone)
            for v in gone:
                labels.pop(v, None)
            if hasattr(sense_at, 'refresh'):
                sense_at.refresh()
            dt = time.perf_counter() - t
            timing['product'] += dt
            pending_product[0] += dt
            changes.append(ch)
        return hit

    def take_changes():
        out = list(changes)
        changes.clear()
        return out

    def reveal(x, heading=None):
        if world is not None:
            repaired[0] = repair(x, heading)
        new = sense_at(x, heading) - known
        for v in new:
            labels[v] = set(true_labels.get(v, set()))
        known.update(new)
        if fast:
            t = time.perf_counter()
            PA.add(new, labels)
            dt = time.perf_counter() - t
            timing['product'] += dt
            pending_product[0] += dt
        return new

    repaired = [False]
    cur = x0
    new = reveal(cur, hd[0])
    q = task.initial_state
    if opts.read_start_label:
        q = task.step(q, labels[cur])
    traj, qs, cost = [cur], [q], 0.0
    if record:
        hist.append(dict(x=cur, q=q, new=sorted(new), event='start', h=hd[0], graph=take_changes()))

    def path_ok(path):                                 # rest of the path still in G?
        return all(v in G for v in path) and all(G.has_edge(a, b) for a, b in zip(path, path[1:]))

    seen_states = set()                                # stall guard
    decisions = []
    mismatches = 0
    commit_while_exploring = False                     # entered S_c before an accepting path was known
    status = 'max_iters'

    for _ in range(max_iters):
        t0 = time.perf_counter()
        start = (cur, q)
        if fast:
            t1 = t0
            dist, parent = dijkstra(PA.succ, start)    # for line 17 and Eq. (3)
            goals = [st for st in dist if st[1] in task.accepting_states]
            acc = path_from_parent(parent, min(goals, key=lambda st: (dist[st], st))) if goals else None
        else:
            ts_states = known if opts.known_only else G.nodes
            P = build_product_automaton(G, ts_states, task.dfa_states, task.dfa_table,
                                        labels, task.atomic_props)
            t1 = time.perf_counter()
            timing['product'] += t1 - t0
            acc = path_to_accepting(P, start, task.accepting_states, weighted=opts.weighted)
        timing['search'] += time.perf_counter() - t1
        if acc:
            plan_times.append(pending_product[0] + time.perf_counter() - t0)
            decisions.append(dict(kind='accept', at=cur, q=q, target=acc[-1][0], path=[v for v, _ in acc]))
            blocked = False
            for i_s, (v, qq) in enumerate(acc[1:], start=1):    # Alg. 1 line 17
                cost += G[cur][v].get('weight', 1)
                if v != cur:
                    hd[0] = angle(cur, v)
                cur, q = v, qq
                new = reveal(cur, hd[0])
                traj.append(cur)
                qs.append(q)
                if record:
                    hist.append(dict(x=cur, q=q, new=sorted(new), event='accepting path', plan=len(decisions) - 1,
                                     h=hd[0], graph=take_changes()))
                if repaired[0] and not path_ok([u for u, _ in acc[i_s:]]):
                    blocked = True                     # replan
                    break
            if not blocked:
                status = 'satisfied'
                break
            continue

        key = (cur, q, len(known), world.rev if world is not None else 0)
        if key in seen_states:
            status = 'stalled'                         # nothing new learned
            break
        seen_states.add(key)
        t2 = time.perf_counter()
        F = sorted(find_frontiers(G, known))
        if not F:
            status = 'no_frontier'                     # Alg. 1 line 7
            break

        if cone:                                       # I(x) at the arrival heading
            vals, info = _cone_values(G, dist, parent, start, F, known, sense_at, angle, hd[0], task,
                                      n_states, alpha1, alpha2, alpha3)
        else:
            info = {x: len(sense_at(x) - known) for x in F}      # Eq. (1)
        if cone:
            pass
        elif fast:
            vals = frontier_values_fast(dist, parent, start, F, info, task.dfa_states,
                                        task.commit_states, task.trash_state, n_states,
                                        task.dfa_distances, alpha1, alpha2, alpha3)
        else:
            vals = frontier_values(P, start, F, info, task.dfa_states, task.commit_states,
                                   task.trash_state, n_states, task.dfa_distances,
                                   alpha1, alpha2, alpha3, weighted=opts.weighted)
        timing['frontier'] += time.perf_counter() - t2
        plan_times.append(pending_product[0] + time.perf_counter() - t0)
        pending_product[0] = 0.0
        valid = [x for x in F if vals[x][1] is not None]
        if not valid:
            status = 'no_safe_frontier'                # Alg. 1 line 15 (V_max = -inf)
            break
        vmax = max(vals[x][0] for x in valid)
        tied = [x for x in valid if vals[x][0] == vmax]
        best = tied[0] if (tie_rng is None or len(tied) == 1) else tie_rng.choice(tied)
        sp = vals[best][1]
        n_commit_frontiers = sum(1 for x in valid if vals[x][1][-1][1] in task.commit_states)
        decisions.append(dict(kind='frontier', at=cur, q=q, target=best, V=vals[best][0],
                              q_planned=sp[-1][1], commit=sp[-1][1] in task.commit_states,
                              n_frontiers=len(F), n_valid=len(valid),
                              n_commit_only=n_commit_frontiers, path=[v for v, _ in sp]))
        if record:                                     # terms of Eq. (3)
            fv = {}
            for x in valid:
                V_x, sp_x = vals[x]
                qf = sp_x[-1][1]
                W_x = sum(G[a][b].get('weight', 1) for (a, _), (b, _) in zip(sp_x, sp_x[1:])) if opts.weighted \
                    else len(sp_x) - 1
                fv[x] = dict(V=V_x, I=info[x], W=W_x, q=qf, commit=qf in task.commit_states,
                             omega=omega(q, qf, task.commit_states, task.trash_state, n_states,
                                         task.dfa_distances, alpha1, alpha2))
            for x in F:                                # V = -inf
                if x in fv:
                    continue
                if fast and (x, task.trash_state) in dist:
                    why = 'every path to it violates the task (ends in the trash state)'
                elif fast:
                    why = 'not reachable through known space'
                else:
                    why = 'no path that keeps the task satisfiable'
                fv[x] = dict(V=float('-inf'), I=info.get(x, 0), W=None, q=None, commit=False, omega=None,
                             invalid=True, why=why)
            decisions[-1]['values'] = fv

        if q in task.accepting_states:
            break
        for i_s, (v, q_plan) in enumerate(sp[1:], start=1):    # Alg. 1 line 16
            q = task.step(q, labels.get(v, set()))
            cost += G[cur][v].get('weight', 1)
            if v != cur:
                hd[0] = angle(cur, v)
            cur = v
            new = reveal(cur, hd[0])
            traj.append(cur)
            qs.append(q)
            commit_while_exploring |= q in task.commit_states
            if q != q_plan:
                mismatches += 1                        # executed != planned
            if record:
                hist.append(dict(x=cur, q=q, new=sorted(new), event='to frontier', target=best,
                                 V=vals[best][0], commit=q in task.commit_states,
                                 plan=len(decisions) - 1, h=hd[0], graph=take_changes()))
            if repaired[0] and not path_ok([u for u, _ in sp[i_s:]]):
                break                                  # replan

    return dict(traj=traj, qs=qs, cost=cost, steps=len(traj) - 1, status=status,
                final_q=q, plan_mismatches=mismatches, commit_while_exploring=commit_while_exploring, decisions=decisions,
                n_known=len(known), hist=hist, timing=timing, plan_times=plan_times,
                n_product=len(known) * len(task.dfa_states),          # |S_p| = |X_k| x |Q| (Def. 8)
                n_product_edges=sum(len(l) for l in PA.succ.values()) if fast else None,
                found_obstacles=list(world.found_obs) if world is not None else [],
                found_objects=list(world.found_obj) if world is not None else [])


def _cone_values(G, dist, parent, start, F, known, sensor, angle, heading_now, task, n_states,
                 alpha1, alpha2, alpha3):
    """Eq. (3) with I(x) from the cone at the arrival heading."""
    q0 = start[1]
    vals, info = {}, {}
    for x in F:
        best = (float('-inf'), None, 0)
        for q in task.dfa_states:
            t = (x, q)
            if q == task.trash_state or t not in dist:
                continue
            prev = parent[t][0] if parent.get(t) is not None else None
            hdg = angle(prev, x) if prev is not None and prev != x else heading_now
            I = len(sensor(x, hdg) - known)
            om = omega(q0, q, task.commit_states, task.trash_state, n_states, task.dfa_distances, alpha1, alpha2)
            wp = dist[t] or 1
            v = (alpha1 * I + alpha2 * om) / (wp ** alpha3)
            if v > best[0]:
                best = (v, t, I)
        vals[x] = (best[0], path_from_parent(parent, best[1]) if best[1] is not None else None)
        info[x] = best[2]
    return vals, info
