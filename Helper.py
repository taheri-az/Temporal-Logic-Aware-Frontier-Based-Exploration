"""
scLTL -> DFA, commit states (Def. 6-7), Delta_phi, product automaton (Def. 8), V(x) (Eq. 3).
"""
import spot
import buddy
from graphviz import Digraph
from itertools import product
import re
import networkx as nx
from collections import deque


def compute_commit_states(phi, dot_file=None, fmt="pdf"):
    """
    Given an LTL formula phi, translate it to a deterministic, complete DFA,
    build its full self-product automaton,
    and compute the commit states.

    Commit states q ≠ init_state such that from (init_state, q) there is a path
    to (p_accept, q_non_accept) in the product.

    Args:
      phi (str): LTL formula string.
      dot_file (str or None): If provided, save the product graph visualization to this file.
      fmt (str): Format for the graph output, default 'pdf'.

    Returns:
      List[int]: The list of commit states in the original DFA.
    """

    # 1) Translate formula → deterministic, complete DFA
    dfa = spot.translate(phi, 'deterministic', 'complete')
    n = dfa.num_states()
    bdd_dict = dfa.get_dict()
    init_state = dfa.get_init_state_number()

    # 2) Identify accepting and non-accepting states
    accept_states = {s for s in range(n) if dfa.state_is_accepting(s)}
    non_accept_states = set(range(n)) - accept_states

    # 3) Prepare false BDD constant
    false_bdd = buddy.bddfalse

    # 4) Initialize graphviz Digraph if requested
    dot = None
    if dot_file:
        dot = Digraph(comment=f"Full Self-Product of '{phi}'",
                      filename=dot_file,
                      format=fmt)
        for p in range(n):
            for q in range(n):
                dot.node(f"{p},{q}", label=f"{p},{q}", shape="circle")

    # 5) Build adjacency for the product automaton
    adj = {(p, q): [] for p in range(n) for q in range(n)}
    for p in range(n):
        for tr_p in dfa.out(p):
            for q in range(n):
                for tr_q in dfa.out(q):
                    joint = tr_p.cond & tr_q.cond
                    if joint == false_bdd:
                        continue
                    p2, q2 = tr_p.dst, tr_q.dst
                    adj[(p, q)].append((p2, q2))
                    if dot:
                        lbl = spot.bdd_format_formula(bdd_dict, joint)
                        dot.edge(f"{p},{q}", f"{p2},{q2}", label=lbl)

    # 6) Compute commit states
    commit_states = []
    for q in range(n):
        if q == init_state:
            continue
        start = (init_state, q)
        seen = {start}
        stack = [start]
        found = False
        while stack and not found:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
                    p2, q2 = v
                    if (p2 in accept_states) and (q2 in non_accept_states):
                        found = True
                        break
        if found:
            commit_states.append(q)

 
    return commit_states


def prune_dfa_transitions_single_ap_only(dfa_transitions, atomic_props):
    """
    Filters DFA transitions to keep only those where exactly one atomic proposition is True.

    Args:
        dfa_transitions (list of tuples): Each tuple is (current_state, [condition], next_state)
        atomic_props (list of str): List of atomic propositions, e.g., ['s', 'p', 'd']

    Returns:
        list of tuples: Filtered DFA transitions
    """
    pruned_transitions = []

    for (current_state, conditions, next_state) in dfa_transitions:
        for cond in conditions:
            # Count number of atomic props that are True in this condition
            true_count = 0
            for ap in atomic_props:
                # Check if atomic proposition appears positively (without !)
                if f'{ap}' in cond and f'!{ap}' not in cond:
                    true_count += 1
            if true_count == 1:
                pruned_transitions.append((current_state, [cond], next_state))

    return pruned_transitions


def compute_dfa_distances_to_accepting(dfa_states, dfa_transitions, accepting_states):
    """
    Compute the shortest distance (in number of transitions) from each DFA state
    to the nearest accepting state, using a list of transitions.

    Parameters
    ----------
    dfa_states : list
        List of DFA states.
    dfa_transitions : list
        List of tuples (q, [formula], q_next)
    accepting_states : set or list
        Accepting DFA states.

    Returns
    -------
    dfa_distances : dict
        Mapping: state -> distance to nearest accepting state (int or float('inf') if unreachable)
    """

    # Initialize distances: all infinity
    dfa_distances = {q: float('inf') for q in dfa_states}

    # BFS queue starting from all accepting states
    queue = deque()
    for acc in accepting_states:
        if acc in dfa_states:
            dfa_distances[acc] = 0
            queue.append(acc)

    # Build a reverse adjacency map: next_state -> list of previous states
    reverse_adj = {q: [] for q in dfa_states}
    for q, obs_list, q_next in dfa_transitions:
        reverse_adj[q_next].append(q)

    # BFS over the reverse DFA graph
    while queue:
        current = queue.popleft()
        current_dist = dfa_distances[current]

        for prev in reverse_adj[current]:
            if dfa_distances[prev] == float('inf'):
                dfa_distances[prev] = current_dist + 1
                queue.append(prev)

    # print("dfaaaa",dfa_distances)
    return dfa_distances


def delta_phi(q_start, q_final, dfa_distances):
    if q_start not in dfa_distances or q_final not in dfa_distances:
        return float('-inf')

    d0 = dfa_distances[q_start]
    df = dfa_distances[q_final]

    if d0 == float('inf') or df == float('inf'):
        return float('-inf')

    return d0 - df


def get_next_dfa_state(current_dfa_state, node_label, dfa_transitions, atomic_props):
    """
    Compute the next DFA state given the current state and node label.

    Parameters
    ----------
    current_dfa_state : str
        Current DFA state.
    node_label : set
        Set of atomic propositions active at the node, e.g., {'s', 'd'}.
    dfa_transitions : list of tuples
        DFA transitions of the form (q, [formula], q_next).
    atomic_props : list
        AP ordering used by the DFA's transition formulas.

    Returns
    -------
    next_state : str or None
        Next DFA state if a transition exists, otherwise None.
    """
    obs_formula = _obs_formula(node_label, atomic_props)

    for q, formulas, q_next in dfa_transitions:
        if q != current_dfa_state or len(formulas) != 1:
            continue
        if formulas[0] == obs_formula:
            return q_next

    return None


def extract_dfa_transitions_with_trash_expanded(formula):
    # Translate formula into deterministic complete DFA
    dfa = spot.translate(formula, 'deterministic', 'complete')
    
    # Get the BDD dictionary
    bdd_dict = dfa.get_dict()
    num_states = dfa.num_states()

    # Identify Trash states (sink non-accepting states)
    is_sink = [False] * num_states
    trash_states_set = set()  # Store original state indices that are trash
    for s in range(num_states):
        outgoing = list(dfa.out(s))
        if len(outgoing) == 1:
            tr = outgoing[0]
            if tr.dst == s and tr.cond == buddy.bddtrue and not dfa.state_is_accepting(s):
                is_sink[s] = True
                trash_states_set.add(s)

    # Map state index to names
    state_names = {}
    for i in range(num_states):
        if dfa.state_is_accepting(i):
            state_names[i] = "accept_all"
        elif is_sink[i]:
            state_names[i] = "Trash"
        else:
            state_names[i] = str(i)

    # Extract initial state index and name
    initial_state_index = dfa.get_init_state_number()
    initial_state_name = state_names[initial_state_index]
    # print(f"Initial state index: {initial_state_index}")
    # print(f"Initial state name: {initial_state_name}")

    # Get atomic propositions actually used in the automaton
    atomic_props = [str(ap) for ap in dfa.ap()]

    # Generate all possible valuations (full minterms)
    all_valuations = list(product([False, True], repeat=len(atomic_props)))

    # Helper: convert valuation to formula string
    def valuation_to_formula(valuation):
        return ' && '.join([prop if val else f'!{prop}' for prop, val in zip(atomic_props, valuation)])

    # Helper: check if valuation satisfies the transition condition
    def valuation_satisfies(cond_bdd, valuation):
        val_bdd = buddy.bddtrue
        for prop, val in zip(atomic_props, valuation):
            var_num = bdd_dict.varnum(prop)
            var_bdd = buddy.bdd_ithvar(var_num)
            if not val:
                var_bdd = buddy.bdd_not(var_bdd)
            val_bdd = buddy.bdd_and(val_bdd, var_bdd)
        product_bdd = buddy.bdd_and(cond_bdd, val_bdd)
        return product_bdd != buddy.bddfalse

    # Extract and expand transitions
    expanded_transitions = []
    for s in range(num_states):
        for tr in dfa.out(s):
            src = state_names[s]
            dst = state_names[tr.dst]
            cond_bdd = tr.cond

            for valuation in all_valuations:
                if valuation_satisfies(cond_bdd, valuation):
                    cond_str = valuation_to_formula(valuation)
                    expanded_transitions.append((src, [cond_str], dst))

    return expanded_transitions, initial_state_name, trash_states_set


def extract_atomic_props_from_dfa(dfa_transitions):
    """
    Extract atomic propositions in the exact order used by the DFA's own
    transition formulas, so observation strings match DFA edge labels.
    """
    if not dfa_transitions:
        return []

    first_formula = dfa_transitions[0][1][0]
    tokens = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', first_formula)
    keywords = {'X', 'G', 'F', 'U', 'R', 'W', 'M', 'true', 'false',
                'True', 'False', 'not', 'and', 'or'}

    atomic_props, seen = [], set()
    for tok in tokens:
        if tok not in keywords and tok not in seen:
            atomic_props.append(tok)
            seen.add(tok)
    return atomic_props


def _obs_formula(label_set, atomic_props):
    """
    Convert a set of active propositions into the DFA observation string,
    e.g. {'p'} with aps ['s','p','d'] -> "!s && p && !d".
    """
    if not atomic_props:
        return 'true'
    return ' && '.join(ap if ap in label_set else f"!{ap}" for ap in atomic_props)

# ══════════════════════════════════════════════════════════════════════════════
# Product automaton P = T x A over a graph (paper Def. 8)
# ══════════════════════════════════════════════════════════════════════════════
def build_dfa_table(dfa_transitions):
    """(q, observation string) -> q'. Built once per formula."""
    table = {}
    for q, obs_list, q_next in dfa_transitions:
        for formula in obs_list:
            table[(q, formula)] = q_next
    return table


def build_product_automaton(G, ts_states, dfa_states, dfa_table, labels, atomic_props):
    """Product P = T x A over ts_states (Def. 8: ts_states = X_k), edge weights from G."""
    ts = sorted(ts_states)
    ts_set = set(ts)
    P = nx.DiGraph()
    for v in ts:
        for q in dfa_states:
            P.add_node((v, q))
    for v in ts:
        succ = {}
        for v2 in G.successors(v):
            if v2 not in ts_set:
                continue
            obs = _obs_formula(labels.get(v2, set()), atomic_props)
            w = G[v][v2].get('weight', 1)
            for q in dfa_states:
                q2 = dfa_table.get((q, obs))
                if q2 is not None:
                    succ.setdefault(q, []).append(((v2, q2), w))
        for q in dfa_states:
            for dst, w in sorted(succ.get(q, [])):
                P.add_edge((v, q), dst, weight=w)
    return P


def path_to_accepting(P, start, accepting_states, weighted=True):
    """Alg. 1 line 17: min-weight (or fewest-hop) path from `start` to F_a, or None."""
    if start not in P:
        return None
    if weighted:
        dist, paths = nx.single_source_dijkstra(P, start, weight='weight')
        goals = [s for s in dist if s[1] in accepting_states]
        if not goals:
            return None
        best = min(goals, key=lambda s: (dist[s], s))
        return paths[best]
    # BFS
    parent = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur[1] in accepting_states:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        for nxt in P.successors(cur):
            if nxt not in parent:
                parent[nxt] = cur
                queue.append(nxt)
    return None


def omega(q0, qf, commit_states, trash_state, n_states, dfa_distances, alpha1, alpha2):
    """Task progress metric Omega(s_p), Eq. (2)."""
    if qf == trash_state:
        return float('-inf')
    if qf in commit_states:
        return -alpha1 * n_states / float(alpha2)
    return delta_phi(q0, qf, dfa_distances)


def frontier_values(P, start, frontier_list, info_gain, dfa_states, commit_states,
                    trash_state, n_states, dfa_distances, alpha1, alpha2, alpha3,
                    weighted=True):
    """V(x) (Eq. 3), max over copies (x, q), q != trash. Returns {x: (V, s_p or None)}."""
    q0 = start[1]
    if weighted:
        dist, paths = (nx.single_source_dijkstra(P, start, weight='weight')
                       if start in P else ({}, {}))
    out = {}
    for x in frontier_list:
        best_v, best_sp = float('-inf'), None
        for q in dfa_states:
            target = (x, q)
            if q == trash_state or target not in P:
                continue
            if weighted:
                if target not in dist:
                    continue
                sp, wp = paths[target], dist[target]
            else:
                try:
                    sp = nx.shortest_path(P, source=start, target=target)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                wp = len(sp) - 1
            qf = sp[-1][1]
            om = omega(q0, qf, commit_states, trash_state, n_states, dfa_distances, alpha1, alpha2)
            if wp == 0:
                wp = 1
            v = (alpha1 * info_gain[x] + alpha2 * om) / (wp ** alpha3)
            if v > best_v:
                best_v, best_sp = v, sp
        out[x] = (best_v, best_sp)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Incremental product (known_only + weighted)
# ══════════════════════════════════════════════════════════════════════════════
class IncrementalProduct:
    """P = T x A over X_k (Def. 8), extended as X_k grows."""

    def __init__(self, G, dfa_states, dfa_table, atomic_props):
        self.G, self.Q, self.table, self.aps = G, dfa_states, dfa_table, atomic_props
        self.known = set()
        self.obs = {}
        self.succ = {}

    def _add_edges(self, u, v, w):
        o = self.obs[v]
        for q in self.Q:
            q2 = self.table.get((q, o))
            if q2 is not None:
                self.succ[(u, q)].append(((v, q2), w))

    def add(self, new_nodes, labels):
        new = [v for v in sorted(new_nodes) if v not in self.known]
        if not new:
            return
        self.known.update(new)
        new_set = set(new)
        touched = set()
        for v in new:
            self.obs[v] = _obs_formula(labels.get(v, set()), self.aps)
            for q in self.Q:
                self.succ[(v, q)] = []
        for v in new:
            for v2 in self.G.successors(v):              # new -> known
                if v2 in self.known:
                    self._add_edges(v, v2, self.G[v][v2].get('weight', 1))
            touched.add(v)
            for u in self.G.predecessors(v):              # old known -> new
                if u in self.known and u not in new_set:
                    self._add_edges(u, v, self.G[u][v].get('weight', 1))
                    touched.add(u)
        for u in touched:
            for q in self.Q:
                self.succ[(u, q)].sort()

    def remove(self, nodes, edges=()):
        """Drop removed nodes and edges (hidden obstacles)."""
        nodes = set(nodes) & self.known
        rm_e = set(edges)
        if not nodes and not rm_e:
            return
        for v in nodes:
            for q in self.Q:
                self.succ.pop((v, q), None)
            self.obs.pop(v, None)
        self.known -= nodes
        for (u, q), lst in self.succ.items():
            if any(t[0][0] in nodes or (u, t[0][0]) in rm_e for t in lst):
                self.succ[(u, q)] = [t for t in lst if t[0][0] not in nodes and (u, t[0][0]) not in rm_e]

    def __contains__(self, s):
        return s in self.succ


def dijkstra(succ, start):
    """Dijkstra on {state: [(state', w), ...]}. Returns (dist, parent)."""
    from heapq import heappush, heappop
    from itertools import count
    dist, seen, parent = {}, {start: 0}, {start: None}
    c = count()
    fringe = [(0, next(c), start)]
    while fringe:
        d, _, v = heappop(fringe)
        if v in dist:
            continue
        dist[v] = d
        for u, w in succ.get(v, ()):
            vu = d + w
            if u in dist:
                continue
            if u not in seen or vu < seen[u]:
                seen[u] = vu
                parent[u] = v
                heappush(fringe, (vu, next(c), u))
    return dist, parent


def path_from_parent(parent, target):
    path = []
    while target is not None:
        path.append(target)
        target = parent[target]
    return path[::-1]


def frontier_values_fast(dist, parent, start, frontier_list, info_gain, dfa_states,
                         commit_states, trash_state, n_states, dfa_distances,
                         alpha1, alpha2, alpha3):
    """frontier_values(weighted=True) from a precomputed Dijkstra result."""
    q0 = start[1]
    out = {}
    for x in frontier_list:
        best_v, best_t = float('-inf'), None
        for q in dfa_states:
            t = (x, q)
            if q == trash_state or t not in dist:
                continue
            om = omega(q0, q, commit_states, trash_state, n_states, dfa_distances, alpha1, alpha2)
            wp = dist[t] or 1
            v = (alpha1 * info_gain[x] + alpha2 * om) / (wp ** alpha3)
            if v > best_v:
                best_v, best_t = v, t
        out[x] = (best_v, path_from_parent(parent, best_t) if best_t is not None else None)
    return out
