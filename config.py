# ── Environment ───────────────────────────────────────────────────────────────
# 'grid' (N x M grid), 'house' (HOUSE_LAYOUT) or 'gridgraph' (grid map as a sampled graph)
ENV = 'grid'

# ── Grid ──────────────────────────────────────────────────────────────────────
N = 20
M = 20
H = 3                   # sensor range h (Manhattan distance)

# ── House (layout -> graph) ───────────────────────────────────────────────────
HOUSE_LAYOUT = 'layouts/house.json'
HOUSE_H      = 4        # sensing range in hops (mode 'hops' only)
HOUSE_GRAPH  = dict(d_min=0.7, radius=1.2, clearance=0.25, door_offset=0.35,
                    stay_weight=1.0, seed=0)   # metres

# ── Sensing on graphs ─────────────────────────────────────────────────────────
# mode: 'path' (walking distance r, m), 'euclid' (straight line) or 'hops' (N_x^h)
# keep r >= radius
GRAPH_SENSING = dict(mode='path', r=3.0)

# ── Grid map as a sampled graph ('gridgraph') ─────────────────────────────────
GRIDGRAPH = dict(d_min=0.7, radius=1.2, clearance=0.2, stay_weight=1.0, seed=29)  # seed 29: Fig. 5

# ── Tie-breaking ──────────────────────────────────────────────────────────────
# seed for ties in V(x); 24 gives Fig. 5
TIE_SEED = 24

# ── Algorithm weights ─────────────────────────────────────────────────────────
ALPHA1 = 1
ALPHA2 = 20
ALPHA3 = 1
BETA   = 0

# ── Task specification (LTL) ──────────────────────────────────────────────────
FORMULA_STR      = "(!d U (d U (p U((d|p) U s)) )) & (F s) & (!s U p)"
ACCEPTING_STATES = {'accept_all'}
TRASH_STATE      = 'Trash'

# ── Robot initial state ───────────────────────────────────────────────────────
INITIAL_PHYSICAL_STATE = 0

# ── Grid map: node id → set of atomic propositions ─────────────────────────────────
# 'd' = lower-level (one-way) region, 'p' = person, 's' = safe exit
# Grid is N×M (20×20), cells numbered 0–399 in row-major order.
# Cells not listed here have no propositions (empty set).
NODE_LABELS = {
    10: {'d'}, 11: {'d'}, 12: {'d'}, 13: {'d'}, 14: {'d'},
    30: {'d'}, 31: {'d'}, 32: {'d'}, 33: {'d'}, 34: {'d'},
    50: {'d'}, 51: {'p'}, 52: {'d'}, 53: {'s'}, 54: {'d'},
    70: {'d'}, 71: {'d'}, 72: {'d'}, 73: {'d'}, 74: {'d'},
    90: {'d'}, 91: {'d'}, 92: {'d'}, 93: {'d'}, 94: {'d'},

   100: {'d'}, 101: {'d'}, 102: {'d'}, 103: {'d'}, 104: {'d'},
   110: {'d'}, 111: {'d'}, 112: {'d'}, 113: {'d'}, 114: {'d'},
   120: {'d'}, 121: {'d'}, 122: {'d'}, 123: {'p'}, 124: {'d'},
   140: {'d'}, 141: {'d'}, 142: {'d'}, 143: {'d'}, 144: {'d'},
   160: {'d'}, 161: {'d'}, 162: {'d'}, 163: {'d'}, 164: {'d'},
   174: {'d'}, 175: {'d'},
   180: {'d'}, 181: {'d'}, 182: {'d'}, 183: {'d'}, 184: {'d'},
   194: {'d'}, 195: {'d'},
   200: {'d'}, 201: {'d'}, 202: {'d'}, 203: {'d'}, 204: {'d'},
   214: {'d'}, 215: {'d'},

   283: {'d'}, 284: {'d'}, 285: {'d'}, 286: {'d'}, 287: {'d'},
   303: {'d'}, 304: {'d'}, 305: {'d'}, 306: {'d'}, 307: {'d'},
   315: {'d'}, 316: {'d'}, 317: {'d'}, 318: {'d'}, 319: {'d'},
   323: {'d'}, 324: {'d'}, 325: {'d'}, 326: {'d'}, 327: {'d'},
   335: {'d'}, 336: {'d'}, 337: {'d'}, 338: {'d'}, 339: {'d'},
   355: {'d'}, 356: {'d'}, 357: {'d'}, 358: {'d'}, 359: {'d'},
   375: {'d'}, 376: {'d'}, 377: {'d'}, 378: {'d'}, 379: {'d'},
   395: {'d'}, 396: {'d'}, 397: {'d'}, 398: {'d'}, 399: {'d'},
}

# Visualization colours per proposition: explore_visual.PROP_STYLE
