"""TL Explorer: desktop app for TL-aware frontier-based exploration.
Tabs: Map, Task, Parameters, Run. Computation goes through scenario.py, as in main.py.
"""
import copy
import datetime
import json
import math
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser

import matplotlib.lines
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import LineCollection
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import config as C                                       # noqa: E402
import scenario as S                                     # noqa: E402
import explore_visual as V                               # noqa: E402
from layout_graph import build_walls, point_in_polygon, point_seg_dist, grid_map_to_layout  # noqa: E402
from benchmark_maps import make_map                      # noqa: E402
from random_env import make_environment                  # noqa: E402
import task_maps                                          # noqa: E402

SURF = '#fcfcfb'
BG = '#f5f4f0'
ACCENT = '#2a78d6'             # main actions


class _Tip:
    """Small hover tooltip."""

    def __init__(self, widget, text):
        self.w, self.text, self.top, self.job = widget, text, None, None
        widget.bind('<Enter>', lambda e: self._schedule(), add='+')
        widget.bind('<Leave>', lambda e: self._hide(), add='+')
        widget.bind('<ButtonPress>', lambda e: self._hide(), add='+')

    def _schedule(self):
        self.job = self.w.after(450, self._show)

    def _show(self):
        x, y = self.w.winfo_rootx() + 12, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.top = tk.Toplevel(self.w)
        self.top.wm_overrideredirect(True)
        self.top.wm_geometry(f'+{x}+{y}')
        tk.Label(self.top, text=self.text, justify='left', bg='#fffdf6', fg='#1f1e1c', relief='solid', bd=1,
                 wraplength=340, padx=7, pady=5, font=('DejaVu Sans', 9)).pack()

    def _hide(self):
        if self.job:
            self.w.after_cancel(self.job)
            self.job = None
        if self.top:
            self.top.destroy()
            self.top = None


def tip(widget, text):
    _Tip(widget, text)
    return widget
ROOM_FILL = '#f2f1ec'


def prop_colour(p):
    return V.register(p)[0]


def prop_marker(p):
    return V.register(p)[1]


TEMPLATES = [
    ('Search & rescue φ₁ (paper)', C.FORMULA_STR),
    ('Reach a', 'F a'),
    ('Reach a, avoid b before', '!b U a'),
    ('a, then b', 'F (a & F b)'),
    ('a and b, any order', 'F a & F b'),
    ('a then b, avoid c', '!c U (a & (!c U b))'),
    ('Garage g: no c until keys k', '!g U (!c U k)'),
    ('Garage: keys k + phone h', '(!g U (!c U k)) & (!g U (!c U h))'),
]


def main_prop(props):
    return min(props, key=V.prio) if props else None


def _area(poly):
    return sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
               for i in range(len(poly))) / 2


def _collinear_overlap(a, b, c, d, min_len=1e-6):
    """Overlap segment of two collinear segments a-b and c-d, or None."""
    if point_seg_dist(c, a, b) > 1e-6 and point_seg_dist(d, a, b) > 1e-6:
        if not (point_seg_dist(a, c, d) < 1e-6 or point_seg_dist(b, c, d) < 1e-6):
            return None
    L = math.dist(a, b)
    if L == 0:
        return None
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    if abs((c[0] - a[0]) * uy - (c[1] - a[1]) * ux) > 1e-6 or abs((d[0] - a[0]) * uy - (d[1] - a[1]) * ux) > 1e-6:
        return None
    tc, td = (c[0] - a[0]) * ux + (c[1] - a[1]) * uy, (d[0] - a[0]) * ux + (d[1] - a[1]) * uy
    lo, hi = max(0.0, min(tc, td)), min(L, max(tc, td))
    if hi - lo <= min_len:
        return None
    return ((a[0] + lo * ux, a[1] + lo * uy), (a[0] + hi * ux, a[1] + hi * uy))


TOOLS = {
    'grid': [('paint', 'Paint', 'Click or drag over cells to give them the label.'),
             ('erase', 'Erase', 'Click or drag to remove labels.'),
             ('start', 'Start', 'Click a cell to set the robot start.')],
    'graph': [('room', 'Room', 'Drag a rectangle (next to rooms, or inside one).'),
              ('door', 'Door', 'Click a wall between two rooms.'),
              ('area', 'Area', 'Drag a rectangle that gets the label.'),
              ('roomlabel', 'Label room', 'Click a room to add / remove the label.'),
              ('object', 'Object', 'Click to place a point with the label (person, keys, exit…).'),
              ('obstacle', 'Obstacle', 'Rectangle / circle: drag. Polygon: click the corners, right-click to close.'),
              ('start', 'Start', 'Click to set the robot start.'),
              ('delete', 'Delete', 'Click an object, obstacle, door, area or room to remove it.')],
}


class App:
    def __init__(self, root):
        self.root = root
        import tkinter.font as tkfont
        for name, fam, size in (('TkDefaultFont', 'DejaVu Sans', 10), ('TkTextFont', 'DejaVu Sans', 10),
                                ('TkFixedFont', 'DejaVu Sans Mono', 9), ('TkHeadingFont', 'DejaVu Sans', 10)):
            try:
                tkfont.nametofont(name).configure(family=fam, size=size)
            except tk.TclError:
                pass
        root.title('TL Explorer')
        root.geometry('1500x930')
        self.scn = S.default_scenario('grid')
        self.env = None                       # built graph (dict from scenario.build)
        self.task = None
        self.result = None
        self.check_out = None
        self.q = queue.Queue()
        self.busy = False
        self.drag = None
        root.bind('<Control-z>', self.undo)
        self.scene = None
        self.play_job = None
        self.render_proc = None
        self.save_queue = []
        self.pending = []                     # actions clicked while another job was running
        self._build_ui()
        self.redraw()
        self.root.after(100, self._poll)

    # ══════════════════════════════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        style.configure('.', background=BG)
        for w in ('TFrame', 'TLabel', 'TCheckbutton', 'TRadiobutton', 'TLabelframe'):
            style.configure(w, background=BG)
        style.configure('TLabelframe.Label', background=BG, foreground=V.INK, font=('DejaVu Sans', 10, 'bold'))
        style.configure('Head.TLabel', font=('DejaVu Sans', 10, 'bold'))
        style.configure('Muted.TLabel', foreground='#6b6a66', font=('DejaVu Sans', 9))
        style.configure('Warn.TLabel', foreground='#b3261e', font=('DejaVu Sans', 9))
        style.configure('Accent.TButton', background=ACCENT, foreground='white', font=('DejaVu Sans', 10, 'bold'),
                        padding=(10, 4), borderwidth=0)
        style.map('Accent.TButton', background=[('disabled', '#9ec5f4'), ('active', '#1c5cab')])
        style.configure('TNotebook', background=BG)
        style.configure('TNotebook.Tab', padding=(14, 5))
        self.root.configure(bg=BG)

        pw = ttk.PanedWindow(self.root, orient='horizontal')
        pw.pack(fill='both', expand=True)
        left = ttk.Frame(pw, width=420)
        right = ttk.Frame(pw)
        pw.add(left, weight=0)
        pw.add(right, weight=1)
        nb = ttk.Notebook(left)
        nb.pack(fill='both', expand=True, padx=8, pady=8)
        self.nb = nb
        self._tab_map(nb)
        self._tab_task(nb)
        self._tab_params(nb)
        self._tab_run(nb)
        self.hist_last, self.hist = {}, {'grid': [], 'graph': []}
        self._record()                                 # start of the undo history

        # figure + toolbar
        self.fig = Figure(figsize=(9, 8), facecolor=SURF)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        tb = ttk.Frame(right)
        tb.pack(side='top', fill='x')
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side='left')
        self.canvas.get_tk_widget().pack(side='top', fill='both', expand=True)
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('button_release_event', self.on_release)

        # playback bar
        pb = ttk.Frame(right, padding=(6, 4))
        pb.pack(side='top', fill='x')
        ttk.Button(pb, text='◀', width=3, command=lambda: self.step_by(-1)).pack(side='left')
        self.play_btn = ttk.Button(pb, text='▶ Play', width=8, command=self.toggle_play)
        self.play_btn.pack(side='left', padx=2)
        ttk.Button(pb, text='▶|', width=3, command=lambda: self.step_by(1)).pack(side='left')
        self.slider = ttk.Scale(pb, from_=0, to=1, orient='horizontal', command=self._slider_moved)
        self.slider.pack(side='left', fill='x', expand=True, padx=8)
        tip(ttk.Button(pb, text='Edit map', command=self.back_to_edit), 'Leave the replay and edit the map.').pack(
            side='left')
        self.status = tk.StringVar(value='Ready.')
        ttk.Label(right, textvariable=self.status, anchor='w', style='Muted.TLabel', padding=(8, 3)).pack(
            side='bottom', fill='x')

    # ── tabs ──────────────────────────────────────────────────────────────
    def _tab_map(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text='Map')
        r = ttk.Frame(f)
        r.pack(fill='x', pady=(0, 6))
        ttk.Label(r, text='Mode', style='Head.TLabel').pack(side='left', padx=(0, 10))
        self.mode_var = tk.StringVar(value='grid')
        tip(ttk.Radiobutton(r, text='Grid', value='grid', variable=self.mode_var, command=self.mode_changed),
            'Cells; moves Up / Down / Left / Right / Stay (the paper setting).').pack(side='left')
        tip(ttk.Radiobutton(r, text='Graph', value='graph', variable=self.mode_var, command=self.mode_changed),
            'A layout (rooms, doors) turned into a roadmap graph (PRM with minimum node spacing).').pack(
            side='left', padx=8)
        self.gen_holder = ttk.Frame(f)
        self.gen_holder.pack(fill='x')

        # grid generator
        g = self.gen_grid = ttk.LabelFrame(self.gen_holder, text='Grid', padding=8)
        self.n_var, self.m_var = tk.StringVar(value='20'), tk.StringVar(value='20')
        self.blocks_var, self.gseed_var = tk.StringVar(value='5'), tk.StringVar(value='0')
        ttk.Label(g, text='rows × cols').grid(row=0, column=0, sticky='w')
        ttk.Spinbox(g, from_=5, to=150, width=5, textvariable=self.n_var).grid(row=0, column=1, padx=2)
        ttk.Spinbox(g, from_=5, to=150, width=5, textvariable=self.m_var).grid(row=0, column=2, padx=2)
        ttk.Button(g, text='Empty', command=self.new_grid).grid(row=0, column=3, padx=(6, 0), sticky='ew')
        ttk.Label(g, text='blocks, seed').grid(row=1, column=0, sticky='w', pady=4)
        ttk.Spinbox(g, from_=0, to=200, width=5, textvariable=self.blocks_var).grid(row=1, column=1, padx=2)
        ttk.Spinbox(g, from_=0, to=99999, width=5, textvariable=self.gseed_var).grid(row=1, column=2, padx=2)
        tip(ttk.Button(g, text='Random', command=self.random_grid),
            'Paper Sec. VI-B benchmark: random 5×5 lower-level blocks, 2 persons, 2 exits.').grid(
            row=1, column=3, padx=(6, 0), sticky='ew')
        g.columnconfigure(3, weight=1)

        # layout generator
        g = self.gen_graph = ttk.LabelFrame(self.gen_holder, text='Layout', padding=8)
        self.W_var, self.H_var = tk.StringVar(value='18'), tk.StringVar(value='12')
        self.hseed_var = tk.StringVar(value='0')
        ttk.Label(g, text='floor (m)').grid(row=0, column=0, sticky='w')
        ttk.Entry(g, width=5, textvariable=self.W_var).grid(row=0, column=1, padx=2)
        ttk.Label(g, text='×').grid(row=0, column=2)
        ttk.Entry(g, width=5, textvariable=self.H_var).grid(row=0, column=3, padx=2)
        ttk.Label(g, text='seed').grid(row=0, column=4, padx=(8, 2))
        ttk.Spinbox(g, from_=0, to=99999, width=6, textvariable=self.hseed_var).grid(row=0, column=5)
        tip(ttk.Button(g, text='Random environment', style='Accent.TButton', command=self.random_environment),
            'Rooms, corridors and doors only (no labels). Small floors become a house with a hallway, '
            'large floors an office. Labels: Task tab → Random map for this task.').grid(
            row=1, column=0, columnspan=7, sticky='ew', pady=6)
        opt = ttk.Frame(g)
        opt.grid(row=2, column=0, columnspan=7, sticky='ew')
        self.envopt = {}
        for i, (key, label, default, hint) in enumerate((
                ('n_rooms', 'rooms', 'auto', 'Exact number of rooms (corridors not counted).'),
                ('n_corridors', 'corridors', 'auto', '0 = no hallway.'),
                ('min_room', 'min room (m)', '3', 'Smallest room side.'))):
            tip(ttk.Label(opt, text=label), hint).grid(row=i // 2, column=2 * (i % 2), sticky='w', padx=(0, 4))
            v = tk.StringVar(value=default)
            ttk.Entry(opt, width=6, textvariable=v).grid(row=i // 2, column=2 * (i % 2) + 1, sticky='w', padx=(0, 12),
                                                         pady=1)
            self.envopt[key] = v
        g.columnconfigure(6, weight=1)
        bt = ttk.Frame(g)
        bt.grid(row=3, column=0, columnspan=7, sticky='ew', pady=(6, 0))
        for i, (txt, cmd, hint) in enumerate((
                ('Empty', lambda: self.new_floor(False), 'Blank floor: draw rooms yourself.'),
                ('Open floor', lambda: self.new_floor(True), 'One big room covering the floor.'),
                ('Load…', self.load_layout, 'Load a layout file (layouts/*.json).'))):
            tip(ttk.Button(bt, text=txt, command=cmd), hint).grid(row=0, column=i, sticky='ew', padx=1)
            bt.columnconfigure(i, weight=1)

        # editing
        tf = ttk.LabelFrame(f, text='Edit', padding=8)
        tf.pack(fill='x', pady=(8, 0))
        self.tool_frame = ttk.Frame(tf)
        self.tool_frame.pack(fill='x')
        self.tool_var = tk.StringVar(value='paint')
        self.help_var = tk.StringVar()
        ttk.Label(tf, textvariable=self.help_var, style='Muted.TLabel', wraplength=370).pack(fill='x', pady=(2, 6))
        r = ttk.Frame(tf)
        r.pack(fill='x')
        tip(ttk.Label(r, text='label'), 'Any name works. Areas: paint cells, drag an area, or label a room. '
                                       'Points: Object tool.').pack(side='left')
        self.prop_var = tk.StringVar(value='d')
        self.prop_box = ttk.Combobox(r, width=10, textvariable=self.prop_var, values=['d', 'p', 's'], state='readonly')
        self.prop_box.pack(side='left', padx=4)
        self.swatch = tk.Label(r, width=2, background=prop_colour('d'), relief='solid', borderwidth=1, cursor='hand2')
        self.swatch.pack(side='left')
        self._colour_swatch(self.swatch, lambda: self.prop_var.get().strip())
        self.prop_var.trace_add('write', lambda *_: self._prop_changed())
        ttk.Button(r, text='Clear labels', command=self.clear_labels).pack(side='right')
        self.undo_btn = tip(ttk.Button(r, text='Undo', command=self.undo, state='disabled'),
                            'Undo the last map edit (Ctrl+Z).')
        self.undo_btn.pack(side='right', padx=(0, 4))
        self.opt_grid = ttk.Frame(tf)
        self.add_var = tk.BooleanVar(value=False)
        tip(ttk.Checkbutton(self.opt_grid, text='add to existing labels', variable=self.add_var),
            'Keep the labels a cell already has instead of replacing them.').pack(side='left')
        self.opt_graph = ttk.Frame(tf)
        self.snap_var = tk.BooleanVar(value=True)
        self.autodoor_var = tk.BooleanVar(value=True)
        self.live_var = tk.BooleanVar(value=True)
        self.shape_var = tk.StringVar(value='rectangle')
        self.hidden_var = tk.BooleanVar(value=False)
        self.obs_opts = ttk.Frame(self.opt_graph)    # shown only with the Obstacle tool
        tip(ttk.Label(self.obs_opts, text='shape'), 'Shape of new obstacles.').pack(side='left')
        ttk.Combobox(self.obs_opts, textvariable=self.shape_var, state='readonly', width=10,
                     values=['rectangle', 'circle', 'polygon']).pack(side='left', padx=4)
        tip(ttk.Checkbutton(self.obs_opts, text='hidden', variable=self.hidden_var),
            'Hidden obstacles are not in the robot\'s map until it senses them; '
            'then the graph is repaired.').pack(side='left', padx=(6, 0))
        self.poly_pts = []
        self.objmode_var = tk.StringVar(value='add')
        tip(ttk.Label(self.opt_graph, text='object label'),
            'add: a person inside d labels its node {d, p}.  replace: {p} only.').grid(row=1, column=0, sticky='w',
                                                                                      pady=(4, 0))
        for i, (val, txt) in enumerate((('add', 'add to area'), ('replace', 'replace'))):
            ttk.Radiobutton(self.opt_graph, text=txt, value=val, variable=self.objmode_var,
                            command=self._objmode_changed).grid(row=1, column=1 + i, sticky='w', pady=(4, 0))
        self.warn_var = tk.StringVar(value='')
        ttk.Label(tf, textvariable=self.warn_var, style='Warn.TLabel', wraplength=370, justify='left').pack(fill='x')

        r = ttk.Frame(f)
        r.pack(fill='x', pady=(10, 0))
        ttk.Button(r, text='Save scenario…', command=self.save_scenario).pack(side='left', fill='x', expand=True)
        ttk.Button(r, text='Load scenario…', command=self.load_scenario).pack(side='left', fill='x', expand=True,
                                                                               padx=(4, 0))
        self.mode_changed(init=True)

    def _tab_task(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text='Task')
        r = ttk.Frame(f)
        r.pack(fill='x')
        tip(ttk.Label(r, text='Formula (scLTL)', style='Head.TLabel'),
            'Operators: ! not, & and, | or, U until, F eventually. No G (always) or next. '
            'Any lower-case word is a proposition, e.g. kitchen, cup.').pack(side='left')
        self.tmpl_var = tk.StringVar(value=TEMPLATES[0][0])
        cb = ttk.Combobox(r, textvariable=self.tmpl_var, values=[t[0] for t in TEMPLATES], state='readonly', width=30)
        cb.pack(side='right')
        cb.bind('<<ComboboxSelected>>', lambda e: self._set_formula(dict(TEMPLATES)[self.tmpl_var.get()]))
        self.formula_txt = tk.Text(f, height=3, wrap='word', font='TkFixedFont', relief='solid', borderwidth=1)
        self.formula_txt.pack(fill='x', pady=4)
        self.formula_txt.insert('1.0', C.FORMULA_STR)
        self.formula_txt.bind('<KeyRelease>', lambda e: self._formula_changed())
        self.ap_var = tk.StringVar()
        ttk.Label(f, textvariable=self.ap_var, style='Muted.TLabel', wraplength=380).pack(anchor='w')
        r = ttk.Frame(f)
        r.pack(fill='x', pady=6)
        ttk.Button(r, text='Check', command=self.check_clicked).pack(side='left')
        self.place_btn = ttk.Button(r, text='Place missing labels →', command=self.place_missing, state='disabled')
        self.place_btn.pack(side='left', padx=4)

        gm = ttk.LabelFrame(f, text='Random map for this task', padding=8)
        gm.pack(fill='x', pady=(2, 6))
        self.spec_frame = ttk.Frame(gm)
        self.spec_frame.pack(fill='x')
        self.spec_rows, self.spec_aps = {}, None
        r = ttk.Frame(gm)
        r.pack(fill='x', pady=(6, 0))
        self.lseed_var = tk.StringVar(value='0')
        tip(ttk.Label(r, text='seed'), 'Seed of the label placement: another seed, another placement.').pack(
            side='left')
        ttk.Spinbox(r, from_=0, to=99999, width=6, textvariable=self.lseed_var).pack(side='left', padx=4)
        tip(ttk.Button(r, text='Generate map', style='Accent.TButton', command=self.generate_task_map),
            'Places the labels at random (another seed, another placement).').pack(side='right')
        self.usecur_var = tk.BooleanVar(value=True)
        tip(ttk.Checkbutton(gm, text='use the current layout', variable=self.usecur_var),
            'Place the labels on the layout shown in the Map tab (room numbers as shown). '
            'Off: generate a new random environment (floor and seed from the Map tab).').pack(anchor='w', pady=(4, 0))
        self.check_txt = tk.Text(f, height=12, wrap='word', font='TkFixedFont', background=SURF, relief='flat')
        self.check_txt.configure(state='disabled')
        self.check_txt.pack(fill='both', expand=True)
        self.missing = []
        self.root.after(200, self._formula_changed)

    def _tab_params(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text='Parameters')
        self.pvars, self.prow = {}, {}

        def rows(parent, items):
            for i, (key, label, hint) in enumerate(items):
                lb = tip(ttk.Label(parent, text=label), hint)
                lb.grid(row=i, column=0, sticky='w', pady=1)
                v = tk.StringVar()
                e = ttk.Entry(parent, width=9, textvariable=v)
                e.grid(row=i, column=1, sticky='e', padx=(8, 0), pady=1)
                parent.columnconfigure(0, weight=1)
                self.pvars[key] = v
                self.prow[key] = (lb, e)

        pl = ttk.LabelFrame(f, text='Planner', padding=8)
        pl.pack(fill='x')
        rows(pl, [('alpha1', 'α₁  information gain', 'Weight of I(x) in Eq. 3.'),
                  ('alpha2', 'α₂  task progress', 'Weight of Ω in Eq. 3.'),
                  ('alpha3', 'α₃  path-cost exponent', 'V(x) = (α₁ I + α₂ Ω) / W_p^α₃.'),
                  ('tie_seed', 'tie seed', 'Equal V(x): pick at random with this seed. Blank = lowest node id.')])

        se = self.sense_frame = ttk.LabelFrame(f, text='Sensing', padding=8)
        se.pack(fill='x', pady=8)
        self.SENSE_NAMES = {'path': 'distance', 'hops': 'hops (paper)'}
        self.sense_var = tk.StringVar(value=self.SENSE_NAMES['path'])
        self.sense_row = ttk.Frame(se)
        self.sense_row.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 4))
        tip(ttk.Label(self.sense_row, text='model'),
            'distance: what the robot can see: within r in a straight line, not through walls or obstacles, '
            'in the field of view (360° = all around; less = a cone facing the last move, 360° look at the start).  '
            'hops: nodes within h edges (paper).').pack(side='left')
        cb = ttk.Combobox(self.sense_row, textvariable=self.sense_var, values=list(self.SENSE_NAMES.values()),
                          state='readonly', width=22)
        cb.pack(side='right')
        cb.bind('<<ComboboxSelected>>', lambda e: (self._refresh_param_rows(), self.invalidate(), self.redraw()))
        sf = ttk.Frame(se)
        sf.grid(row=1, column=0, columnspan=2, sticky='ew')
        se.columnconfigure(0, weight=1)
        rows(sf, [('r_sense', 'range r (m)', 'Keep r ≥ the max edge length (radius).'),
                  ('h_graph', 'hops h', 'Sensing range in hops (hops model).'),
                  ('fov', 'field of view (°)', '360 = all around; less = a cone facing the last move.'),
                  ('h_grid', 'hops h (grid)', 'Sensing range on the grid, in cells.')])
        self.near_var = tk.BooleanVar(value=False)
        self.near_chk = tip(ttk.Checkbutton(sf, text='near field', variable=self.near_var),
                            'With a field of view below 360°: also sense the nodes one edge away, all around. Avoids rare stalls.')
        self.near_chk.grid(row=4, column=0, sticky='w', pady=(2, 0))

        rm = self.road_frame = ttk.LabelFrame(f, text='Roadmap (graph)', padding=8)
        rm.pack(fill='x')
        rows(rm, [('d_min', 'min node spacing (m)', 'd_min: no two sampled nodes are closer.'),
                  ('radius', 'max edge length (m)', 'radius: nodes closer than this (and not across a wall) '
                                                    'are connected.'),
                  ('clearance', 'wall clearance (m)', 'Minimum distance of a node from a wall.'),
                  ('door_offset', 'door node offset (m)', 'Distance of the two door nodes from the wall.'),
                  ('node_seed', 'node seed', 'Seed of the node sampling.')])
        self._params_to_ui()
        self.pvars['fov'].trace_add('write', lambda *_: self._refresh_param_rows())
        r = ttk.Frame(f)
        r.pack(fill='x', pady=(10, 4))
        ttk.Button(r, text='Reset to defaults', command=self.reset_params).pack(side='left')
        ttk.Button(r, text='Build graph', command=self.build_clicked).pack(side='right')
        self.graph_info = tk.StringVar(value='')
        ttk.Label(f, textvariable=self.graph_info, style='Muted.TLabel', wraplength=380, justify='left').pack(
            anchor='w')
        self._refresh_param_rows()

    def _refresh_param_rows(self):
        """Show only the parameters that apply to the current mode and sensing model."""
        if not hasattr(self, 'prow'):
            return
        graph = self.mode_var.get() == 'graph'
        inv = {v: k for k, v in self.SENSE_NAMES.items()}
        model = inv.get(self.sense_var.get(), 'path')
        try:
            narrow = float(self.pvars['fov'].get()) < 360
        except ValueError:
            narrow = False
        show = {'r_sense': graph and model == 'path', 'h_graph': graph and model == 'hops',
                'fov': graph and model == 'path', 'h_grid': not graph}
        for key, on in show.items():
            for w in self.prow[key]:
                (w.grid if on else w.grid_remove)()
        (self.near_chk.grid if graph and model == 'path' and narrow else self.near_chk.grid_remove)()
        (self.sense_row.grid if graph else self.sense_row.grid_remove)()
        if graph:
            self.road_frame.pack(fill='x', after=self.sense_frame)
        else:
            self.road_frame.pack_forget()

    def _tab_run(self, nb):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text='Run')
        self.ignore_var = tk.BooleanVar(value=False)
        self.autosave_var = tk.BooleanVar(value=True)
        self.autoplay_var = tk.BooleanVar(value=True)
        tip(ttk.Checkbutton(f, text='plan without commit states (ablation)', variable=self.ignore_var),
            'The planner is not told which DFA states are commit states, so a frontier that enters one '
            'gets no penalty (cf. paper Fig. 6).').pack(anchor='w')
        tip(ttk.Checkbutton(f, text='save videos and results', variable=self.autosave_var),
            'After each run: MP4, GIF, snapshots, summary, log and scenario in results/app/.').pack(anchor='w')
        ttk.Checkbutton(f, text='play when finished', variable=self.autoplay_var).pack(anchor='w')
        self.showfront_var = tk.BooleanVar(value=True)
        tip(ttk.Checkbutton(f, text='show frontiers (hover: V)', variable=self.showfront_var,
                            command=self._frontiers_toggled),
            'Frontier dots of the current decision; hover one to see V(x).').pack(anchor='w')
        r = ttk.Frame(f)
        r.pack(fill='x', pady=8)
        self.run_btn = ttk.Button(r, text='▶  Run', style='Accent.TButton', command=self.run_clicked)
        self.run_btn.pack(side='left', fill='x', expand=True)
        ttk.Button(r, text='Save now', command=self.save_outputs).pack(side='left', padx=(4, 0))
        self.open_btn = ttk.Button(r, text='Open folder', command=self.open_folder, state='disabled')
        self.open_btn.pack(side='left', padx=(4, 0))
        self.prog = ttk.Progressbar(f, mode='indeterminate')
        self.prog.pack(fill='x')
        self.result_txt = tk.Text(f, height=26, wrap='word', font='TkFixedFont', background=SURF, relief='flat')
        self.result_txt.configure(state='disabled')
        self.result_txt.pack(fill='both', expand=True, pady=(8, 0))
        self.out_dir = None

    # ── parameters ────────────────────────────────────────────────────────
    def _params_to_ui(self):
        self._loading_params = True                    # presets keep their own radius
        for k, v in self.pvars.items():
            val = self.scn['params'].get(k)
            v.set('' if val is None else str(val))
        if hasattr(self, 'objmode_var'):
            self.objmode_var.set(self.scn['params'].get('object_labels', 'add'))
        if hasattr(self, 'near_var'):
            self.near_var.set(bool(self.scn['params'].get('near', False)))
        if hasattr(self, 'sense_var'):
            m = self.scn['params'].get('sensing', 'path')
            self.sense_var.set(self.SENSE_NAMES.get('path' if m in ('cone', 'euclid') else m, self.SENSE_NAMES['path']))
            self._refresh_param_rows()
        self._loading_params = False

    def _objmode_changed(self):
        self.scn['params']['object_labels'] = self.objmode_var.get()
        self.invalidate()
        self.redraw()
        self.status.set('Objects ' + ('add their labels to the area labels of their node (e.g. {d, p}).'
                                      if self.objmode_var.get() == 'add' else
                                      'replace the area labels of their node (e.g. {p}).'))

    def _ui_to_params(self):
        p = self.scn['params']
        ints = {'h_grid', 'h_graph', 'node_seed'}
        for k, v in self.pvars.items():
            s = v.get().strip()
            if k == 'tie_seed':
                p[k] = None if s == '' else int(s)
            else:
                p[k] = int(s) if k in ints else float(s)
        p['ignore_commit'] = bool(self.ignore_var.get())
        p['object_labels'] = self.objmode_var.get()
        inv = {v: k for k, v in self.SENSE_NAMES.items()}
        p['sensing'] = inv.get(self.sense_var.get(), 'path')
        p['near'] = bool(self.near_var.get())
        self.scn['formula'] = self.formula_txt.get('1.0', 'end').strip()

    def reset_params(self):
        self.scn['params'] = dict(S.DEFAULT_PARAMS)
        self._params_to_ui()
        self.status.set('Parameters reset to the code defaults.')

    def _set_formula(self, s):
        self.formula_txt.delete('1.0', 'end')
        self.formula_txt.insert('1.0', s)
        self._formula_changed()

    def _map_props(self):
        if self.scn['mode'] == 'grid':
            return sorted({p for v in self.scn['grid']['labels'].values() for p in v})
        lay = self.scn['layout']
        ps = {p for o in lay.get('objects', []) for p in o['props']}
        ps |= {p for r_ in lay['rooms'] + lay.get('regions', []) for p in r_.get('props', [])}
        return sorted(ps)

    def _formula_changed(self):
        """Parse the formula with Spot as you type: propositions, scLTL check, picker list."""
        import spot
        f = self.formula_txt.get('1.0', 'end').strip()
        if hasattr(self, 'tmpl_var'):                  # template box follows the formula
            self.tmpl_var.set(next((name for name, fm in TEMPLATES if fm.replace(' ', '') == f.replace(' ', '')),
                                   'custom'))
        try:
            phi = spot.formula(f)
            aps = sorted(str(a) for a in spot.atomic_prop_collect(phi))
            ok = phi.is_syntactic_guarantee()
            on_map = set(self._map_props())
            miss = [a for a in aps if a not in on_map]
            txt = f"propositions: {', '.join(aps) or '-'}"
            if miss:
                txt += f"    ·    not yet on the map: {', '.join(miss)}"
            if not ok:
                txt += '\n!! not scLTL (co-safe): the method needs a guarantee formula (no G / always).'
            self.ap_var.set(txt)
            self.formula_aps = aps
        except Exception as e:                          # noqa: BLE001
            self.ap_var.set(f'!! cannot parse: {e}')
            self.formula_aps = []
        vals = list(self.formula_aps) or self._map_props()          # placeable labels = the task's
        self.prop_box.configure(values=vals)
        if vals and self.prop_var.get() not in vals:
            self.prop_var.set(vals[0])
        self._refresh_spec_rows(f)

    def _refresh_spec_rows(self, formula):
        """One row per proposition of the formula: area (rooms) or object (points), and how many."""
        aps = tuple(getattr(self, 'formula_aps', []))
        if not hasattr(self, 'spec_frame') or aps == self.spec_aps:
            return
        self.spec_aps = aps
        for w in self.spec_frame.winfo_children():
            w.destroy()
        self.spec_rows = {}
        try:
            defaults = task_maps.default_specs(formula) if aps else {}
        except Exception:                               # noqa: BLE001
            defaults = {}
        for c, h in enumerate(('', 'prop', 'kind', 'how many', 'where (rooms)')):
            ttk.Label(self.spec_frame, text=h, foreground='#52514e').grid(row=0, column=c, sticky='w')
        where_vals = ['any room', 'outside areas'] + [f'in {a}' for a in aps] + [f'not in {a}' for a in aps]
        for i, ap in enumerate(aps, start=1):
            d = defaults.get(ap, dict(kind='object', count=1))
            sw = tk.Label(self.spec_frame, width=2, background=prop_colour(ap), relief='solid', borderwidth=1,
                          cursor='hand2')
            sw.grid(row=i, column=0, padx=(0, 4), pady=1)
            self._colour_swatch(sw, lambda ap=ap: ap)
            ttk.Label(self.spec_frame, text=ap, width=7).grid(row=i, column=1, sticky='w')
            kv = tk.StringVar(value='area (rooms)' if d['kind'] == 'area' else 'object (points)')
            ttk.Combobox(self.spec_frame, textvariable=kv, state='readonly', width=15,
                         values=['area (rooms)', 'object (points)']).grid(row=i, column=2, padx=3)
            cv = tk.StringVar(value=str(d['count']))
            ttk.Spinbox(self.spec_frame, from_=1, to=20, width=3, textvariable=cv).grid(row=i, column=3, padx=3)
            wv = tk.StringVar(value='any room')
            ttk.Combobox(self.spec_frame, textvariable=wv, width=13,
                         values=[w for w in where_vals if w not in (f'in {ap}', f'not in {ap}')]).grid(
                row=i, column=4, padx=3)
            self.spec_rows[ap] = (kv, cv, wv)
        ttk.Label(self.spec_frame, text="where: pick a rule, or type room numbers, e.g. 3, 7",
                  foreground='#52514e').grid(row=len(aps) + 1, column=0, columnspan=5, sticky='w')

    def generate_task_map(self):
        try:
            self._ui_to_params()
            specs = {ap: dict(kind='area' if kv.get().startswith('area') else 'object', count=int(cv.get()),
                              where=wv.get())
                     for ap, (kv, cv, wv) in self.spec_rows.items()}
            W, H, seed = float(self.W_var.get()), float(self.H_var.get()), int(self.hseed_var.get())
            lseed = int(self.lseed_var.get())
            self._env_opts()
        except ValueError as e:
            messagebox.showerror('Random map for this task', f'invalid value: {e}')
            return
        if not specs:
            messagebox.showinfo('Random map for this task', 'The formula has no propositions.')
            return
        formula, params = self.scn['formula'], dict(self.scn['params'])
        self.status.set('Generating a map for this task…')
        env_opts = self._env_opts()
        base = None
        if self.usecur_var.get() and self.scn['mode'] == 'graph' and self.scn['layout'].get('rooms'):
            base = copy.deepcopy(self.scn['layout'])
        self._start('genmap', lambda: task_maps.generate_for_task(W, H, seed, formula, specs, label_seed=lseed,
                                                                    params=params, env_opts=env_opts,
                                                                    base_layout=base))

    def _done_genmap(self, val):
        scn, info = val
        self.mode_var.set('graph')
        self.mode_changed()
        self.scn['layout'] = scn['layout']
        self.invalidate()
        self.redraw()
        lines = [f"Map generated ({info['nodes']} nodes)."]
        self._write(self.check_txt, '\n'.join(lines))
        self.status.set('Map generated for this task.')

    def _colour_swatch(self, sw, get_prop):
        """Click: change the label's colour; right-click: default colour."""
        def pick(_e):
            p = get_prop()
            if not p:
                return
            col = colorchooser.askcolor(color=prop_colour(p), title=f"Colour of '{p}'", parent=self.root)[1]
            if col:
                self._set_colour(p, col)

        def reset(_e):
            p = get_prop()
            if p:
                self._set_colour(p, None)
        sw.bind('<Button-1>', pick)
        sw.bind('<Button-3>', reset)
        tip(sw, 'Click: change the colour of this label. Right-click: default colour.')

    def _set_colour(self, p, col):
        V.set_colour(p, col)
        self._prop_changed()
        self.spec_aps = None
        self._formula_changed()
        if self.scene is not None and self.result is not None:      # playback shown: rebuild it in place
            k = getattr(self, 'cur_k', 0)
            self._setup_playback()
            self.slider.set(k)
            self.show_step(k)
        else:
            self.redraw()

    def _prop_changed(self):
        p = self.prop_var.get().strip()
        if p:
            try:
                self.swatch.configure(background=prop_colour(p))
            except tk.TclError:
                pass

    def clear_labels(self):
        if self.scn['mode'] == 'grid':
            self.scn['grid']['labels'] = {}
        else:
            lay = self.scn['layout']
            lay['objects'], lay['regions'] = [], []
            lay.pop('outlines', None)
            for room in lay['rooms']:
                room['props'] = []
        self.invalidate()
        self.redraw()
        self._formula_changed()

    def place_missing(self):
        if not self.missing:
            return
        p = self.missing[0]
        self.prop_var.set(p)
        self.nb.select(0)
        if self.scn['mode'] == 'grid':
            self.tool_var.set('paint')
        else:
            self.tool_var.set('object')
        self._tool_help()
        self.status.set(f"Place '{p}': grid → paint cells; graph → Object tool for a point, Labelled area / "
                        f"Label a room for an area. Then check again.")

    # ── map generation ────────────────────────────────────────────────────
    def mode_changed(self, init=False):
        mode = self.mode_var.get()
        self.scn['mode'] = mode
        (self.gen_graph if mode == 'grid' else self.gen_grid).pack_forget()
        (self.gen_grid if mode == 'grid' else self.gen_graph).pack(fill='x')
        (self.opt_graph if mode == 'grid' else self.opt_grid).pack_forget()
        (self.opt_grid if mode == 'grid' else self.opt_graph).pack(fill='x', pady=(6, 0))
        for w in self.tool_frame.winfo_children():
            w.destroy()
        for i, (key, label, _) in enumerate(TOOLS[mode]):
            ttk.Radiobutton(self.tool_frame, text=label, value=key, variable=self.tool_var,
                            command=self._tool_help).grid(row=i // 4, column=i % 4, sticky='w', padx=(0, 10))
        self.tool_var.set(TOOLS[mode][0][0])
        self._tool_help()
        if mode == 'graph' and not self.scn['layout'].get('rooms'):
            self._default_layout()                     # default graph map: the paper's 20×20 map
        self._refresh_param_rows()
        if not init:
            self.invalidate()
            self.redraw()

    def _tool_help(self):
        if hasattr(self, 'obs_opts'):
            if self.tool_var.get() == 'obstacle':
                self.obs_opts.grid(row=0, column=0, columnspan=3, sticky='w')
            else:
                self.obs_opts.grid_remove()
        if getattr(self, 'poly_pts', None):          # an unfinished polygon is dropped on a tool change
            self.poly_pts = []
            self.redraw()
        for key, _, h in TOOLS[self.scn['mode']]:
            if key == self.tool_var.get():
                self.help_var.set(h)

    # ── undo (one history per mode: grid map / layout) ────────────────────
    def _map_state(self, mode=None):
        mode = mode or self.scn['mode']
        return copy.deepcopy(self.scn['grid'] if mode == 'grid' else self.scn['layout'])

    def _record(self):
        """Push the previous map if this one differs."""
        if not hasattr(self, 'hist_last'):
            self.hist_last, self.hist = {}, {'grid': [], 'graph': []}
        mode = self.scn['mode']
        cur = self._map_state()
        last = self.hist_last.get(mode)
        if last is not None and last != cur:
            self.hist[mode] = (self.hist[mode] + [last])[-50:]
        self.hist_last[mode] = cur
        if hasattr(self, 'undo_btn'):
            self.undo_btn.configure(state='normal' if self.hist[mode] else 'disabled')

    def undo(self, e=None):
        if e is not None and isinstance(e.widget, (tk.Text, tk.Entry, ttk.Entry)):
            return                                     # Ctrl+Z while typing a formula / value
        mode = self.scn['mode']
        if not getattr(self, 'hist', {}).get(mode):
            self.status.set('Nothing to undo.')
            return
        prev = self.hist[mode].pop()
        if mode == 'grid':
            self.scn['grid'] = copy.deepcopy(prev)
        else:
            self.scn['layout'] = copy.deepcopy(prev)
        self.hist_last[mode] = prev
        self.invalidate()
        self.redraw()
        self.status.set('Undone.')

    def invalidate(self):
        if self.drag != 'paint':                       # a paint stroke is recorded once, on release
            self._record()
        self.env = None
        self.result = None
        self.scene = None
        self._stop_play()
        self.edit_seq = getattr(self, 'edit_seq', 0) + 1
        self._schedule_preview()

    def _schedule_preview(self):
        """Graph mode: rebuild the roadmap ~0.6 s after the last edit."""
        if self.scn['mode'] != 'graph' or not getattr(self, 'live_var', None) or not self.live_var.get():
            return
        seq = getattr(self, 'edit_seq', 0)
        self.root.after(600, lambda: self._preview(seq))

    def _preview(self, seq):
        if seq != getattr(self, 'edit_seq', 0) or self.scn['mode'] != 'graph' or not self.scn['layout']['rooms']:
            return
        if self.scene is not None or getattr(self, 'run_seq', None) == seq:
            return                                     # a run already built this layout / playback is shown
        if self.busy:
            self.root.after(400, lambda: self._preview(seq))
            return
        try:
            scn = self._snapshot_scn()
        except ValueError:
            return
        W, H = S.layout_size(scn['layout'])
        est = 0.68 * W * H / float(scn['params']['d_min']) ** 2
        if est > 3000:
            self.status.set(f'Large layout (~{est:.0f} nodes): press "Build graph (preview)" in Parameters.')
            return
        self._start('build', lambda: (seq, S.build(scn)))
    def new_grid(self):
        n, m = int(self.n_var.get()), int(self.m_var.get())
        self.scn['grid'] = dict(n=n, m=m, labels={}, start=0)
        self.invalidate()
        self.redraw()

    def random_grid(self):
        n, m = int(self.n_var.get()), int(self.m_var.get())
        if n < 6 or m < 6:
            messagebox.showerror('Random map', 'grid must be at least 6×6')
            return
        labels = make_map(int(self.gseed_var.get()), int(self.blocks_var.get()), n=n, m=m)   # paper VI-B map
        self.scn['grid'] = dict(n=n, m=m, labels={k: sorted(v) for k, v in labels.items()}, start=0)
        self.invalidate()
        self.redraw()

    def _set_layout(self, lay, params=None, generated=False):
        self.scn['layout'] = lay
        if params:
            self.scn['params'].update(params)
            self._params_to_ui()
        sz = S.layout_size(lay)
        self.W_var.set(f'{sz[0]:g}')
        self.H_var.set(f'{sz[1]:g}')
        self.invalidate()
        self.redraw()

    def new_floor(self, open_floor):
        W, H = float(self.W_var.get()), float(self.H_var.get())
        rooms = [dict(name='floor', polygon=[[0, 0], [W, 0], [W, H], [0, H]], props=[])] if open_floor else []
        self._set_layout(dict(rooms=rooms, doors=[], regions=[], objects=[], start=[1.0, 1.0], size=[W, H]))

    def _env_opts(self):
        """Generator settings from the Map tab; 'auto' / blank -> None."""
        out = {}
        for key, v in self.envopt.items():
            t = v.get().strip().lower()
            if t in ('', 'auto'):
                continue
            if key == 'p_extra':
                out[key] = float(t) / 100.0
            elif key == 'min_room':
                out[key] = float(t)
            else:
                out[key] = int(t)
        return out

    def random_environment(self):
        """Small floor -> house; large floor -> office (random_env.py)."""
        try:
            W, H = float(self.W_var.get()), float(self.H_var.get())
            opts = self._env_opts()
            lay = make_environment(W, H, seed=int(self.hseed_var.get()), labels=False, **opts)
        except ValueError as e:
            messagebox.showerror('Random environment', str(e))
            return
        n_got = sum(1 for r in lay['rooms'] if r['name'].startswith('room'))
        if opts.get('n_rooms') and n_got < opts['n_rooms']:
            self.root.after(50, lambda: self.status.set(
                f"Only {n_got} rooms fit on {W:g} × {H:g} m with rooms of at least "
                f"{opts.get('min_room', 3):g} m (asked for {opts['n_rooms']})."))
        self._set_layout(lay, dict(d_min=C.HOUSE_GRAPH['d_min'], radius=C.HOUSE_GRAPH['radius'],
                                   clearance=C.HOUSE_GRAPH['clearance'], h_graph=C.HOUSE_H,
                                   sensing=C.GRAPH_SENSING['mode'], r_sense=C.GRAPH_SENSING['r']), generated=True)

    def _default_layout(self):
        """The paper's 20×20 map as a layout."""
        lay = grid_map_to_layout(C.N, C.M, C.NODE_LABELS, C.INITIAL_PHYSICAL_STATE)
        lay['size'] = [float(C.M), float(C.N)]
        g = C.GRIDGRAPH
        self.scn['layout'] = lay
        self.scn['params'].update(dict(d_min=g['d_min'], radius=g['radius'], clearance=g['clearance'],
                                       node_seed=g['seed'], h_graph=C.H, sensing=C.GRAPH_SENSING['mode'],
                                       r_sense=C.GRAPH_SENSING['r']))
        if hasattr(self, 'pvars'):
            self._params_to_ui()
        self.W_var.set(f'{C.M:g}')
        self.H_var.set(f'{C.N:g}')
        if hasattr(self, 'hist_last'):
            self.hist_last['graph'] = self._map_state('graph')     # the default map is not an edit

    def load_layout(self):
        path = filedialog.askopenfilename(initialdir=os.path.join(HERE, 'layouts'), filetypes=[('layout', '*.json')])
        if path:
            with open(path) as fh:
                lay = json.load(fh)
            if 'mode' in lay:
                messagebox.showinfo('Load layout', 'That is a scenario file; use "Load scenario…".')
                return
            self._set_layout(lay)

    def save_scenario(self):
        try:
            self._ui_to_params()
        except ValueError as e:
            messagebox.showerror('Parameters', f'invalid value: {e}')
            return
        path = filedialog.asksaveasfilename(initialdir=os.path.join(HERE, 'results'), defaultextension='.json',
                                            filetypes=[('scenario', '*.json')])
        if path:
            S.save(self.scn, path)
            self.status.set(f'Saved scenario {path}')

    def load_scenario(self):
        path = filedialog.askopenfilename(initialdir=os.path.join(HERE, 'results'), filetypes=[('scenario', '*.json')])
        if not path:
            return
        self.scn = S.load(path)
        self.mode_var.set(self.scn['mode'])
        self.mode_changed()
        self._set_formula(self.scn['formula'])
        self.ignore_var.set(bool(self.scn['params'].get('ignore_commit')))
        self._params_to_ui()
        self.status.set(f'Loaded {path}')

    # ══════════════════════════════════════════════════════════════════════
    # drawing (edit view)
    # ══════════════════════════════════════════════════════════════════════
    def redraw(self):
        self.fig.clear()
        ax = self.fig.add_axes([0.06, 0.05, 0.92, 0.9])
        self.ax = ax
        ax.set_facecolor(SURF)
        ax.set_aspect('equal')
        if self.scn['mode'] == 'grid':
            self._draw_grid(ax)
        else:
            self._draw_layout(ax)
        self.canvas.draw_idle()
        if hasattr(self, 'ap_var'):
            self._formula_changed()

    def _draw_grid(self, ax):
        g = self.scn['grid']
        n, m = int(g['n']), int(g['m'])
        img = np.ones((n, m, 3))
        for cell, props in g['labels'].items():
            if props:
                r, c = divmod(int(cell), m)
                if r < n:
                    img[r, c] = V._rgb(prop_colour(main_prop(props)))
        ax.imshow(img, extent=(0, m, 0, n), origin='upper', interpolation='nearest', zorder=0)
        if max(n, m) <= 40:                            # proposition letters in the cells
            fs = max(4, min(9, 260 / max(n, m)))
            for cell, props in g['labels'].items():
                props = [p for p in props if p != 'obstacle']          # obstacles: dark cell, no text
                if props:
                    r, c = divmod(int(cell), m)
                    if r < n:
                        ax.text(c + 0.5, n - 1 - r + 0.5, ','.join(sorted(props)), ha='center', va='center',
                                fontsize=fs if len(props) == 1 else fs * 0.75, fontweight='bold', zorder=1,
                                color=V._ink_on(prop_colour(main_prop(props))))
        lw = 0.6 if max(n, m) <= 40 else 0.2
        ax.add_collection(LineCollection([[(x, 0), (x, n)] for x in range(m + 1)] +
                                         [[(0, y), (m, y)] for y in range(n + 1)], colors='#d6d3cc', linewidths=lw))
        _, point = V.prop_kinds(list(range(n * m)), {int(k): set(v) for k, v in g['labels'].items()})
        for cell, props in g['labels'].items():
            r, c = divmod(int(cell), m)
            for p in point:
                if p in props and r < n:
                    ax.plot(c + 0.5, n - 1 - r + 0.5, prop_marker(p), ms=max(3, 160 / max(n, m)), mfc='white',
                            mec=V.INK, mew=0.8)
                    break
        r0, c0 = divmod(int(g['start']), m)
        ax.plot(c0 + 0.5, n - 1 - r0 + 0.5, 'o', ms=max(5, 240 / max(n, m)), color=V.ROBOT, mec='white', mew=1.5, zorder=5)
        ax.set_xlim(-0.3, m + 0.3)
        ax.set_ylim(-0.3, n + 0.3)
        ax.set_title(f'grid {n}×{m}   ·   {sum(1 for v in g["labels"].values() if v)} labelled cells   ·   '
                     f'tool: {self.tool_var.get()}', fontsize=10, color=V.INK2)

    def _draw_layout(self, ax):
        lay = self.scn['layout']
        W, H = S.layout_size(lay)
        for room in lay['rooms']:
            fc = ROOM_FILL
            if room.get('props'):
                fc = V._mix(prop_colour(main_prop(room['props'])), '#ffffff', 0.35)
            ax.add_patch(Polygon(room['polygon'], closed=True, facecolor=fc, edgecolor='none', zorder=0))
            if room.get('name') and len(lay['rooms']) <= 40:
                xs, ys = zip(*room['polygon'])
                lx, ly = room.get('label_at', ((min(xs) + max(xs)) / 2, max(ys) - 0.2))
                ax.text(lx, ly, room['name'] + (f" [{','.join(room['props'])}]" if room.get('props') else ''),
                        ha='center', va='top', fontsize=7, color=V.INK2, zorder=6)
        outl = lay.get('outlines')                     # merged outline (grid-map layouts): no row strips
        for reg in lay.get('regions', []):
            col = prop_colour(main_prop(reg['props']))
            ax.add_patch(Polygon(reg['polygon'], closed=True, facecolor=V._mix(col, '#ffffff', 0.45),
                                 edgecolor='none' if outl else V._mix(col, V.INK, 0.7), lw=0.8, zorder=1))
        if outl:
            ax.add_collection(LineCollection([o['segment'] for o in outl], linewidths=0.9, zorder=1.5,
                                             colors=[V._mix(prop_colour(main_prop(o['props'])), V.INK, 0.7) for o in outl]))
        if lay['rooms']:
            walls = build_walls(lay['rooms'], lay.get('doors', []))
            ax.add_collection(LineCollection(walls, colors=V.WALL, linewidths=2.0, zorder=5))
        for d in lay.get('doors', []):
            ax.add_collection(LineCollection([d['segment']], colors='#2a78d6', linewidths=1.0, linestyles='dashed', zorder=5))
        for o in lay.get('obstacles', []):             # known: solid; hidden: dashed outline
            hid = o.get('hidden')
            ax.add_patch(Polygon(o['polygon'], closed=True, facecolor=V.OBST, edgecolor=V.WALL, lw=1.0,
                                 fill=not hid, ls=(0, (3, 2)) if hid else '-', zorder=4))
        if self.poly_pts:                              # polygon being drawn
            px_, py_ = zip(*self.poly_pts)
            ax.plot(px_, py_, 'o-', color=V.INK, ms=4, lw=1, zorder=20)
        if self.env is not None and not self.env['grid']:
            G, L = self.env['G'], self.env['labels']
            pos = {v: G.nodes[v]['pos'] for v in G.nodes}
            if G.number_of_edges() <= 2 * V.MAX_EDGES:           # very dense roadmaps: nodes only
                ax.add_collection(LineCollection([(pos[u], pos[v]) for u, v in G.edges if u < v],
                                                 colors='#b9b6ad', linewidths=0.35, zorder=2))
            plain = getattr(self, 'plain_nodes', False)   # multi-robot app: every node white
            cols = [V._rgb(prop_colour(main_prop(L.get(v, ())))) if (L.get(v) and not plain) else (1, 1, 1)
                    for v in G.nodes]
            xy = np.array(list(pos.values()))
            ax.scatter(xy[:, 0], xy[:, 1], s=9, c=cols, edgecolors='#7c7973', linewidths=0.3, zorder=3)
        built = self.env is not None and not self.env['grid'] and self.env.get('meta')
        for o in lay.get('objects', []):
            p = main_prop(o['props'])
            v = built and self.env['meta']['obj_nodes'].get(o['name'])
            if v is not None and v is not False:
                # graph built: the object is the labelled node itself; mark where it was placed
                nxy = self.env['G'].nodes[v]['pos']
                ax.plot([o['at'][0], nxy[0]], [o['at'][1], nxy[1]], ':', color=V.INK, lw=0.9, zorder=6)
                ax.plot(*nxy, 'o', ms=8, color=prop_colour(p), mec=V.INK, mew=1.0, zorder=7)
                ax.plot(*o['at'], 'x', ms=6, color=V.INK, mew=1.4, zorder=8)
            else:
                ax.plot(*o['at'], 'o', ms=12, color=prop_colour(p), mec=V.INK, mew=1.0, zorder=7)
                ax.text(*o['at'], p, ha='center', va='center', fontsize=7, fontweight='bold', zorder=7.5,
                        color=V._ink_on(prop_colour(p)))
        ax.plot(*lay['start'], 'o', ms=11, color=V.ROBOT, mec='white', mew=2, zorder=8)
        ax.set_xlim(-0.5, W + 0.5)
        ax.set_ylim(-0.5, H + 0.5)
        ax.tick_params(labelsize=7, colors='#8a8880')
        ax.set_xticks(np.arange(0, W + 0.01, 2 if W <= 40 else 10))
        ax.set_yticks(np.arange(0, H + 0.01, 2 if H <= 40 else 10))
        ax.grid(True, color='#ebe8e2', lw=0.5, zorder=-1)
        info = ''
        if self.env is not None and not self.env['grid']:
            info = f"   ·   graph: {self.env['G'].number_of_nodes()} nodes"
            if self._warnings(self.env):
                info += f"   ·   {len(self._warnings(self.env))} warning(s)"
        ax.set_title(f'layout {W:g}×{H:g} m   ·   {len(lay["rooms"])} rooms, {len(lay.get("doors", []))} doors, '
                     f'{len(lay.get("objects", []))} objects{info}   ·   tool: {self.tool_var.get()}',
                     fontsize=10, color=V.INK2)

    # ══════════════════════════════════════════════════════════════════════
    # mouse editing
    # ══════════════════════════════════════════════════════════════════════
    def _editing(self, ev):
        return (self.scene is None and ev.inaxes is self.getattr_ax() and ev.xdata is not None
                and not self.toolbar.mode and not self.busy)

    def getattr_ax(self):
        return getattr(self, 'ax', None)

    def _snap(self, x, y):
        if self.tool_var.get() == 'obstacle':          # obstacles: fine grid (0.05 m), small ones allowed
            return round(x * 20) / 20, round(y * 20) / 20
        if self.snap_var.get():
            return round(x * 2) / 2, round(y * 2) / 2
        return x, y

    def on_press(self, ev):
        if not self._editing(ev):
            return
        tool = self.tool_var.get()
        if self.scn['mode'] == 'grid':
            self.drag = 'paint'
            self._grid_apply(ev.xdata, ev.ydata, tool)
            return
        x, y = self._snap(ev.xdata, ev.ydata)
        if tool == 'obstacle' and self.shape_var.get() == 'polygon':
            self._poly_click(x, y, ev)
            return
        if tool == 'obstacle' and self.shape_var.get() == 'circle':
            from matplotlib.patches import Circle
            circ = Circle((x, y), 0, fill=False, ec=V.INK, ls='--', lw=1, zorder=20)
            self.ax.add_patch(circ)
            label = self.ax.text(x, y, '', fontsize=8, color=V.INK, zorder=21,
                                 bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
            self.drag = ['circle', x, y, circ, (x, y), label]
            self.canvas.draw_idle()
            return
        if tool in ('room', 'area', 'obstacle'):
            rect = Rectangle((x, y), 0, 0, fill=False, ec=V.INK, ls='--', lw=1, zorder=20)
            self.ax.add_patch(rect)
            label = self.ax.text(x, y, '', fontsize=8, color=V.INK, zorder=21,
                                 bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
            self.drag = [x, y, rect, (x, y), label]
            self.canvas.draw_idle()
        else:
            self._graph_click(ev.xdata, ev.ydata, tool)

    def on_motion(self, ev):
        if self.scene is not None and hasattr(self, 'hover_box'):
            self._hover(ev)
            return
        if self.drag is None or ev.inaxes is not self.getattr_ax() or ev.xdata is None:
            return
        if self.drag == 'paint':
            self._grid_apply(ev.xdata, ev.ydata, self.tool_var.get())
            return
        if self.drag[0] == 'circle':
            _, cx, cy, circ, _, label = self.drag
            x, y = self._snap(ev.xdata, ev.ydata)
            rr = math.dist((cx, cy), (x, y))
            circ.set_radius(rr)
            self.drag[4] = (x, y)
            label.set_position((cx + rr, cy))
            label.set_text(f'r = {rr:.2f} m')
            self.canvas.draw_idle()
            return
        x0, y0, rect, _, label = self.drag
        x, y = self._snap(ev.xdata, ev.ydata)
        self.drag[3] = (x, y)
        rect.set_bounds(min(x0, x), min(y0, y), abs(x - x0), abs(y - y0))
        label.set_position((max(x0, x), max(y0, y)))
        label.set_text(f'{abs(x - x0):g} × {abs(y - y0):g} m')
        self.canvas.draw_idle()

    def on_release(self, ev):
        if self.drag is None:
            return
        d, self.drag = self.drag, None
        if d == 'paint':
            self._record()
            self.redraw()
            return
        if d[0] == 'circle':
            _, cx, cy, _, last, _ = d
            if ev.xdata is not None and ev.inaxes is self.getattr_ax():
                last = self._snap(ev.xdata, ev.ydata)
            rr = math.dist((cx, cy), last)
            if rr < 0.05:
                self.status.set('Circle too small (radius at least 0.05 m). Drag from the centre outwards.')
                self.redraw()
                return
            from world import circle_polygon
            self._add_obstacle(circle_polygon((cx, cy), rr), 'circle')
            return
        x0, y0, _, last, _ = d
        if ev.xdata is not None and ev.inaxes is self.getattr_ax():
            x1, y1 = self._snap(ev.xdata, ev.ydata)
        else:
            x1, y1 = last                              # released outside the plot: use the last position
        xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        min_side = 0.05 if self.tool_var.get() == 'obstacle' else 0.5
        if xb - xa < min_side or yb - ya < min_side:
            self.status.set(f'Rectangle too small (at least {min_side:g} m on each side). Drag to draw it.')
            self.redraw()
            return
        poly = [[xa, ya], [xb, ya], [xb, yb], [xa, yb]]
        lay = self.scn['layout']
        if self.tool_var.get() == 'obstacle':
            self._add_obstacle(poly, 'rectangle')
            return
        if self.tool_var.get() == 'room':
            ok, container = self._room_fits(poly)
            if not ok:
                self.status.set('A room must not cross another room: draw it next to rooms (sharing a wall) '
                                'or completely inside one room.')
                self.root.bell()
            else:
                names = {r_['name'] for r_ in lay['rooms']}
                k = len(lay['rooms'])
                while f'room{k}' in names:
                    k += 1
                lay['rooms'].append(dict(name=f'room{k}', polygon=poly, props=[]))
                self._grow(xb, yb)
                msg = f'Added room{k}'
                if self.autodoor_var.get():
                    msg += self._auto_door(poly, container)
                self.status.set(msg)
        else:
            lay.setdefault('regions', []).append(dict(name=f'area{len(lay.get("regions", []))}', polygon=poly,
                                                      props=[self.prop_var.get().strip() or 'd']))
            lay.pop('outlines', None)
        self.invalidate()
        self.redraw()

    def _add_obstacle(self, poly, shape):
        lay = self.scn['layout']
        if self._room_at(tuple(np.mean(poly, axis=0))) is None:
            self.status.set('An obstacle must be inside a room.')
            self.root.bell()
            self.redraw()
            return
        obs = lay.setdefault('obstacles', [])
        hid = bool(self.hidden_var.get())
        obs.append(dict(name=f'obstacle{len(obs)}', shape=shape, polygon=[[round(a, 4), round(b, 4)] for a, b in poly],
                        hidden=hid))
        self.status.set(f"Added {'hidden ' if hid else ''}{shape} obstacle"
                        + (' (the robot finds it by sensing)' if hid else ''))
        self.invalidate()
        self.redraw()

    def _poly_click(self, x, y, ev):
        """Polygon obstacle: left-click adds a corner, right-click closes it."""
        pts = self.poly_pts
        close = ev.button == 3 or (len(pts) >= 3 and math.dist(pts[0], (x, y)) < 0.3)
        if close:
            if len(pts) < 3:
                self.status.set('A polygon needs at least 3 corners.')
                return
            self.poly_pts = []
            self._add_obstacle(list(pts), 'polygon')
            return
        pts.append((x, y))
        self.status.set(f'Polygon: {len(pts)} corner(s). Right-click (or click the first corner) to close.')
        self.redraw()

    def _grow(self, x, y):
        lay = self.scn['layout']
        W, H = S.layout_size(lay)
        lay['size'] = [max(W, x), max(H, y)]

    def _door_valid(self, seg):
        (x1, y1), (x2, y2) = seg
        L = math.dist(seg[0], seg[1]) or 1
        nx_, ny_ = -(y2 - y1) / L, (x2 - x1) / L
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        on_wall = any(point_seg_dist(seg[0], r_['polygon'][i], r_['polygon'][(i + 1) % len(r_['polygon'])]) < 1e-6 and
                      point_seg_dist(seg[1], r_['polygon'][i], r_['polygon'][(i + 1) % len(r_['polygon'])]) < 1e-6
                      for r_ in self.scn['layout']['rooms'] for i in range(len(r_['polygon'])))
        return on_wall and (self._room_at((mx + 0.25 * nx_, my + 0.25 * ny_)) is not None and
                self._room_at((mx - 0.25 * nx_, my - 0.25 * ny_)) is not None)

    def _room_at(self, pt):
        """Innermost room containing pt, or None."""
        rooms = [r_ for r_ in self.scn['layout']['rooms'] if point_in_polygon(pt, r_['polygon'])]
        return min(rooms, key=lambda r_: abs(_area(r_['polygon']))) if rooms else None

    def _room_fits(self, poly):
        """New rectangle may touch rooms or lie inside one room; returns (ok, container)."""
        (xa, ya), (xb, _), (_, yb) = poly[0], poly[1], poly[2]
        probes = [(xa + (xb - xa) * i / 8, ya + (yb - ya) * j / 8) for i in range(1, 8) for j in range(1, 8)]
        container = None
        for room in self.scn['layout']['rooms']:
            inside = [point_in_polygon(p, room['polygon']) for p in probes]
            corners_in = any(xa < vx < xb and ya < vy < yb for vx, vy in room['polygon'])
            if all(inside) and not corners_in:
                if container is None or abs(_area(room['polygon'])) < abs(_area(container['polygon'])):
                    container = room
            elif any(inside) or corners_in:
                return False, None
        return True, container

    def _auto_door(self, poly, container):
        """1 m door in the middle of the longest shared wall (longest free wall if inside a room)."""
        best = None
        edges_new = [(poly[i], poly[(i + 1) % 4]) for i in range(4)]
        for room in self.scn['layout']['rooms']:
            if room['polygon'] is poly or room is container:    # never through the container's outer wall
                continue
            P = room['polygon']
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                for c, d in edges_new:
                    seg = _collinear_overlap(a, b, c, d)
                    if seg and (best is None or math.dist(*seg) > math.dist(*best[0])):
                        best = (seg, room['name'])
        if best is None and container is not None:
            P = container['polygon']
            free = [(c, d) for c, d in edges_new
                    if not any(_collinear_overlap(P[i], P[(i + 1) % len(P)], c, d) for i in range(len(P)))]
            if free:
                c, d = max(free, key=lambda e: math.dist(*e))
                best = ((c, d), container['name'])
        if best is None:
            return ' (no neighbouring room: add a door yourself, or it stays unreachable)'
        (p, q), other = best
        L = math.dist(p, q)
        if L < 1.4:
            return f' (shared wall with {other} too short for a door)'
        t0, t1 = 0.5 - 0.5 / L, 0.5 + 0.5 / L
        seg = [[round(p[0] + t * (q[0] - p[0]), 3), round(p[1] + t * (q[1] - p[1]), 3)] for t in (t0, t1)]
        self.scn['layout'].setdefault('doors', []).append(dict(segment=seg))
        return f' with a door to {other}'

    def _grid_apply(self, x, y, tool):
        g = self.scn['grid']
        n, m = int(g['n']), int(g['m'])
        c, rr = int(math.floor(x)), n - 1 - int(math.floor(y))
        if not (0 <= c < m and 0 <= rr < n):
            return
        cell = rr * m + c
        if tool == 'paint':
            p = self.prop_var.get().strip() or 'd'
            if self.add_var.get():
                g['labels'][cell] = sorted(set(g['labels'].get(cell, [])) | {p})
            else:
                g['labels'][cell] = [p]
        elif tool == 'erase':
            g['labels'].pop(cell, None)
        elif tool == 'start':
            g['start'] = cell
        self.invalidate()
        if tool == 'start':
            self.redraw()
        else:                                          # cheap update while dragging
            self.redraw()

    def _graph_click(self, x, y, tool):
        lay = self.scn['layout']
        prop = self.prop_var.get().strip() or 'd'
        pt = (x, y)
        if tool == 'door':
            best = None
            for room in lay['rooms']:
                poly = room['polygon']
                for i in range(len(poly)):
                    a, b = poly[i], poly[(i + 1) % len(poly)]
                    dd = point_seg_dist(pt, a, b)
                    if dd < 0.6 and (best is None or dd < best[0]):
                        best = (dd, a, b)
            if best is None:
                self.status.set('Click closer to a wall to place a door.')
                return
            _, a, b = best
            L = math.dist(a, b)
            ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            nx_, ny_ = -uy, ux

            def both_sides(sd):                        # is there a room on both sides of the wall here?
                px, py = a[0] + sd * ux, a[1] + sd * uy
                return (self._room_at((px + 0.25 * nx_, py + 0.25 * ny_)) is not None and
                        self._room_at((px - 0.25 * nx_, py - 0.25 * ny_)) is not None)
            step = 0.05
            ss = [k * step for k in range(int(L / step) + 1)]
            ok_s = [both_sides(sd) for sd in ss]
            spans, start = [], None
            for sd, okk in zip(ss + [None], ok_s + [False]):
                if okk and start is None:
                    start = sd
                if not okk and start is not None:
                    spans.append((start, prev))
                    start = None
                prev = sd
            spans = [(lo, hi) for lo, hi in spans if hi - lo >= 1.2]
            if not spans:
                self.status.set('No room on the other side of this wall (outside wall, or too short): '
                                'a door here would lead nowhere.')
                self.root.bell()
                return
            sc = min(max((x - a[0]) * ux + (y - a[1]) * uy, 0), L)
            lo, hi = min(spans, key=lambda sp: 0 if sp[0] <= sc <= sp[1] else min(abs(sc - sp[0]), abs(sc - sp[1])))
            c = min(max(sc, lo + 0.6), hi - 0.6)
            p1 = [round(a[0] + (c - 0.5) * ux, 3), round(a[1] + (c - 0.5) * uy, 3)]
            p2 = [round(a[0] + (c + 0.5) * ux, 3), round(a[1] + (c + 0.5) * uy, 3)]
            lay.setdefault('doors', []).append(dict(segment=[p1, p2]))
        elif tool in ('roomlabel', 'object', 'start') and self._room_at(pt) is None:
            self.status.set('Click inside a room: objects, the start and room labels must be inside a room.')
            self.root.bell()
            return
        elif tool == 'roomlabel':
            room = self._room_at(pt)
            room['props'] = [q for q in room.get('props', []) if q != prop] if prop in room.get('props', []) \
                else room.get('props', []) + [prop]
        elif tool == 'object':
            k = sum(1 for o in lay.get('objects', []) if prop in o['props'])
            lay.setdefault('objects', []).append(dict(name=f'{prop}{k}', at=[round(x, 2), round(y, 2)], props=[prop]))
        elif tool == 'start':
            lay['start'] = [round(x, 2), round(y, 2)]
        elif tool == 'delete':
            objs = lay.get('objects', [])
            near = [o for o in objs if math.dist(o['at'], pt) < 0.5]
            obst = [o for o in lay.get('obstacles', []) if point_in_polygon(pt, o['polygon'])]
            if near:
                objs.remove(near[0])
            elif obst:
                lay['obstacles'].remove(obst[-1])
            else:
                doors = [d for d in lay.get('doors', []) if point_seg_dist(pt, *d['segment']) < 0.4]
                if doors:
                    lay['doors'].remove(doors[0])
                else:
                    regs = [r_ for r_ in lay.get('regions', []) if point_in_polygon(pt, r_['polygon'])]
                    if regs:
                        lay['regions'].remove(regs[-1])
                        lay.pop('outlines', None)
                    else:
                        rooms = [r_ for r_ in lay['rooms'] if point_in_polygon(pt, r_['polygon'])]
                        if rooms:
                            gone = self._room_at(pt)
                            lay['rooms'].remove(gone)
                            # keep only doors that still have a room on both sides
                            lay['doors'] = [d for d in lay.get('doors', []) if self._door_valid(d['segment'])]
        self.invalidate()
        self.redraw()

    # ══════════════════════════════════════════════════════════════════════
    # background work
    # ══════════════════════════════════════════════════════════════════════
    def _start(self, kind, fn):
        if self.busy:                                  # queued; runs after the current job
            self.pending.append((kind, fn))
            self.status.set('Queued: starts when the current job is done…')
            return
        self.busy = True
        self.prog.start(12)
        self.run_btn.state(['disabled'])

        def work():
            try:
                self.q.put((kind, fn(), None))
            except Exception as e:                     # noqa: BLE001
                import traceback
                self.q.put((kind, None, f'{e}\n\n{traceback.format_exc(limit=3)}'))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, val, err = self.q.get_nowait()
                self.busy = False
                self.prog.stop()
                self.run_btn.state(['!disabled'])
                if err:
                    self.status.set('Error: ' + err.splitlines()[0])
                    messagebox.showerror(kind, err)
                    if self.pending and not self.busy:
                        self._start(*self.pending.pop(0))
                    continue
                getattr(self, f'_done_{kind}')(val)
                if self.pending and not self.busy:
                    self._start(*self.pending.pop(0))
        except queue.Empty:
            pass
        if self.render_proc is not None and self.render_proc.poll() is not None:
            ok = self.render_proc.returncode == 0
            self.render_proc = None
            self.status.set(f'Saved videos + results to {self.render_out}' if ok else 'Saving failed (see terminal).')
            if ok:
                self.open_btn.state(['!disabled'])
            self._next_save()
        self.root.after(100, self._poll)

    def _snapshot_scn(self):
        self._ui_to_params()
        return copy.deepcopy(self.scn)

    def build_clicked(self):
        try:
            scn = self._snapshot_scn()
        except ValueError as e:
            messagebox.showerror('Parameters', f'invalid value: {e}')
            return
        self.status.set('Building graph…')
        seq = getattr(self, 'edit_seq', 0)
        self._start('build', lambda: (seq, S.build(scn)))

    def _done_build(self, val):
        seq, env = val if isinstance(val, tuple) else (None, val)
        if seq is not None and seq != getattr(self, 'edit_seq', 0):
            return                                     # the layout changed meanwhile; a newer preview follows
        if self.scene is not None:
            return                                     # never replace a playback with the editor
        self.env = env
        G = env['G']
        und = sum(1 for u, v in G.edges if u < v)
        info = f"{G.number_of_nodes()} nodes, {und} edges, built in {env['t_build']:.1f} s"
        self.graph_info.set(info)
        self._show_warnings(env)
        self.status.set('Graph: ' + info + (f"   ·   {len(self._warnings(env))} warning(s), see Map tab"
                                            if self._warnings(env) else ''))
        self.scene = None
        self.redraw()

    @staticmethod
    def _warnings(env):
        w = list((env.get('meta') or {}).get('warnings', [])) if env else []
        return w + list(env.get('warnings', [])) if env else w

    def _show_warnings(self, env):
        w = self._warnings(env)
        self.warn_var.set('\n'.join('! ' + x for x in w))

    def check_clicked(self):
        try:
            scn = self._snapshot_scn()
        except ValueError as e:
            messagebox.showerror('Parameters', f'invalid value: {e}')
            return
        self.status.set('Checking task and map…')

        def job():
            env = S.build(scn)
            task = S.make_task(scn)
            return env, task, S.check(scn, env, task)
        self._start('check', job)

    def _done_check(self, val):
        env, task, chk = val
        self.env, self.task, self.check_out = env, task, chk
        self.missing = chk['missing']
        self._show_warnings(env)
        self.place_btn.state(['!disabled'] if self.missing else ['disabled'])
        self._write(self.check_txt, self._check_text(task, chk))
        self._formula_changed()
        self.status.set('Check done.')
        self.redraw()

    def _check_text(self, task, chk):
        lines = [f"propositions in φ : {', '.join(chk['aps'])}",
                 f"labels on the map : {', '.join(chk['on_map']) or '-'}"]
        if chk['missing']:
            lines.append(f"!! not on the map: {', '.join(chk['missing'])}")
        if chk['ignored']:
            lines.append(f"(ignored, not in φ: {', '.join(chk['ignored'])})")
        lines += ['', f"DFA states       : {', '.join(task.dfa_states)}",
                  f"commit states S_c: {', '.join(chk['commit_states']) or 'none'}",
                  'distance to accept: ' + ', '.join(f'{q}:{task.dfa_distances[q]}' for q in task.dfa_states), '']
        return '\n'.join(lines)

    def run_clicked(self):
        self.run_seq = getattr(self, 'edit_seq', 0)
        try:
            scn = self._snapshot_scn()
        except ValueError as e:
            messagebox.showerror('Parameters', f'invalid value: {e}')
            return
        self.status.set('Running…')
        self._stop_play()

        def job():
            env = S.build(scn)
            task = S.make_task(scn)
            chk = S.check(scn, env, task)
            env, task, r = S.run(scn, env, task, record=True)
            return scn, env, task, chk, r
        self._start('run', job)

    def _done_run(self, val):
        scn, env, task, chk, r = val
        self.env, self.task, self.check_out, self.result = env, task, chk, r
        self.run_scn = scn
        self._show_warnings(env)
        summ = S.summary(scn, env, task, r, chk)
        self._write(self.result_txt, self._result_text(summ, chk, r))
        self._write(self.check_txt, self._check_text(task, chk))
        self._setup_playback()
        self.status.set(f"{summ['status']}: {summ['moves']} moves, length {summ['length']} {summ['unit']}")
        if self.autoplay_var.get():
            self._goto(0)
            self.toggle_play()
        if self.autosave_var.get():
            self.save_outputs()

    def _result_text(self, s, chk, r):
        ok = s['status'] == 'satisfied'
        lines = [('[OK] TASK SATISFIED' if ok else f"[X] {s['status'].replace('_', ' ')}"), '',
                 f"moves              {s['moves']}",
                 f"trajectory length  {s['length']} {s['unit']}"]
        lines += [f"decisions          {s['decisions']}",
                  f"planning total     {s['planning_total_s']} s",
                  f"planning/decision  mean {s['planning_mean_ms']}, min {s['planning_min_ms']}, "
                  f"max {s['planning_max_ms']} ms",
                  f"graph              {s['nodes']} nodes, built in {s['build_s']} s",
                  f"product automaton  {s['product_states']} states (known part, |X_k|·|Q|)"
                  + (f", {s['product_transitions']} transitions" if s.get('product_transitions') else '')
                  + f"; full map {s['product_states_full']}",
                  f"known at end       {s['known_at_end']} / {s['nodes']}",
                  f"commit state entered while exploring: {'yes' if s['commit_while_exploring'] else 'no'}",
                  *([f"hidden found       {s['hidden_found']['obstacles']} obstacle(s), "
                     f"{s['hidden_found']['objects']} object(s); nodes {s['hidden_found']['nodes_removed']} removed, "
                     f"{s['hidden_found']['nodes_added']} added"] if s.get('hidden_found') else []),
                  '', 'decisions:']
        for d in r['decisions']:
            if d['kind'] == 'frontier':
                lines.append(f"  at {d['at']} (q={d['q']}) → frontier {d['target']}  V={d['V']:.2f}"
                             f"{'  COMMIT' if d['commit'] else ''}  [{d['n_frontiers']} frontiers: {d['n_valid']} valid, "
                             f"{d['n_frontiers'] - d['n_valid']} with V = −∞, {d['n_commit_only']} commit-only]")
            else:
                lines.append(f"  at {d['at']} (q={d['q']}) → accepting path to {d['target']}")
        return '\n'.join(lines)

    @staticmethod
    def _write(widget, text):
        widget.configure(state='normal')
        widget.delete('1.0', 'end')
        widget.insert('1.0', text)
        widget.configure(state='disabled')             # read-only

    # ── saving (separate process) ─────────────────────────────────────────
    def save_outputs(self):
        if self.result is None:
            messagebox.showinfo('Save', 'Run first.')
            return
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        tag = self.run_scn['mode'] + ('_nocommit' if self.run_scn['params'].get('ignore_commit') else '')
        self.out_dir = os.path.join(HERE, 'results', 'app', f'{stamp}_{tag}')
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, 'scenario.json')
        S.save(self.run_scn, path)
        self.save_queue.append((path, self.out_dir))     # one render at a time, in order
        self._next_save()

    def _next_save(self):
        if self.render_proc is not None or not self.save_queue:
            return
        path, out = self.save_queue.pop(0)
        self.render_out = out
        self.render_proc = subprocess.Popen([sys.executable, os.path.join(HERE, 'app_render.py'), path, out], cwd=HERE)
        self.status.set(f'Saving videos + results to {out} …' +
                        (f'  ({len(self.save_queue)} more queued)' if self.save_queue else ''))

    def open_folder(self):
        if self.out_dir:
            subprocess.Popen(['xdg-open', self.out_dir])

    # ══════════════════════════════════════════════════════════════════════
    # playback
    # ══════════════════════════════════════════════════════════════════════
    def _setup_playback(self):
        env, r = self.env, self.result
        self.fig.clear()
        ax = self.fig.add_axes([0.01, 0.09, 0.98, 0.83])
        self.ax = ax
        h = S.h_of(self.run_scn)
        self.scene = V._Scene(ax, env['G'], env['labels'], r, env['meta'], env['grid'], h, self.task,
                              env.get('sensor'))
        FRONT = '#6250d6'
        V._legend(self.fig, env['grid'], G=env['G'], labels=env['labels'],
                  extra=[matplotlib.lines.Line2D([], [], marker='o', ls='', ms=4, color=FRONT, alpha=0.8,
                                                 label='frontier (hover: V)'),
                         matplotlib.lines.Line2D([], [], marker='x', ls='', ms=5, color='#8a8880',
                                                 label='frontier ruled out')])
        self.caption = self.fig.text(0.5, 0.965, '', ha='center', va='top', fontsize=10, color=V.INK2)
        # frontiers of the shown decision; hover for V(x)
        self.front_sc = ax.scatter([], [], s=max(self.scene.s_known * 0.3, 6), color=FRONT, alpha=0.8,
                                   linewidths=0, zorder=8)
        self.front_bad = ax.scatter([], [], s=max(self.scene.s_known * 0.5, 10), marker='x', color='#8a8880',
                                    linewidths=1.1, zorder=8)       # frontiers ruled out (V = -inf)
        self.hover_box = ax.annotate('', xy=(0, 0), xytext=(14, 14), textcoords='offset points', fontsize=7.5,
                                     family='DejaVu Sans Mono', zorder=20, visible=False, color=V.INK2,
                                     bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#c9c6be', lw=0.8, alpha=0.95),
                                     arrowprops=dict(arrowstyle='-', color='#9a978f', lw=0.6))
        self.front_items = []
        self.known, self.known_k = set(), -1
        n = len(r['hist']) - 1
        self.slider.configure(to=max(n, 1))
        self.slider.set(0)
        self.show_step(0)

    def show_step(self, k):
        if self.scene is None:
            return
        r = self.result
        k = int(max(0, min(k, len(r['hist']) - 1)))
        if k < self.known_k:
            self.known, self.known_k = set(), -1
        for j in range(self.known_k + 1, k + 1):
            self.known.update(r['hist'][j]['new'])
        self.known_k = k
        self.scene.update(self.known, k)
        self.caption.set_text(V._caption(r, k, len(self.known) / self.env['G'].number_of_nodes(), self.task)
                              + '   ·   hover a frontier for V(x)')
        self._update_frontiers()
        self.cur_k = k
        self.canvas.draw_idle()

    def _frontiers_toggled(self):
        if self.scene is not None:
            self._update_frontiers()
            self.canvas.draw_idle()

    def _update_frontiers(self):
        if not self.showfront_var.get():
            self.front_items = []
            self.front_sc.set_offsets(np.zeros((0, 2)))
            self.front_bad.set_offsets(np.zeros((0, 2)))
            self.hover_box.set_visible(False)
            return
        d = getattr(self.scene, 'cur_dec', None)
        dec = self.result['decisions'][d] if d is not None else None
        vals = (dec or {}).get('values') or {}
        G = self.env['G']
        ok_ = sorted((x for x in vals if not vals[x].get('invalid')), key=lambda x: -vals[x]['V'])
        bad = [x for x in vals if vals[x].get('invalid')]
        self.front_items = [(x, G.nodes[x]['pos'], vals[x], i + 1, len(ok_), x == dec['target'])
                            for i, x in enumerate(ok_)]
        self.front_items += [(x, G.nodes[x]['pos'], vals[x], None, len(ok_), False) for x in bad]
        self.front_sc.set_offsets(np.array([G.nodes[x]['pos'] for x in ok_]).reshape(-1, 2))
        self.front_bad.set_offsets(np.array([G.nodes[x]['pos'] for x in bad]).reshape(-1, 2))
        self.hover_box.set_visible(False)

    def _hover(self, ev):
        box = self.hover_box
        if ev.inaxes is not self.ax or not self.front_items:
            if box.get_visible():
                box.set_visible(False)
                self.canvas.draw_idle()
            return
        xy = self.ax.transData.transform(np.array([it[1] for it in self.front_items]))
        dd = np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)
        i = int(np.argmin(dd))
        if dd[i] > 12:
            if box.get_visible():
                box.set_visible(False)
                self.canvas.draw_idle()
            return
        x, pos, v, rank, n, chosen = self.front_items[i]
        p = self.run_scn['params']
        if v.get('invalid'):
            txt = (f"frontier {x}   ruled out\n"
                   f"V(x) = −∞\n"
                   f"{v['why']}\n"
                   f"I(x) = {v['I']} unknown nodes")
            self._show_box(pos, txt)
            return
        unit = 'moves' if self.env['grid'] else 'm'
        om = v['omega']
        kind = 'commit penalty' if v['commit'] else ('progress' if om > 0 else 'no progress')
        txt = (f"frontier {x}   rank {rank}/{n}{'   ← chosen' if chosen else ''}\n"
               f"V(x) = {v['V']:.2f}\n"
               f"I(x) = {v['I']} unknown nodes\n"
               f"W_p  = {v['W']:.2f} {unit}\n"
               f"Ω    = {om:.2f} ({kind})\n"
               f"path ends in DFA state {v['q']}\n"
               f"= ({float(p['alpha1']):g}·{v['I']} + {float(p['alpha2']):g}·{om:.2f}) / {v['W']:.2f}"
               f"^{float(p['alpha3']):g}")
        self._show_box(pos, txt)

    def _show_box(self, pos, txt):
        box = self.hover_box
        box.xy = pos
        # keep the box inside the plot: open it towards the centre
        cx = np.mean(self.ax.get_xlim())
        cy = np.mean(self.ax.get_ylim())
        box.set_position((-14 if pos[0] > cx else 14, -14 if pos[1] > cy else 14))
        box.set_ha('right' if pos[0] > cx else 'left')
        box.set_va('top' if pos[1] > cy else 'bottom')
        box.set_multialignment('left')
        box.set_text(txt)
        box.set_visible(True)
        self.canvas.draw_idle()

    def _slider_moved(self, val):
        k = int(float(val))
        if self.scene is not None and k != getattr(self, 'cur_k', -1):
            self.show_step(k)

    def _goto(self, k):
        k = int(max(0, min(k, len(self.result['hist']) - 1)))
        self.slider.set(k)
        if k != getattr(self, 'cur_k', -1):
            self.show_step(k)

    def step_by(self, d):
        if self.scene is not None:
            self._goto(self.cur_k + d)

    def toggle_play(self):
        if self.play_job:
            self._stop_play()
        elif self.scene is not None:
            if self.cur_k >= len(self.result['hist']) - 1:
                self._goto(0)
            self.play_btn.configure(text='|| Pause')
            self._tick()

    def _tick(self):
        if self.cur_k >= len(self.result['hist']) - 1:
            self._stop_play()
            return
        self._goto(self.cur_k + 1)
        self.play_job = self.root.after(140, self._tick)

    def _stop_play(self):
        if self.play_job:
            self.root.after_cancel(self.play_job)
        self.play_job = None
        if hasattr(self, 'play_btn'):
            self.play_btn.configure(text='▶ Play')

    def back_to_edit(self):
        self._stop_play()
        self.scene = None
        self.redraw()


def main():
    root = tk.Tk()
    try:
        icon = tk.PhotoImage(file=os.path.join(HERE, 'app_icon.png'))
        root.iconphoto(True, icon)
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
