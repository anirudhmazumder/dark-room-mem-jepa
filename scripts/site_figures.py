"""SVG figures for the project page (M7), generated from ``results/*.json``.

``BLOCKS`` maps a generated-block name to a function returning inline SVG markup:

* ``fig_memory_gain``: revisit memory gain relative to the control error
  (``MG_rel = MG / E_ctrl``) per detour bin, memory model vs no-memory model,
  with the 95% cluster-bootstrap intervals stored in ``results/memory_gain.json``
  (``main[bin][model]["MG_rel"]`` and ``["MG_rel_ci"]``).
* ``fig_task_success``: pooled task success of the four agents with the 95%
  Wilson intervals stored in ``results/task_success.json``
  (``table["pooled"][agent]["success" | "ci95" | "n_success" | "n"]``).

Each block returns two ``<svg>`` elements: a wide one (class ``dr-fig-wide``)
and a narrow one for phones (class ``dr-fig-narrow``). The page's CSS shows one
of them (see ``site_src/figures/preview.html`` for the rules). All colours are
CSS custom properties (``var(--name, fallback)``) so the figures follow the
page's light / dark theme. Every number in the generated text comes from the
JSON (or from the axis range chosen below, for tick labels).

The architecture diagram (``site_src/figures/architecture.svg`` and
``architecture_narrow.svg``) is drawn by :func:`architecture_svg`; it contains
no numbers. Regenerate the files and the preview page with::

    uv run python scripts/site_figures.py --write

Same JSON in, byte-identical SVG out (no randomness, no timestamps, fixed float
formatting). Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "site_src" / "figures"

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'

# Light-mode fallbacks, used only when the page does not define the variable
# (e.g. the SVG opened on its own). The page defines the real values.
FALLBACK = {
    "bg": "#fcfcfb",
    "surface": "#f3f2ee",
    "fg": "#1b1b1a",
    "muted": "#5a5954",
    "line": "#d6d5cf",
    "mem": "#2a78d6",
    "nomem": "#eb6834",
    "other": "#8a8984",
    "accent": "#1c5cab",
}


def v(name: str) -> str:
    return f"var(--{name}, {FALLBACK[name]})"


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    with open(RESULTS / f"{name}.json") as f:
        return json.load(f)


def f1(x: float) -> str:
    """Fixed coordinate formatting (deterministic, compact)."""
    s = f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s


def pct(x: float) -> str:
    """Same rounding as scripts/readme_numbers.py, with a real minus sign."""
    s = f"{100 * x:.0f}%"
    if s == "-0%":
        s = "0%"
    return s.replace("-", "−")


def bin_label(b: str) -> str:
    return b.replace("-", "–")


def t(x, y, s, cls="t", anchor=None, extra="") -> str:
    a = f' text-anchor="{anchor}"' if anchor else ""
    return f'<text x="{f1(x)}" y="{f1(y)}" class="{cls}"{a}{extra}>{escape(s, quote=False)}</text>'


def svg_open(sid: str, w: int, h: int, cls: str, title: str, desc: str, css: str) -> str:
    """Opening tag, <title> and <desc>. The title is the accessible name (aria-labelledby) and the
    desc the accessible description (aria-describedby), so assistive technology announces a short
    name followed by the full text alternative. The page shows one of the two variants of each
    figure and hides the other with display:none, which also removes it from the accessibility tree."""
    return (
        f'<svg id="{sid}" class="{cls}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="100%" role="img" aria-labelledby="{sid}-title" aria-describedby="{sid}-desc" '
        f'preserveAspectRatio="xMidYMid meet">'
        f'<title id="{sid}-title">{escape(title, quote=False)}</title>'
        f'<desc id="{sid}-desc">{escape(desc, quote=False)}</desc>'
        f"<style>{css}</style>"
    )


def base_css(sid: str, body_px: int, small_px: int, bold_px: int) -> str:
    p = f"#{sid}"
    return (
        f"{p}{{font-family:{FONT};overflow:visible}}"
        f"{p} text{{fill:{v('fg')};font-size:{body_px}px}}"
        f"{p} .m{{fill:{v('muted')}}}"
        f"{p} .s{{font-size:{small_px}px}}"
        f"{p} .b{{font-weight:600;font-size:{bold_px}px}}"
    )


# --------------------------------------------------------------------------
# Memory-gain figure
# --------------------------------------------------------------------------

MG_SERIES = [  # (json key, direct label, css var, marker shape)
    ("episodic", "memory model", "mem", "circle"),
    ("none", "no-memory model", "nomem", "square"),
]
MG_Y = (-0.2, 1.0)            # "a little below 0 to 1"
MG_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _marker(shape: str, x: float, y: float, r: float, color: str, ring: str) -> str:
    st = f'style="fill:{v(color)};stroke:{v(ring)};stroke-width:2"'
    if shape == "circle":
        return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{f1(r)}" {st}/>'
    s = r * 1.8
    return f'<rect x="{f1(x - s / 2)}" y="{f1(y - s / 2)}" width="{f1(s)}" height="{f1(s)}" rx="1.5" {st}/>'


def _mg_data():
    mg = load("memory_gain")
    bins = list(mg["main"].keys())
    out = {}
    for key, *_ in MG_SERIES:
        out[key] = [(mg["main"][b][key]["MG_rel"], mg["main"][b][key]["MG_rel_ci"], mg["main"][b]["n_rev_used"])
                    for b in bins]
    return mg, bins, out


def _mg_ci_level() -> str:
    """Interval level from memory_gain.json config.bootstrap (e.g. '95% percentile intervals')."""
    m = re.search(r"(\d+)%", load("memory_gain")["config"]["bootstrap"])
    return f"{m.group(1)}%"


def _mg_desc(bins, data) -> str:
    epi = [d[0] for d in data["episodic"]]
    non = data["none"]
    rest = [d[0] for d in non[1:]]
    widest = max(d[1][1] - d[1][0] for d in data["episodic"])
    zero_in = sum(1 for d in non[1:] if d[1][0] <= 0 <= d[1][1])
    return (
        f"Dot chart with {_mg_ci_level()} intervals. Horizontal axis: steps since the agent was last at the place it walks back into, "
        f"in bins from {bin_label(bins[0])} to {bin_label(bins[-1])}. Vertical axis: how much smaller the prediction error "
        "is when returning to a place than when entering a new place (revisit gain divided by the new-place error). "
        f"Memory model: {pct(min(epi))} to {pct(max(epi))} in every bin, a flat line; its widest interval spans "
        f"{100 * widest:.0f} percentage points. "
        f"No-memory model: {pct(non[0][0])} in the {bin_label(bins[0])} bin, where the place is still in its two most recent frames, "
        f"then between {pct(min(rest))} and {pct(max(rest))}; its interval includes zero in {zero_in} of those "
        f"{len(rest)} bins."
    )


def _mg_svg(narrow: bool) -> str:
    mg, bins, data = _mg_data()
    if narrow:
        sid, W, H = "dr-mg-n", 380, 420
        L, R, T, B = 50, 366, 52, 344
        body, small, bold = 14, 13, 15
    else:
        sid, W, H = "dr-mg-w", 800, 430
        L, R, T, B = 66, 590, 52, 350
        body, small, bold = 15, 14, 16
    y0, y1 = MG_Y

    def Y(val):
        return B - (val - y0) / (y1 - y0) * (B - T)

    band = (R - L) / len(bins)

    def X(i):
        return L + band * (i + 0.5)

    css = base_css(sid, body, small, bold) + (
        f"#{sid} .grid{{stroke:{v('line')};stroke-width:1}}"
        f"#{sid} .zero{{stroke:{v('muted')};stroke-width:1.5}}"
    )
    title = "Memory gain on returning to a place, by detour length"
    o = [svg_open(sid, W, H, f"dr-fig dr-fig-{'narrow' if narrow else 'wide'}", title, _mg_desc(bins, data), css)]

    # y title (horizontal, above the plot)
    o.append(t(L - (40 if narrow else 52), 22, "Prediction error drop on returning, vs. a new place", "b"))
    # grid + ticks
    for tv in MG_TICKS:
        yy = Y(tv)
        o.append(f'<line x1="{f1(L)}" x2="{f1(R)}" y1="{f1(yy)}" y2="{f1(yy)}" class="{"zero" if tv == 0 else "grid"}"/>')
        o.append(t(L - 8, yy + 5, pct(tv), "m s", "end"))
    # x ticks
    for i, b in enumerate(bins):
        o.append(t(X(i), B + 24, bin_label(b), "m s", "middle"))
    o.append(t((L + R) / 2, B + 54, "steps since the agent was last here", "t", "middle"))

    # series
    names = dict((k, lab) for k, lab, *_ in MG_SERIES)
    for key, label, col, shape in MG_SERIES:
        pts = data[key]
        line = " ".join(f"{f1(X(i))},{f1(Y(p[0]))}" for i, p in enumerate(pts))
        o.append(f'<polyline points="{line}" style="fill:none;stroke:{v(col)};stroke-width:2;stroke-opacity:0.55"/>')
        for i, (val, ci, n) in enumerate(pts):
            x = X(i)
            lo, hi = Y(ci[0]), Y(ci[1])
            change = f"{pct(val)} smaller" if val >= 0 else f"{pct(-val)} larger"
            tip = (f"{names[key]}, {bin_label(bins[i])} steps since last here: error {change} than in a new place "
                   f"({_mg_ci_level()} interval {pct(ci[0])} to {pct(ci[1])}; {n} returns)")
            o.append(f"<g><title>{escape(tip, quote=False)}</title>")
            o.append(f'<line x1="{f1(x)}" x2="{f1(x)}" y1="{f1(lo)}" y2="{f1(hi)}" style="stroke:{v(col)};stroke-width:2"/>')
            for yy in (lo, hi):
                o.append(f'<line x1="{f1(x - 5)}" x2="{f1(x + 5)}" y1="{f1(yy)}" y2="{f1(yy)}" style="stroke:{v(col)};stroke-width:2"/>')
            o.append(_marker(shape, x, Y(val), 5.5, col, "bg"))
            # invisible, larger hit target for the native tooltip
            o.append(f'<rect x="{f1(x - 14)}" y="{f1(min(lo, Y(val)) - 10)}" width="28" '
                     f'height="{f1(abs(hi - lo) + 20)}" style="fill:transparent"/></g>')

    # direct labels
    if narrow:
        # memory model: above its line, in the empty band below 100%
        top_ci = max(d[1][1] for d in data["episodic"])
        o.append(t(R, Y(top_ci) - 12, MG_SERIES[0][1], "b", "end"))
        # no-memory model: below the lowest whisker of the last three bins
        low_ci = min(d[1][0] for d in data["none"][-3:])
        o.append(t(R, Y(low_ci) + 20, MG_SERIES[1][1], "b", "end"))
    else:
        for key, label, col, shape in MG_SERIES:
            last = data[key][-1][0]
            yy = Y(last)
            o.append(_marker(shape, R + 22, yy, 5.5, col, "bg"))
            o.append(t(R + 34, yy + 5, label, "b"))
        # annotation for the short-detour bump of the no-memory model
        # placed just above the 50% gridline (clear of it and of the point below)
        o.append(t(X(0) + 14, Y(0.5) - 22, "still in its two", "m s"))
        o.append(t(X(0) + 14, Y(0.5) - 6, "most recent frames", "m s"))
    o.append("</svg>")
    return "".join(o)


def fig_memory_gain() -> str:
    return _mg_svg(False) + "\n" + _mg_svg(True)


# --------------------------------------------------------------------------
# Task-success figure
# --------------------------------------------------------------------------

TS_AGENTS = [  # (json key, label as in README, css var)
    ("episodic_mem_on", "memory ON (memory model)", "mem"),
    ("none", "memory OFF (no-memory model)", "nomem"),
    ("episodic_mem_off", "memory model with its memory emptied", "other"),
    ("random", "random moves", "other"),
]


def _bar(x0: float, x1: float, y: float, h: float, col: str) -> str:
    """Bar anchored at x0 with a 4px rounded data end at x1."""
    r = min(4.0, max(0.0, x1 - x0))
    d = (f"M{f1(x0)},{f1(y)} H{f1(x1 - r)} Q{f1(x1)},{f1(y)} {f1(x1)},{f1(y + r)} "
         f"V{f1(y + h - r)} Q{f1(x1)},{f1(y + h)} {f1(x1 - r)},{f1(y + h)} H{f1(x0)} Z")
    return f'<path d="{d}" style="fill:{v(col)}"/>'


def _ts_svg(narrow: bool) -> str:
    ts = load("task_success")
    pooled = ts["table"]["pooled"]
    n = pooled[TS_AGENTS[0][0]]["n"]
    steps = ts["config"]["return_steps"]
    if narrow:
        sid, W = "dr-ts-n", 380
        L, R = 16, 300
        row, bar_h, top = 64, 18, 52
        body, small, bold = 14, 13, 15
    else:
        sid, W = "dr-ts-w", 800
        L, R = 300, 680
        row, bar_h, top = 46, 20, 56
        body, small, bold = 15, 14, 16
    H = top + row * len(TS_AGENTS) + 40

    def X(val):
        return L + val * (R - L)

    css = base_css(sid, body, small, bold) + f"#{sid} .grid{{stroke:{v('line')};stroke-width:1}}"
    desc = "Horizontal bar chart with 95% Wilson intervals. " + "; ".join(
        f"{lab}: {pct(pooled[k]['success'])} ({pooled[k]['n_success']} of {pooled[k]['n']}, "
        f"interval {pct(pooled[k]['ci95'][0])} to {pct(pooled[k]['ci95'][1])})" for k, lab, _ in TS_AGENTS) + "."
    o = [svg_open(sid, W, H, f"dr-fig dr-fig-{'narrow' if narrow else 'wide'}",
                  f"Share of {n} test episodes in which the agent got back to the key within {steps} steps", desc, css)]
    o.append(t(L if narrow else 16, 20, f"Reached the key within {steps} steps", "b"))
    o.append(t(L if narrow else 16, 40, f"each agent ran the same {n} test episodes; lines show 95% intervals", "m s")
             if not narrow else t(L, 40, f"each agent: the same {n} test episodes", "m s"))
    plot_bot = top + row * len(TS_AGENTS)
    for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line x1="{f1(X(tv))}" x2="{f1(X(tv))}" y1="{top}" y2="{plot_bot}" class="grid"/>')
        o.append(t(X(tv), plot_bot + 22, pct(tv), "m s", "middle"))
    for i, (k, lab, col) in enumerate(TS_AGENTS):
        p = pooled[k]
        if narrow:
            y_lab = top + row * i + 22
            y = y_lab + 8
            o.append(t(L, y_lab, lab, "t"))
        else:
            y = top + row * i + (row - bar_h) / 2
            o.append(t(L - 12, y + bar_h / 2 + 5, lab, "t", "end"))
        tip = (f"{lab}: {p['n_success']} of {p['n']} episodes ({pct(p['success'])}), "
               f"95% interval {pct(p['ci95'][0])} to {pct(p['ci95'][1])}")
        o.append(f"<g><title>{escape(tip, quote=False)}</title>")
        o.append(_bar(L, X(p["success"]), y, bar_h, col))
        lo, hi = X(p["ci95"][0]), X(p["ci95"][1])
        ym = y + bar_h / 2
        o.append(f'<line x1="{f1(lo)}" x2="{f1(hi)}" y1="{f1(ym)}" y2="{f1(ym)}" style="stroke:{v("fg")};stroke-width:1.5"/>')
        for xx in (lo, hi):
            o.append(f'<line x1="{f1(xx)}" x2="{f1(xx)}" y1="{f1(ym - 6)}" y2="{f1(ym + 6)}" style="stroke:{v("fg")};stroke-width:1.5"/>')
        o.append(t(max(hi, X(p["success"])) + 10, ym + 5, pct(p["success"]), "b"))
        o.append("</g>")
    o.append("</svg>")
    return "".join(o)


def fig_task_success() -> str:
    return _ts_svg(False) + "\n" + _ts_svg(True)


BLOCKS = {
    "fig_memory_gain": fig_memory_gain,
    # fig_task_success is kept as a function but not used: the page shows the table (orchestrator, M7 phase 2).
    # Both variants of the architecture diagram (the page CSS shows one); resolved at call time.
    "fig_architecture": lambda: architecture_svg(False) + "\n" + architecture_svg(True),
}


# --------------------------------------------------------------------------
# Architecture diagram (no numbers; written to site_src/figures/*.svg)
# --------------------------------------------------------------------------

# The agent's wandering path through the 12x12 memory grid, ending at the
# agent's current cell (last entry). Illustrative only.
GRID_N = 12
PATH = [(1, 10), (2, 10), (2, 9), (3, 9), (4, 9), (4, 8), (4, 7), (5, 7), (6, 7), (7, 7), (8, 7), (8, 6),
        (9, 6), (9, 5), (9, 4), (9, 3), (8, 3), (7, 3), (6, 3), (6, 4), (5, 4), (4, 4), (4, 5), (5, 5), (6, 5)]
READ_RADIUS_STEPS = 2   # Manhattan radius of an episodic read (brain/memory.py); drawn, never printed


def _arch_css(sid: str, body: int, bold: int) -> str:
    p = f"#{sid}"
    return base_css(sid, body, body, bold) + (
        f"{p} .box{{fill:{v('surface')};stroke:{v('muted')};stroke-width:1.3}}"
        f"{p} .mbox{{fill:{v('surface')};stroke:{v('mem')};stroke-width:1.6}}"
        f"{p} .dbox{{fill:none;stroke:{v('muted')};stroke-width:1.3;stroke-dasharray:6 5}}"
        f"{p} .arr{{fill:none;stroke:{v('muted')};stroke-width:1.6}}"
        f"{p} .marr{{fill:none;stroke:{v('mem')};stroke-width:2}}"
        f"{p} .darr{{fill:none;stroke:{v('muted')};stroke-width:1.4;stroke-dasharray:5 4}}"
        f"{p} .ah{{fill:{v('muted')}}}"
        f"{p} .mah{{fill:{v('mem')}}}"
        f"{p} .cell{{fill:{v('bg')};stroke:{v('line')};stroke-width:1}}"
        f"{p} .wall{{fill:{v('muted')};stroke:{v('line')};stroke-width:1}}"
        f"{p} .seen{{fill:{v('mem')};fill-opacity:0.28}}"
        f"{p} .rseen{{fill:{v('mem')};fill-opacity:0.6}}"
        f"{p} .rd{{fill:none;stroke:{v('mem')};stroke-width:2}}"
        f"{p} .ink{{fill:none;stroke:{v('fg')};stroke-width:2;stroke-linecap:round}}"
        f"{p} .dot{{fill:{v('fg')}}}"
        f"{p} .fan{{fill:none;stroke:{v('muted')};stroke-width:1.4;stroke-dasharray:4 4;stroke-opacity:0.8}}"
        f"{p} .best{{fill:none;stroke:{v('mem')};stroke-width:2.6;stroke-linejoin:round}}"
        f"{p} .frame{{fill:none;stroke:{v('fg')};stroke-width:1.6}}"
    )


def _defs(sid: str) -> str:
    m = []
    for name, cls in (("a", "ah"), ("m", "mah")):
        m.append(f'<marker id="{sid}-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                 f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="{cls}"/></marker>')
    return "<defs>" + "".join(m) + "</defs>"


def _arrow(sid: str, d: str, kind: str = "arr") -> str:
    mk = "m" if kind == "marr" else "a"
    return f'<path d="{d}" class="{kind}" marker-end="url(#{sid}-{mk})"/>'


def _key(x: float, y: float, s: float = 1.0) -> str:
    """Small key glyph: ring at (x, y), shaft to the right with two teeth."""
    r = 4.5 * s
    return (f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{f1(r)}" class="ink"/>'
            f'<path d="M{f1(x + r)},{f1(y)} H{f1(x + r + 11 * s)} M{f1(x + r + 7 * s)},{f1(y)} V{f1(y + 4 * s)} '
            f'M{f1(x + r + 11 * s)},{f1(y)} V{f1(y + 5 * s)}" class="ink"/>')


def _flashlight(x: float, y: float, c: float) -> str:
    """5x5 flashlight view: a wall row on top, floor, the key, the agent in the centre."""
    o = []
    for r in range(5):
        for k in range(5):
            o.append(f'<rect x="{f1(x + k * c)}" y="{f1(y + r * c)}" width="{f1(c)}" height="{f1(c)}" '
                     f'class="{"wall" if r == 0 else "cell"}"/>')
    o.append(_key(x + 1.3 * c, y + 3.5 * c, c / 26))
    o.append(f'<circle cx="{f1(x + 2.5 * c)}" cy="{f1(y + 2.5 * c)}" r="{f1(c * 0.24)}" class="dot"/>')
    o.append(f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(5 * c)}" height="{f1(5 * c)}" class="frame"/>')
    return "".join(o)


def _latent(x: float, y: float, w: float, h: float, n: int = 6) -> str:
    o = []
    for i in range(n):
        o.append(f'<rect x="{f1(x + i * w)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" class="mbox"/>')
    return "".join(o)


def _grid(x: float, y: float, c: float, drow: int = 0) -> tuple[str, tuple[float, float]]:
    """Memory grid. Returns markup and the centre of the agent's cell."""
    path = [(cc, rr + drow) for cc, rr in PATH]
    seen = set(path)
    ac, ar = path[-1]
    near = {(cc, rr) for cc in range(GRID_N) for rr in range(GRID_N)
            if abs(cc - ac) + abs(rr - ar) <= READ_RADIUS_STEPS}
    o = []
    for rr in range(GRID_N):
        for cc in range(GRID_N):
            o.append(f'<rect x="{f1(x + cc * c)}" y="{f1(y + rr * c)}" width="{f1(c)}" height="{f1(c)}" class="cell"/>')
    for cc, rr in sorted(seen):
        cls = "rseen" if (cc, rr) in near else "seen"
        o.append(f'<rect x="{f1(x + cc * c)}" y="{f1(y + rr * c)}" width="{f1(c)}" height="{f1(c)}" class="{cls}"/>')
    for cc, rr in sorted(near):
        o.append(f'<rect x="{f1(x + cc * c + 1)}" y="{f1(y + rr * c + 1)}" width="{f1(c - 2)}" height="{f1(c - 2)}" class="rd"/>')
    cx, cy = x + (ac + 0.5) * c, y + (ar + 0.5) * c
    o.append(f'<circle cx="{f1(cx)}" cy="{f1(cy)}" r="{f1(c * 0.27)}" class="dot"/>')
    o.append(f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(GRID_N * c)}" height="{f1(GRID_N * c)}" class="frame"/>')
    return "".join(o), (cx, cy)


def _fan(x0: float, y0: float, dx: float, dy: float) -> str:
    """Several imagined futures fanning out; the best one (highlighted) ends at the key."""
    shapes = [(-1.0, -0.6, -0.9), (-0.4, -0.8, -0.3), (0.3, 0.1, 0.6), (0.8, 1.0, 0.7)]
    best = (0.1, -0.3, -0.05)
    o = []
    for a, b, c in shapes:
        pts = [(x0, y0), (x0 + dx, y0 + a * dy * 0.5), (x0 + 2 * dx, y0 + b * dy), (x0 + 3 * dx, y0 + c * dy)]
        o.append('<polyline points="' + " ".join(f"{f1(px)},{f1(py)}" for px, py in pts) + '" class="fan"/>')
    pts = [(x0, y0), (x0 + dx, y0 + best[0] * dy), (x0 + 2 * dx, y0 + best[1] * dy), (x0 + 3 * dx, y0 + best[2] * dy)]
    o.append('<polyline points="' + " ".join(f"{f1(px)},{f1(py)}" for px, py in pts) + '" class="best"/>')
    ex, ey = pts[-1]
    o.append(_key(ex + 9, ey, 1.0))
    o.append(f'<circle cx="{f1(x0)}" cy="{f1(y0)}" r="5" class="dot"/>')
    return "".join(o)


ARCH_TITLE = "How the agent's brain works"
ARCH_DESC = (
    "The flashlight view (what the agent sees) goes into the encoder, a small network that turns it into a latent, "
    "a list of numbers. Each latent is written into memory, filed under the grid cell the agent stands on; "
    "memory has one slot per cell and the newest latent replaces the older one. The agent's grid position comes "
    "from the game. When predicting, memory reads back the stored latents of nearby cells, up to two steps away, "
    "as memory tokens. The predictor takes the latest latents and actions plus the memory tokens and guesses the "
    "next latent. The planner tries many action sequences through the predictor, scores each imagined future with "
    "the key detector, and takes the first step of the best one; the game then shows the next view. "
    "A separate memory panel decoder turns stored latents back into pictures for the demo: it is for drawing only "
    "and never trains or steers the agent."
)


def architecture_svg(narrow: bool = False) -> str:
    if narrow:
        return _arch_narrow()
    sid, W, H = "dr-arch-w", 960, 520
    o = [svg_open(sid, W, H, "dr-arch dr-arch-wide", ARCH_TITLE, ARCH_DESC, _arch_css(sid, 14, 16)), _defs(sid)]

    # loop: chosen step -> game -> next view
    o.append(_arrow(sid, "M850,67 V36 H84 V58"))
    o.append(t(467, 27, "the chosen step is taken in the game, which shows the next view", "m", "middle"))

    # flashlight view
    o.append(_flashlight(24, 62, 24))
    o.append(t(84, 206, "Flashlight view", "b", "middle"))
    o.append(t(84, 225, "what the agent sees", "m", "middle"))
    o.append(_arrow(sid, "M146,122 H182"))

    # encoder
    o.append('<rect x="184" y="92" width="120" height="60" rx="8" class="box"/>')
    o.append(t(244, 118, "Encoder", "b", "middle"))
    o.append(t(244, 138, "small network", "m", "middle"))
    o.append(_arrow(sid, "M304,122 H338"))

    # latent
    o.append(t(376, 102, "latent", "b", "middle"))
    o.append(_latent(340, 112, 12, 20))
    o.append(t(376, 152, "a list of numbers", "m", "middle"))
    o.append(_arrow(sid, "M412,122 H468"))

    # predictor
    o.append('<rect x="470" y="67" width="210" height="110" rx="8" class="box"/>')
    o.append(t(575, 92, "Predictor", "b", "middle"))
    o.append(t(575, 116, "latest latents + actions", "t", "middle"))
    o.append(t(575, 136, "+ memory tokens", "t", "middle"))
    o.append(t(575, 158, "→ guesses the next latent", "t", "middle"))

    # predictor <-> planner
    o.append(_arrow(sid, "M758,105 H682"))
    o.append(t(720, 96, "try actions", "m", "middle"))
    o.append(_arrow(sid, "M680,145 H756"))
    o.append(t(720, 166, "imagined", "m", "middle"))

    # planner
    o.append('<rect x="760" y="67" width="180" height="270" rx="8" class="box"/>')
    o.append(t(850, 92, "Planner", "b", "middle"))
    o.append(t(850, 114, "imagines many futures", "t", "middle"))
    o.append(t(850, 132, "and scores each with", "t", "middle"))
    o.append(t(850, 150, "the key detector", "t", "middle"))
    o.append(_fan(784, 228, 34, 52))
    o.append(t(850, 308, "takes the first step", "t", "middle"))
    o.append(t(850, 326, "of the best one", "t", "middle"))

    # memory grid
    gx, gy, gc = 330, 280, 15
    grid, (ax, ay) = _grid(gx, gy, gc)
    o.append(grid)
    o.append(t(gx + GRID_N * gc / 2, gy + GRID_N * gc + 26, "Memory: one slot per grid cell", "b", "middle"))
    # write: latent -> agent's cell
    o.append(_arrow(sid, f"M376,164 V240 H{f1(ax)} V{f1(gy - 3)}", "marr"))
    o.append(t(366, 194, "write: filed under the", "t", "end"))
    o.append(t(366, 212, "cell the agent stands on", "t", "end"))
    o.append(t(366, 230, "(newest replaces older)", "m", "end"))
    # read: nearby cells -> memory tokens -> predictor
    gr = gx + GRID_N * gc
    o.append(_arrow(sid, f"M{f1(gr)},{f1(ay)} H575 V181", "marr"))
    o.append(t(587, 246, "read: stored latents", "t"))
    o.append(t(587, 264, "from nearby cells", "t"))
    o.append(t(587, 282, "become memory tokens", "t"))

    # position from the game
    o.append(f'<rect x="24" y="{f1(ay - 30)}" width="240" height="60" rx="8" class="box"/>')
    o.append(t(144, ay - 6, "agent's grid position", "b", "middle"))
    o.append(t(144, ay + 16, "comes from the game", "m", "middle"))
    o.append(_arrow(sid, f"M264,{f1(ay)} H{f1(gx - 3)}"))

    # legend
    ly = ay + 56
    o.append(f'<rect x="30" y="{f1(ly - 12)}" width="15" height="15" class="cell"/>'
             f'<rect x="30" y="{f1(ly - 12)}" width="15" height="15" class="seen"/>')
    o.append(t(54, ly, "a stored latent", "t"))
    o.append(f'<rect x="30" y="{f1(ly + 12)}" width="15" height="15" class="cell"/>'
             f'<rect x="31" y="{f1(ly + 13)}" width="13" height="13" class="rd"/>')
    o.append(t(54, ly + 24, "read back: at most two steps away", "t"))
    o.append(f'<circle cx="37.5" cy="{f1(ly + 43)}" r="4" class="dot"/>')
    o.append(t(54, ly + 48, "the agent", "t"))

    # decoder, for drawing only
    o.append('<rect x="600" y="390" width="340" height="104" rx="8" class="dbox"/>')
    o.append(t(770, 416, "Memory panel decoder", "b", "middle"))
    o.append(t(770, 440, "turns stored latents back into pictures", "t", "middle"))
    o.append(t(770, 460, "for the demo. For drawing only:", "m", "middle"))
    o.append(t(770, 480, "never trains or steers the agent", "m", "middle"))
    o.append(_arrow(sid, f"M{f1(gr)},440 H596", "darr"))
    o.append("</svg>")
    return "".join(o)


def _arch_narrow() -> str:
    sid, W, H = "dr-arch-n", 380, 1036
    o = [svg_open(sid, W, H, "dr-arch dr-arch-narrow", ARCH_TITLE, ARCH_DESC, _arch_css(sid, 14, 16)), _defs(sid)]
    X = 115  # centre of the pipeline column (agent's grid column)
    # loop from planner back to the flashlight view
    o.append(_arrow(sid, f"M356,820 H372 V14 H{X} V40"))
    o.append(t(362, 34, "chosen step → game → next view", "m", "end"))

    o.append(_flashlight(X - 50, 44, 20))
    o.append(t(186, 84, "Flashlight view", "b"))
    o.append(t(186, 104, "what the agent sees", "m"))
    o.append(_arrow(sid, f"M{X},144 V166"))

    o.append(f'<rect x="{X - 80}" y="168" width="160" height="56" rx="8" class="box"/>')
    o.append(t(X, 192, "Encoder", "b", "middle"))
    o.append(t(X, 212, "small network", "m", "middle"))
    o.append(_arrow(sid, f"M{X},224 V246"))

    o.append(_latent(X - 48, 248, 16, 22))
    o.append(t(186, 256, "latent", "b"))
    o.append(t(186, 274, "a list of numbers", "m"))

    gx, gy, gc = 24, 344, 14
    grid, (ax, ay) = _grid(gx, gy, gc, drow=1)
    # write
    o.append(_arrow(sid, f"M{X},270 V{f1(gy - 3)}", "marr"))
    o.append(t(200, 298, "write: filed under the", "t"))
    o.append(t(200, 316, "cell the agent stands on", "t"))
    o.append(t(200, 334, "(newest replaces older)", "m"))
    o.append(grid)
    gr = gx + GRID_N * gc
    gb = gy + GRID_N * gc
    o.append(t(206, 364, "Memory", "b"))
    o.append(t(206, 382, "one slot per grid cell", "t"))
    o.append(t(206, 406, "agent's grid position", "t"))
    o.append(t(206, 424, "comes from the game", "m"))
    o.append(_arrow(sid, f"M300,{f1(ay)} H{f1(gr + 3)}"))
    # legend
    ly = 462
    o.append(f'<rect x="206" y="{ly - 12}" width="14" height="14" class="cell"/>'
             f'<rect x="206" y="{ly - 12}" width="14" height="14" class="seen"/>')
    o.append(t(228, ly, "a stored latent", "t"))
    o.append(f'<rect x="206" y="{ly + 10}" width="14" height="14" class="cell"/>'
             f'<rect x="207" y="{ly + 11}" width="12" height="12" class="rd"/>')
    o.append(t(228, ly + 22, "read back: at most", "t"))
    o.append(t(228, ly + 40, "two steps away", "t"))

    # read -> predictor
    o.append(_arrow(sid, f"M{X},{gb} V{gb + 52}", "marr"))
    o.append(t(X + 12, gb + 22, "read: nearby latents", "t"))
    o.append(t(X + 12, gb + 40, "become memory tokens", "t"))
    # latest latents also go straight to the predictor
    o.append(_arrow(sid, f"M{X - 48},259 H12 V{gb + 104} H{X - 92}"))

    py = gb + 56
    o.append(f'<rect x="{X - 92}" y="{py}" width="184" height="96" rx="8" class="box"/>')
    o.append(t(X, py + 24, "Predictor", "b", "middle"))
    o.append(t(X, py + 46, "latest latents + actions", "t", "middle"))
    o.append(t(X, py + 64, "+ memory tokens", "t", "middle"))
    o.append(t(X, py + 84, "→ guesses the next latent", "t", "middle"))

    pb = py + 96
    o.append(_arrow(sid, f"M85,{pb} V{pb + 48}"))
    o.append(_arrow(sid, f"M145,{pb + 50} V{pb + 2}"))
    o.append(t(155, pb + 22, "try actions", "m"))
    o.append(t(76, pb + 30, "imagined", "m", "end"))

    qy = pb + 52
    o.append(f'<rect x="24" y="{qy}" width="332" height="180" rx="8" class="box"/>')
    o.append(t(190, qy + 24, "Planner", "b", "middle"))
    o.append(t(190, qy + 46, "imagines many futures and scores", "t", "middle"))
    o.append(t(190, qy + 64, "each with the key detector", "t", "middle"))
    o.append(_fan(110, qy + 112, 44, 34))
    o.append(t(190, qy + 166, "takes the first step of the best one", "t", "middle"))

    dy = qy + 204
    o.append(f'<rect x="24" y="{dy}" width="332" height="104" rx="8" class="dbox"/>')
    o.append(t(190, dy + 26, "Memory panel decoder", "b", "middle"))
    o.append(t(190, dy + 48, "turns stored latents into pictures", "t", "middle"))
    o.append(t(190, dy + 68, "for the demo. For drawing only:", "m", "middle"))
    o.append(t(190, dy + 88, "never trains or steers the agent", "m", "middle"))
    o.append("</svg>")
    return "".join(o)


# --------------------------------------------------------------------------
# Preview page (throwaway, for checking the figures)
# --------------------------------------------------------------------------

PREVIEW_CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--surface:#f3f2ee;--fg:#1b1b1a;--muted:#5a5954;--line:#d6d5cf;
--mem:#2a78d6;--nomem:#eb6834;--other:#8a8984;--accent:#1c5cab}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#1a1a19;--surface:#252523;
--fg:#f0efec;--muted:#b5b4ab;--line:#3d3d3a;--mem:#3987e5;--nomem:#d95926;--other:#8f8e88;--accent:#86b6ef}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#1a1a19;--surface:#252523;--fg:#f0efec;--muted:#b5b4ab;
--line:#3d3d3a;--mem:#3987e5;--nomem:#d95926;--other:#8f8e88;--accent:#86b6ef}
body{background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:16px}
h2{font-size:16px;margin:28px 0 8px}
.frame{border:1px dashed var(--line);margin:0 0 12px}
.w960{width:960px}.w760{width:760px}.w480{width:480px}.w340{width:340px}
svg{display:block;height:auto}
/* Suggested page rules (copy to docs/style.css): show the wide or the narrow variant. */
.page .dr-fig-narrow,.page .dr-arch-narrow{display:none}
.page .dr-fig-narrow{max-width:460px;margin:0 auto}
.page .dr-arch-narrow{max-width:480px;margin:0 auto}
@media (max-width:759px){.page .dr-fig-wide{display:none}.page .dr-fig-narrow{display:block}}
@media (max-width:899px){.page .dr-arch-wide{display:none}.page .dr-arch-narrow{display:block}}
"""


def preview_html() -> str:
    arch_w = (FIG_DIR / "architecture.svg").read_text()
    arch_n = (FIG_DIR / "architecture_narrow.svg").read_text()
    mg = fig_memory_gain().split("\n")
    ts = fig_task_success().split("\n")

    def frame(cls, label, svg):
        return f'<h2>{escape(label, quote=False)}</h2><div class="frame {cls}">{svg}</div>'

    def strip_ids(svg, suffix):
        # duplicate copies on one page need unique ids
        return svg.replace('id="dr-', f'id="{suffix}dr-').replace("#dr-", f"#{suffix}dr-").replace(
            'labelledby="dr-', f'labelledby="{suffix}dr-').replace(
            'describedby="dr-', f'describedby="{suffix}dr-').replace(" dr-arch-", f" {suffix}dr-arch-").replace(
            "url(#", "url(#")

    parts = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Figure preview</title>",
        f"<style>{PREVIEW_CSS}</style>",
        "<script>if(location.hash==='#dark')document.documentElement.dataset.theme='dark';"
        "if(location.hash==='#light')document.documentElement.dataset.theme='light';</script>",
        "</head><body>",
        "<p>Throwaway preview for the M7 figures. Append #dark or #light to force a theme. "
        "Regenerate with <code>uv run python scripts/site_figures.py --write</code>.</p>",
        frame("w960", "architecture.svg at 960px", arch_w),
        frame("w340", "architecture_narrow.svg at 340px", strip_ids(arch_n, "a")),
        frame("w480", "architecture_narrow.svg at 480px (max width)", strip_ids(arch_n, "b")),
        frame("w960", "fig_memory_gain wide at 960px", mg[0]),
        frame("w760", "fig_memory_gain wide at 760px (narrowest use)", strip_ids(mg[0], "a")),
        frame("w340", "fig_memory_gain narrow at 340px", mg[1]),
        frame("w960", "fig_task_success wide at 960px", ts[0]),
        frame("w760", "fig_task_success wide at 760px (narrowest use)", strip_ids(ts[0], "a")),
        frame("w340", "fig_task_success narrow at 340px", ts[1]),
        "</body></html>",
    ]
    return "\n".join(parts) + "\n"


def write_all() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "architecture.svg").write_text(architecture_svg(False) + "\n")
    (FIG_DIR / "architecture_narrow.svg").write_text(architecture_svg(True) + "\n")
    (FIG_DIR / "preview.html").write_text(preview_html())


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        write_all()
        print(f"wrote {FIG_DIR.relative_to(ROOT)}/architecture.svg, architecture_narrow.svg, preview.html")
    else:
        for name, fn in BLOCKS.items():
            print(f"{name}: {len(fn())} chars")
