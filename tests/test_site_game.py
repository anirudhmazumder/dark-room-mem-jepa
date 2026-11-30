"""M7 stretch: the page's "Play it yourself" panel runs a JavaScript port of the game.

The parity test replays seeded action sequences through the Python game
(game/dark_room.py) and the JS port (docs/game.js, run with ``node``) and compares,
at every step: agent position, key picked up, got-key / reward / terminated /
truncated flags, key visibility, steps since the key was seen, room id, the time
step, the full 20x20x3 observation byte for byte, and the audience's true map at
the observation scale (4 px per cell, compared byte for byte) and at the panel's
scale (20 px per cell, compared by sha256 of its bytes). Stepping after the episode
ended must be an error in both. Any mismatch fails; there is no tolerance.

Rooms come from docs/game_levels.js, exported from the Python game by
scripts/site_game_levels.py (checked here to be up to date and to follow its
stated seed rule).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
from collections import deque

import numpy as np
import pytest

from game import render as R
from game.dark_room import ACTION_DELTAS, DOWN, LEFT, RIGHT, STAY, UP, DarkRoom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
GAME_JS = os.path.join(DOCS, "game.js")
LEVELS_JS = os.path.join(DOCS, "game_levels.js")
DRIVER = os.path.join(ROOT, "tests", "site_game_parity.js")
MAP_PX = (4, 20)          # observation scale, and the panel's map scale (docs/game_ui.js MAP_PX)
MIN_STEPS = 60

_spec = importlib.util.spec_from_file_location("site_game_levels", os.path.join(ROOT, "scripts", "site_game_levels.py"))
lv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lv)

NODE = shutil.which("node") or (os.path.exists("/opt/homebrew/bin/node") and "/opt/homebrew/bin/node") or None
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed, so the JS port cannot be run; "
                                                     "install Node.js to run the Python/JS parity test")


# --------------------------------------------------------------------------- levels


def test_levels_file_is_current_and_follows_the_seed_rule():
    assert list(lv.SEEDS) == lv.level_seeds(), "SEEDS no longer follow the rule stated in site_game_levels.py"
    assert len(lv.SEEDS) == lv.N_LEVELS
    assert not lv.is_stale(LEVELS_JS), "docs/game_levels.js is stale: run python scripts/site_numbers.py"
    for s in lv.SEEDS:
        env = DarkRoom(seed=s)
        _, info = env.reset()
        assert not info["key_visible"]
        lev = lv.level(s)
        np.testing.assert_array_equal(np.array(lev["cells"]), env.cells)
        np.testing.assert_array_equal(np.array(lev["rooms"]), env.rooms)
        assert tuple(lev["agent"]) == info["agent_pos"] and tuple(lev["key"]) == info["key_pos"]


# --------------------------------------------------------------------------- action sequences


def bfs(env, start, goal, avoid=()):
    """Shortest list of actions from start to goal over walkable cells, never entering ``avoid``."""
    walk = env.walkable()
    start, goal = tuple(start), tuple(goal)
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        for a in (UP, DOWN, LEFT, RIGHT):
            dx, dy = ACTION_DELTAS[a]
            n = (c[0] + int(dx), c[1] + int(dy))
            if walk[n[1], n[0]] and n not in prev and (n == goal or n not in avoid):
                prev[n] = (c, a)
                q.append(n)
    if goal not in prev:
        return None
    acts, c = [], goal
    while prev[c] is not None:
        c, a = prev[c]
        acts.append(a)
    return acts[::-1]


class Builder:
    """Build an action sequence while tracking the agent in a scratch copy of the game."""

    def __init__(self, seed):
        self.env = DarkRoom(seed=seed)
        _, info = self.env.reset()
        self.pos = info["agent_pos"]
        self.key = info["key_pos"]
        self.actions: list[int] = []

    def _next(self, a):
        dx, dy = ACTION_DELTAS[a]
        n = (self.pos[0] + int(dx), self.pos[1] + int(dy))
        return n if self.env.cells[n[1], n[0]] != R.WALL else self.pos

    def do(self, a, allow_key=False):
        n = self._next(a)
        if n == self.key and not allow_key:
            a, n = STAY, self.pos
        self.actions.append(int(a))
        self.pos = n
        return n

    def walk_to(self, goal, allow_key=False):
        path = bfs(self.env, self.pos, goal, avoid=() if allow_key else {self.key})
        assert path is not None, f"no path to {goal}"
        for a in path:
            self.do(a, allow_key=allow_key)

    def bump(self, a, extra=2):
        while self._next(a) != self.pos:
            if self._next(a) == self.key:
                return            # the key is in the way: no bump in this direction
            self.do(a)
        for _ in range(extra):
            self.do(a)            # into the wall: position unchanged

    def random(self, rng, n):
        for _ in range(n):
            self.do(int(rng.integers(0, 5)))


def sequences(seed):
    """Three sequences for one room (each at least MIN_STEPS steps, plus one step after the episode ends)."""
    rng = np.random.default_rng(10_000 + seed)
    env = DarkRoom(seed=seed)
    env.reset()
    door = (env.wall_col, env.door_row)
    out = {}

    # 1. Tour: to the doorway, through it, bump walls, stay, back through, wander, then onto the key.
    b = Builder(seed)
    b.walk_to(door)
    start_left = DarkRoom(seed=seed).reset()[1]["agent_pos"][0] < env.wall_col
    side = RIGHT if start_left else LEFT
    b.do(side)
    b.bump(UP)
    for _ in range(3):
        b.do(STAY)
    b.bump(side)
    b.walk_to(door)
    b.do(LEFT if side == RIGHT else RIGHT)
    b.bump(DOWN)
    while len(b.actions) < MIN_STEPS:
        b.random(rng, 1)
    b.walk_to(b.key, allow_key=True)
    b.do(STAY, allow_key=True)    # after the pickup: must be an error in both games
    out["tour"] = b.actions

    # 2. Random actions (all five, stay included) that step around the key, then onto it.
    b = Builder(seed)
    b.random(rng, MIN_STEPS + 20)
    b.walk_to(b.key, allow_key=True)
    b.do(STAY, allow_key=True)
    out["random"] = b.actions

    # 3. Out of time: random actions avoiding the key until the episode is truncated.
    b = Builder(seed)
    b.random(rng, env.max_steps)
    b.do(STAY)
    out["timeout"] = b.actions
    return out


def python_replay(seed, actions):
    env = DarkRoom(seed=seed)
    obs, info = env.reset()
    snaps = [snapshot(env, obs, info, 0.0, False, False)]
    after_done = None
    for a in actions:
        if env._needs_reset:
            try:
                env.step(a)
                after_done = "no error"
            except RuntimeError:
                after_done = "error"
            break
        obs, r, term, trunc, info = env.step(a)
        snaps.append(snapshot(env, obs, info, r, term, trunc))
    return snaps, after_done


def snapshot(env, obs, info, r, term, trunc):
    maps = {px: env.true_map(cell_px=px) for px in MAP_PX}
    return {
        "obs": obs.copy(),
        "map_full": maps[MAP_PX[0]],
        "maps": {str(px): hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest() for px, m in maps.items()},
        "t": info["t"], "agent_pos": list(info["agent_pos"]), "key_pos": list(info["key_pos"]),
        "key_visible": info["key_visible"], "steps_since_key_seen": info["steps_since_key_seen"],
        "room_id": info["room_id"], "has_key": info["has_key"], "got_key": info["got_key"],
        "reward": float(r), "terminated": bool(term), "truncated": bool(trunc),
    }


STATE_KEYS = ("t", "agent_pos", "key_pos", "key_visible", "steps_since_key_seen", "room_id", "has_key", "got_key",
              "reward", "terminated", "truncated")


def run_node(cases, game_js=GAME_JS, levels_js=LEVELS_JS):
    p = subprocess.run([NODE, DRIVER, game_js, levels_js], input=json.dumps({"cases": cases, "mapPx": list(MAP_PX)}),
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"node failed ({p.returncode}): {p.stderr[-2000:]}")
    return json.loads(p.stdout)["results"]


def decode(b64, shape):
    return np.frombuffer(base64.b64decode(b64), np.uint8).reshape(shape)


def same_typed(a, b) -> bool:
    """Equal and of exactly the same type (bool is not int, int is not float), recursively for lists."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same_typed(x, y) for x, y in zip(a, b))
    return a == b


def same_reward(p, j) -> bool:
    """The reward is a float in Python. JSON cannot carry JS's int/float distinction (JS writes 1.0 as 1),
    so the JS value must be a number that is not a bool, and equal as a float."""
    return type(p) is float and type(j) in (int, float) and float(j) == p


def compare(py_snaps, py_after, js):
    """First mismatch as a string, or None. Every step, every field, every observation pixel."""
    js_snaps = js["steps"]
    if len(js_snaps) != len(py_snaps):
        return f"step count: python {len(py_snaps)} records, js {len(js_snaps)}"
    for i, (p, j) in enumerate(zip(py_snaps, js_snaps)):
        for k in STATE_KEYS:
            ok = same_reward(p[k], j[k]) if k == "reward" else same_typed(p[k], j[k])
            if not ok:
                return (f"step {i}: {k} python {p[k]!r} ({type(p[k]).__name__}) "
                        f"js {j[k]!r} ({type(j[k]).__name__})")
        o = decode(j["obs"], p["obs"].shape)
        if not np.array_equal(o, p["obs"]):
            ys, xs = np.nonzero((o != p["obs"]).any(-1))
            return (f"step {i}: observation differs at {len(ys)} pixel(s), first (y={ys[0]}, x={xs[0]}): "
                    f"python {p['obs'][ys[0], xs[0]].tolist()} js {o[ys[0], xs[0]].tolist()}")
        m = decode(j["map_full"], p["map_full"].shape)
        if not np.array_equal(m, p["map_full"]):
            ys, xs = np.nonzero((m != p["map_full"]).any(-1))
            return f"step {i}: true map (4 px) differs at {len(ys)} pixel(s), first (y={ys[0]}, x={xs[0]})"
        if j["maps"] != p["maps"]:
            return f"step {i}: true map hash differs: python {p['maps']} js {j['maps']}"
    if py_after != js["after_done"]:
        return f"stepping after the episode ended: python {py_after!r} js {js['after_done']!r}"
    return None


def all_cases(seeds=None):
    seeds = list(lv.SEEDS) if seeds is None else seeds
    cases, meta = [], []
    for s in seeds:
        for name, acts in sequences(s).items():
            cases.append({"level": list(lv.SEEDS).index(s), "actions": acts})
            meta.append((s, name, acts))
    return cases, meta


@pytest.fixture(scope="module")
def python_runs():
    cases, meta = all_cases()
    return cases, meta, [python_replay(s, acts) for s, _, acts in meta]


def test_sequences_cover_the_rules(python_runs):
    """The sequences are not vacuous: each kind exercises what it claims."""
    _, meta, runs = python_runs
    for (s, name, acts), (snaps, after) in zip(meta, runs):
        n_steps = len(snaps) - 1
        assert n_steps >= MIN_STEPS, (s, name, n_steps)
        moves = [(acts[i], snaps[i]["agent_pos"], snaps[i + 1]["agent_pos"]) for i in range(n_steps)]
        bumps = sum(1 for a, p0, p1 in moves if a != STAY and p0 == p1)
        stays = sum(1 for a, _, _ in moves if a == STAY)
        doorway = any(sn["room_id"] == R.ROOM_DOOR for sn in snaps)
        rooms = {sn["room_id"] for sn in snaps}
        assert after == "error", (s, name)
        if name == "tour":
            assert bumps >= 2 and stays >= 3 and doorway and {R.ROOM_LEFT, R.ROOM_RIGHT} <= rooms, (s, name)
        if name in ("tour", "random"):
            assert snaps[-1]["got_key"] and snaps[-1]["terminated"] and snaps[-1]["reward"] == 1.0, (s, name)
            assert stays >= 1 and bumps >= 1, (s, name)
        if name == "timeout":
            assert snaps[-1]["truncated"] and not snaps[-1]["has_key"] and n_steps == DarkRoom().max_steps


@needs_node
def test_js_port_matches_python_step_by_step(python_runs):
    cases, meta, runs = python_runs
    js = run_node(cases)
    assert len(js) == len(cases)
    total = 0
    for (s, name, _), (snaps, after), j in zip(meta, runs, js):
        err = compare(snaps, after, j)
        assert err is None, f"seed {s}, sequence {name}: {err}"
        total += len(snaps) - 1
    n_seeds = len({m[0] for m in meta})
    print(f"\nparity: {n_seeds} seeds x {len(cases) // n_seeds} sequences, {total} steps "
          f"(+ {len(cases)} resets), every observation pixel equal")
    assert n_seeds >= 5 and len(cases) >= 15


# A rule changed in game.js must break parity. (old, new) pairs applied to a copy of docs/game.js.
MUTATIONS = {
    "wall check": ("if (g.cells[ny][nx] !== WALL) g.agentPos", "if (g.cells[ny][nx] === FLOOR) g.agentPos"),
    "gradient amplitude": ("var GRADIENT_AMP = 28;", "var GRADIENT_AMP = 27;"),
    "rug colour": ("RUG_RGB[RUG_B] = [44, 96, 214];", "RUG_RGB[RUG_B] = [44, 96, 215];"),
    "key mask": ("<= px / 2.0);", "< px / 2.0);"),
    "view radius": ("var r = Math.floor(viewCells / 2), s = viewCells * px;", "var r = Math.ceil(viewCells / 2), s = viewCells * px;"),
    "key counted as seen": ("if (gotKey || keyVisibleNow(g)) g.stepsSinceKeySeen = 0;", "if (keyVisibleNow(g)) g.stepsSinceKeySeen = 0;"),
    "truncation": ("g.t >= g.maxSteps", "g.t > g.maxSteps"),
    "key_visible as a number": ("key_visible: gotKey || keyVisibleNow(g),",
                                "key_visible: (gotKey || keyVisibleNow(g)) ? 1 : 0,"),
    "has_key as a number": ("has_key: g.hasKey,", "has_key: g.hasKey ? 1 : 0,"),
    "action order": ("[[0, -1], [0, 1], [-1, 0], [1, 0], [0, 0]]", "[[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]]"),
}


@needs_node
@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_parity_catches_a_changed_rule(tmp_path, python_runs, name):
    old, new = MUTATIONS[name]
    src = open(GAME_JS, encoding="utf-8").read()
    assert src.count(old) == 1, f"mutation target for {name!r} not found once in game.js; update this test"
    mutant = tmp_path / "game.js"
    mutant.write_text(src.replace(old, new))
    cases, meta, runs = python_runs
    try:
        js = run_node(cases, game_js=str(mutant))
    except RuntimeError:
        return  # the mutant crashed (e.g. walked off the grid): noticed
    errs = [compare(snaps, after, j) for (snaps, after), j in zip(runs, js)]
    assert any(e is not None for e in errs), f"mutation {name!r} went unnoticed"


# --------------------------------------------------------------------------- panel wiring on the page


def test_panel_markup():
    html = open(os.path.join(DOCS, "index.html"), encoding="utf-8").read()
    sec = re.search(r'<section id="play".*?</section>', html, re.S)
    assert sec, "no <section id=\"play\">"
    s = sec.group(0)
    assert html.index('id="notes"') < html.index('id="play"') < html.index('id="run"')
    assert '<a href="#play">' in html
    assert s.count('role="img"') >= 2 and "<canvas" in s
    assert 'role="status"' in s or 'aria-live="polite"' in s
    assert "play-fallback" in s, "panel needs a one-line fallback for JS off"
    assert re.search(r'id="play-stage" role="group" tabindex="0" aria-label="[^"]+"', s), "board needs role=group"
    cap = re.search(r"<figcaption([^>]*)>", s)
    assert cap and "play-js-only" in cap.group(1) and " hidden" in cap.group(1), \
        "with JS off the caption describes a game that is not shown: it starts hidden"
    assert re.search(r"no model", s, re.I), "the panel must say there is no model in the browser"
    assert re.search(r"exported from the Python game", s), "caption must say the rooms are exported from Python"
    ui = open(os.path.join(DOCS, "game_ui.js"), encoding="utf-8").read()
    m = re.search(r"var MAP_PX = (\d+);", ui)
    assert m and int(m.group(1)) in MAP_PX, "the panel draws its map at a scale the parity test does not cover"
    assert 'querySelectorAll(".play-js-only")' in ui and "el.hidden = false" in ui


def test_compare_requires_exact_types():
    assert same_typed([1, 2], [1, 2]) and same_typed(True, True)
    assert not same_typed(True, 1) and not same_typed(1, True) and not same_typed(1, 1.0)
    assert not same_typed([1, 2], [1.0, 2]) and not same_typed([1, 2], (1, 2))
    assert same_reward(1.0, 1) and same_reward(0.0, 0.0)
    assert not same_reward(1.0, True) and not same_reward(1.0, "1") and not same_reward(1, 1)


# --------------------------------------------------------------------------- no result numbers in JS text

# String literals in the panel's scripts that may contain a digit. Each needs a reason.
JS_DIGIT_LITERALS = {
    "2d": "canvas.getContext(\"2d\"): the canvas API's context name, never shown",
}


def js_string_literals(src: str) -> list[str]:
    """Every '...', "..." and `...` literal in a JS source (comments skipped; a template literal is
    returned whole, ${...} included). The panel's scripts use no regex literals, which this would misread."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            i = src.find("\n", i)
            i = n if i < 0 else i
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            assert j >= 0, "unclosed comment"
            i = j + 2
        elif c in "'\"`":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            assert j < n, f"unclosed string literal at offset {i}"
            out.append(src[i + 1:j])
            i = j + 1
        else:
            i += 1
    return out


def test_js_literal_scanner():
    lits = js_string_literals('var a = "x1"; // "no 2"\n/* "no 3" */ b(\'y\\\'4\', `t ${n} 5`);')
    assert lits == ["x1", "y\\'4", "t ${n} 5"]


@pytest.mark.parametrize("name", ["game.js", "game_ui.js"])
def test_js_text_has_no_digits(name):
    """Text the scripts write into the page is built from words and live game state only: no string or
    template literal may hold a digit (so no result number can ride in through JS)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from site_numbers import has_digit

    lits = js_string_literals(open(os.path.join(DOCS, name), encoding="utf-8").read())
    assert lits, name
    bad = [s for s in lits if has_digit(s) and s not in JS_DIGIT_LITERALS]
    assert not bad, f"{name}: string literals with digits: {bad}"
