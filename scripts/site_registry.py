"""Numbers and generated blocks for the project page (docs/index.html).

Every result number shown on the page is computed here from ``results/*.json``;
none is typed by hand. ``scripts/site_numbers.py`` (the engine) imports this
module and rewrites ``<!--n:KEY-->...<!--/n-->`` tokens and
``<!-- BEGIN GENERATED: NAME -->`` blocks.

Importable on its own (only the standard library):

    uv run python -c "import sys; sys.path.insert(0,'scripts'); import site_registry as r; \
print({k: f() for k, f in r.NUMBERS.items()})"

Formatting follows ``scripts/readme_numbers.py`` (percentages rounded to whole
numbers) so the page agrees with README.md's generated block.
"""

from __future__ import annotations

import ast
import html
import json
import os
import re
from functools import lru_cache
from typing import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load ``results/<name>`` (``.json`` added if missing), cached."""
    if not name.endswith(".json"):
        name += ".json"
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- formatting

def pct(x: float) -> str:
    """0.8612 -> '86%' (same rounding as readme_numbers.pct)."""
    return f"{100 * x:.0f}%"


def pct1(x: float) -> str:
    """0.0106 -> '1.1%'."""
    return f"{100 * x:.1f}%"


def spct(x: float) -> str:
    """Signed whole percent: -0.058 -> '−6%', 0.029 -> '+3%'."""
    s = f"{100 * x:+.0f}%"
    return s.replace("-", "−")


def prange(lo: float, hi: float) -> str:
    """Percent range '77–78%' (a single value if both round the same)."""
    a, b = f"{100 * lo:.0f}", f"{100 * hi:.0f}"
    return f"{a}%" if a == b else f"{a}–{b}%"


def drange(lo: float, hi: float, nd: int = 2) -> str:
    """Decimal range '0.56–0.61'."""
    a, b = f"{lo:.{nd}f}", f"{hi:.{nd}f}"
    return a if a == b else f"{a}–{b}"


def ci(e: dict) -> str:
    return f"[{pct(e['ci95'][0])}, {pct(e['ci95'][1])}]"


def thousands(n: int) -> str:
    return f"{int(n):,}"


# ---------------------------------------------------------------- accessors

def _ts() -> dict:
    return load("task_success")


def _pooled(agent: str) -> dict:
    return _ts()["table"]["pooled"][agent]


def _mg_bins(skip_first: bool = True) -> list[tuple[str, dict]]:
    """Revisit memory-gain bins; README's block skips the 1-2 bin (inside the
    no-memory model's 2-frame context)."""
    rows = list(load("memory_gain")["main"].items())
    return rows[1:] if skip_first else rows


def _ablation(model: str, metric: str) -> tuple[float, float]:
    """(min, max) over the linear and MLP probes of one ablation row."""
    cp = load("ablation_pure_jepa_memory")["content_probes"][model]
    v = [cp["linear"][metric], cp["mlp"][metric]]
    return min(v), max(v)


_ABL_PURE = "pure_jepa_episodic (ablation, w_content 0)"
_ABL_EPI = "episodic (w_content 200)"


def _light_next(cond: str) -> dict:
    return load("light")["predictor_next_light"][cond]


_STAYED = "in_view_t-1_t_t+1, agent stayed"
_MOVED = "in_view_t-1_t_t+1, agent moved"


def _ft_curve(i: int) -> dict:
    return load("finetune_light")["curve"][i]


def _slot(k: str) -> dict:
    return load("light")["stepped_light_slots_val"][k]


def _slot_series() -> str:
    """'99% after 1 step, 83% after 5, 41% after 10 and 5% after 20'."""
    ks = ["1", "5", "10", "20"]
    parts = [f"{pct(_slot(k)['still_in_stored_cell'])} after {k}" + (" step" if k == "1" else "") for k in ks]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _read_radius() -> int:
    offs = load("memory_gain")["config"]["memory"]["offsets"]
    return max(abs(dx) + abs(dy) for dx, dy in offs)


def _ci_level() -> str:
    m = re.search(r"(\d+)%", _ts()["config"]["ci"])
    return f"{m.group(1)}%"


def _step_cost_ratio() -> float:
    n, e = load("train_none"), load("train_episodic")
    return (e["train_minutes"] / e["steps_done"]) / (n["train_minutes"] / n["steps_done"])


def _bin(b: str) -> str:
    """Bin label with an en dash: '3-5' -> '3–5'."""
    return b.replace("-", "–")


def _mg_ci_level() -> str:
    """Interval level of the memory-gain bootstrap (memory_gain.json config.bootstrap)."""
    m = re.search(r"(\d+)%", load("memory_gain")["config"]["bootstrap"])
    return f"{m.group(1)}%"


def _light_ci_level() -> str:
    """Interval level of the moving-light bootstrap (light.json config.bootstrap)."""
    m = re.search(r"(\d+)%", load("light")["config"]["bootstrap"])
    return f"{m.group(1)}%"


def _excludes_zero(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def whole_pct(x: float) -> int:
    """A fraction as the whole percent the page shows for it: 0.377 -> 38, -0.058 -> -6.

    Same rounding as ``pct``/``spct`` here and ``pct`` in ``scripts/site_figures.py`` (the
    memory-gain figure's labels, tooltips and description), so values agree everywhere."""
    return int(f"{100 * x:.0f}")


def mg_adv_shown(b: str) -> int:
    """Advantage of the memory model over the no-memory model in one memory-gain bin, in
    percentage points, as a difference of the DISPLAYED values: each model's relative gain
    (memory_gain.json main[b][model].MG_rel) is rounded to a whole percent first, then subtracted,
    so a reader who subtracts the figure's two numbers gets the number in the text (78% - 38% = 40,
    where the unrounded paired difference, paired_diff_MG_rel_episodic_minus_none[b].diff, is 40.5).
    The only source of every displayed advantage on the page."""
    e = load("memory_gain")["main"][b]
    return whole_pct(e["episodic"]["MG_rel"]) - whole_pct(e["none"]["MG_rel"])


def _pts_range(v: list[int]) -> str:
    a, b = str(min(v)), str(max(v))
    return a if a == b else f"{a}–{b}"


def _light_worse_bins() -> list[str]:
    """Out-of-view bins where predictive memory locates the light worse than static memory,
    with separated 95% intervals (light.json where_is_light_acc)."""
    out = []
    for b, e in load("light")["where_is_light_acc"].items():
        if b != "0" and e["predictive"]["ci"][1] < e["static"]["ci"][0]:
            out.append(_bin(b))
    return out


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _example_bin() -> tuple[str, dict]:
    return _mg_bins()[0]


_ABL_RAND = "random_init_encoder (reference)"


def _detours() -> str:
    d = [str(x) for x in _ts()["config"]["detours_N"]]
    return ", ".join(d[:-1]) + " and " + d[-1]


# ---------------------------------------------------------------- NUMBERS

NUMBERS: dict[str, Callable[[], str]] = {
    # --- task success (results/task_success.json, table.pooled; Wilson CIs)
    "succ_on": lambda: pct(_pooled("episodic_mem_on")["success"]),
    "succ_none": lambda: pct(_pooled("none")["success"]),
    "succ_gap_on_none_pts": lambda: f"{100 * (_pooled('episodic_mem_on')['success'] - _pooled('none')['success']):.0f}",
    "n_episodes": lambda: str(_pooled("episodic_mem_on")["n"]),
    "return_steps": lambda: str(_ts()["config"]["return_steps"]),
    "out_of_view_min": lambda: str(_ts()["config"]["out_of_view_min"]),
    "shortest_path_median": lambda: f"{_pooled('shortest_path')['median']:.0f}",
    # --- planner (task_success.json config.planner, timing.single_episode)
    "plan_horizon": lambda: str(_ts()["config"]["planner"]["horizon"]),
    "plan_population": lambda: str(_ts()["config"]["planner"]["population"]),
    "plan_iters": lambda: str(_ts()["config"]["planner"]["iters"]),
    # --- model and training (train_none.json, train_episodic.json)
    "params": lambda: thousands(load("train_episodic")["params"]),
    "z_dim": lambda: str(load("train_episodic")["model_config"]["z_dim"]),
    "context_frames": lambda: str(load("train_episodic")["model_config"]["history"]),
    "pred_layers": lambda: str(load("train_episodic")["model_config"]["n_layers"]),
    "rollout_k": lambda: str(load("train_episodic")["config"]["rollout_k"]),
    "w_content": lambda: f"{load('train_episodic')['config']['w_content']:.0f}",
    "steps_none": lambda: thousands(load("train_none")["steps_done"]),
    "steps_epi": lambda: thousands(load("train_episodic")["steps_done"]),
    "step_cost_ratio": lambda: f"{_step_cost_ratio():.1f}",
    # --- memory (memory_gain.json config.memory)
    "mem_read_radius": lambda: str(_read_radius()),
    "mem_read_slots": lambda: str(load("memory_gain")["config"]["memory"]["K"]),
    # --- revisit memory gain (memory_gain.json main; bins from 3-5 up, as README)
    "mg_epi_rel_range": lambda: prange(min(e["episodic"]["MG_rel"] for _, e in _mg_bins()),
                                       max(e["episodic"]["MG_rel"] for _, e in _mg_bins())),
    "mg_epi_rel_range_all": lambda: prange(min(e["episodic"]["MG_rel"] for _, e in _mg_bins(False)),
                                           max(e["episodic"]["MG_rel"] for _, e in _mg_bins(False))),
    "mg_none_rel_min": lambda: spct(min(e["none"]["MG_rel"] for _, e in _mg_bins())),
    "mg_none_rel_max": lambda: spct(max(e["none"]["MG_rel"] for _, e in _mg_bins())),
    # absolute errors are quoted for one bin only (the first after 1-2), named by mg_example_bin
    "mg_example_bin": lambda: _bin(_example_bin()[0]),
    "mg_epi_E_rev": lambda: f"{_example_bin()[1]['episodic']['E_rev']:.3f}",
    "mg_epi_E_ctrl": lambda: f"{_example_bin()[1]['episodic']['E_ctrl']:.3f}",
    "mg_ci_level": _mg_ci_level,
    "mg_first_bin": lambda: _bin(_mg_bins(False)[0][0]),
    "mg_second_bin": lambda: _bin(_mg_bins(False)[1][0]),
    "mg_first_bin_max": lambda: _mg_bins(False)[0][0].split("-")[1],
    "mg_min_detour": lambda: _mg_bins()[0][0].split("-")[0],
    "mg_max_detour": lambda: _bin(_mg_bins()[-1][0]),
    # advantage of memory over no memory (difference in relative gain), in percentage points:
    # differences of the rounded values the figure shows (mg_adv_shown), not rounded differences
    "mg_adv_first_bin_pts": lambda: str(mg_adv_shown(_mg_bins(False)[0][0])),
    "mg_adv_second_bin_pts": lambda: str(mg_adv_shown(_mg_bins(False)[1][0])),
    "mg_adv_after_second_pts": lambda: _pts_range([mg_adv_shown(b) for b, _ in _mg_bins(False)[2:]]),
    # sanity controls, relative to the first-visit error like the figure (all bins, as RESULTS.md M3 item 3)
    "copy_last_rel_min": lambda: spct(min(e["copy_last"]["MG_rel"] for _, e in _mg_bins(False))),
    "copy_last_rel_max": lambda: spct(max(e["copy_last"]["MG_rel"] for _, e in _mg_bins(False))),
    "copy_last_n_excl": lambda: str(sum(_excludes_zero(e["copy_last"]["MG_ci"]) for _, e in _mg_bins(False))),
    "copy_last_n_bins": lambda: str(len(_mg_bins(False))),
    "oracle_rel": lambda: prange(min(e["oracle"]["MG_rel"] for _, e in _mg_bins(False)),
                                 max(e["oracle"]["MG_rel"] for _, e in _mg_bins(False))),
    # --- D9 / pure-JEPA ablation (ablation_pure_jepa_memory.json)
    "d9_key": lambda: f"{load('ablation_pure_jepa_memory')['d9_reference']['key_in_view_bal_acc']:.2f}",
    "d9_rugs": lambda: drange(*load("ablation_pure_jepa_memory")["d9_reference"]["rug_bal_acc_range"]),
    "d9_random_init": lambda: str(load("ablation_pure_jepa_memory")["d9_reference"]["random_init_encoder"]),
    "abl_pure_key": lambda: drange(*_ablation(_ABL_PURE, "key_in_view")),
    "abl_pure_rugs": lambda: drange(*_ablation(_ABL_PURE, "rug_present_inner8")),
    "abl_epi_key": lambda: drange(*_ablation(_ABL_EPI, "key_in_view")),
    "abl_epi_rugs": lambda: drange(*_ablation(_ABL_EPI, "rug_present_inner8")),
    "abl_rand_key": lambda: drange(*_ablation(_ABL_RAND, "key_in_view")),
    "abl_rand_rugs": lambda: drange(*_ablation(_ABL_RAND, "rug_present_inner8")),
    # --- M6 moving light (light.json, train_light_episodic.json)
    "light_probe_in_view": lambda: pct(load("light")["content_probe"]["wm_light_episodic"]["acc_given_light_in_view"]),
    "light_stayed_n": lambda: str(_light_next(_STAYED)["n"]),
    "light_stayed_true": lambda: pct(_light_next(_STAYED)["probe_on_predicted_hits_true_cell"]),
    "light_stayed_old": lambda: pct(_light_next(_STAYED)["probe_on_predicted_at_cell_of_t"]),
    "light_all_true": lambda: pct(_light_next("in_view_t-1_t_t+1")["probe_on_predicted_hits_true_cell"]),
    "light_track_len": lambda: re.search(r"track of (\d+)", load("light")["config"]["light"]).group(1),
    "slot_decay_series": lambda: _slot_series(),
    "light_ctx_probe_mlp": lambda: pct(load("light")["context_decodability"]["mlp_val_acc"]),
    "light_bins_out_of_view": lambda: str(len([b for b in load("light")["where_is_light_acc"] if b != "0"])),
    "light_bins_pred_wins": lambda: str(len(load("light")["bins_where_predictive_beats_static_nonoverlap"])),
    "light_bins_pred_worse_n": lambda: str(len(_light_worse_bins())),
    "light_bins_pred_worse": lambda: _join(_light_worse_bins()),
    "light_ci_level": _light_ci_level,
    # the frames where the agent did not move (light_val split): STAY actions plus wall bumps
    "light_val_stay_n": lambda: str(load("finetune_light")["data_check"]["light_val"]["STAY_action_and_position_unchanged"]),
    "light_val_bump_n": lambda: str(load("finetune_light")["data_check"]["light_val"][
        "move_action_but_position_unchanged (bumped a wall)"]),
    "light_steps_done": lambda: thousands(load("train_light_episodic")["steps_done"]),
    "light_steps_planned": lambda: thousands(load("train_light_episodic")["config"]["steps"]),
    # --- M6b predictor-only fine-tune (finetune_light.json)
    "ft_steps": lambda: thousands(load("finetune_light")["steps_done"]),
    "ft_mse_drop": lambda: pct(1 - _ft_curve(-1)["val_one_step_mse"] / _ft_curve(0)["val_one_step_mse"]),
    "ft_moved_true_before": lambda: pct1(_ft_curve(0)[_MOVED]["probe_on_predicted_hits_true_cell"]),
    "ft_moved_true_after": lambda: pct1(_ft_curve(-1)[_MOVED]["probe_on_predicted_hits_true_cell"]),
    "ft_stayed_true_after": lambda: pct(_ft_curve(-1)[_STAYED]["probe_on_predicted_hits_true_cell"]),
    "ft_stay_light_steps": lambda: thousands(load("finetune_light")["data_check"]["light_train"]["action_at_t_is_STAY"]),
    "ft_light3_steps": lambda: thousands(load("finetune_light")["data_check"]["light_train"]["n_light_in_view_t-1_t_t+1"]),
    "ft_stay_light_frac": lambda: pct1(load("finetune_light")["data_check"]["light_train"]["frac_STAY_action_among_light_in_view_3"]),
}


# ---------------------------------------------------------------- BLOCKS

def _rule_text() -> str:
    """The GIF selection rule, read from demo/record.py without importing it
    (importing would pull in torch). Same string README's gif block uses."""
    src = open(os.path.join(ROOT, "demo", "record.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "RULE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("RULE not found in demo/record.py")


def gif_caption() -> str:
    """Plain-language version of README's generated gif note (same facts)."""
    ts = _ts()
    pe = ts["per_episode"]
    i = next((i for i, e in enumerate(pe) if e["episodic_mem_on_success"] and not e["none_success"]), None)
    p = ts["table"]["pooled"]
    n = p["episodic_mem_on"]["n"]
    if i is None:
        which = "No test episode matched the selection rule."
    else:
        e = pe[i]
        where = ("the very first test episode" if i == 0 else f"test episode number {i + 1} in the stored order")
        which = (f"Same room, same walk away from the key: "
                 f"seed {e['seed']}, detour of at least {e['N']} steps, {where}.")
    return (f"<p class=\"caption\">{html.escape(which)} It was picked by a fixed rule, not by eye: the "
            f"{html.escape(_rule_text())}. Over all {n} test episodes the memory agent reached the key in "
            f"{pct(p['episodic_mem_on']['success'])} of them and the no-memory agent in "
            f"{pct(p['none']['success'])}, so memory-off sometimes succeeds and memory-on sometimes fails.</p>")


def task_table() -> str:
    """The four-agent task-success table (pooled over all detours).

    The caption sits outside the scrolling box; the interval is shown under the
    percentage so the table has three columns and fits a phone."""
    ts = _ts()
    p = ts["table"]["pooled"]
    c = ts["config"]
    rows = [("episodic_mem_on", "Memory on (memory model)", "mem"),
            ("none", "Memory off (no-memory model, what <kbd>M</kbd> switches to)", "nomem"),
            ("episodic_mem_off", "Memory model with its memory emptied", "other"),
            ("random", "Random moves", "other")]
    body = "\n".join(
        f"<tr class=\"row-{cls}\"><th scope=\"row\">{lab}</th>"
        f"<td class=\"num\"><strong>{pct(p[k]['success'])}</strong>"
        f"<span class=\"ci\">{pct(p[k]['ci95'][0])}–{pct(p[k]['ci95'][1])}</span></td>"
        f"<td class=\"num\">{p[k]['n_success']} / {p[k]['n']}</td></tr>"
        for k, lab, cls in rows)
    n = p["episodic_mem_on"]["n"]
    cap = (f"Reached the key within {c['return_steps']} steps, {n} test episodes "
           f"({c['n_seeds_per_detour']} rooms × detours of at least {_detours()} steps). "
           f"Under each rate, its {_ci_level()} Wilson interval.")
    return ("<figure class=\"table-figure\">\n"
            f"<figcaption id=\"task-table-caption\">{cap}</figcaption>\n"
            "<div class=\"table-wrap\" role=\"region\" tabindex=\"0\" aria-labelledby=\"task-table-caption\">"
            "<table class=\"results\" aria-describedby=\"task-table-caption\">\n"
            f"<thead><tr><th scope=\"col\">Agent</th><th scope=\"col\" class=\"num\">Reached the key</th>"
            f"<th scope=\"col\" class=\"num\">Episodes</th></tr></thead>\n"
            f"<tbody>\n{body}\n</tbody></table></div>\n</figure>")


def ablation_table() -> str:
    """Section 5(a): the three encoders of results/ablation_pure_jepa_memory.json on the same probes."""
    a = load("ablation_pure_jepa_memory")
    cp = a["content_probes"]
    rows = [(_ABL_PURE, "Pure JEPA, memory from the start (no content term)", "other"),
            (_ABL_EPI, "Memory model with the content term", "mem"),
            (_ABL_RAND, "Untrained encoder (random initialisation), for reference", "other")]

    def cell(model, metric):
        # Both probes labelled and at equal weight (not styled like the task table's interval).
        return (f"<td class=\"num probes\">"
                f"<span class=\"probe\"><span class=\"probe-k\">linear</span> {cp[model]['linear'][metric]:.2f}</span>"
                f"<span class=\"probe\"><span class=\"probe-k\">MLP</span> {cp[model]['mlp'][metric]:.2f}</span></td>")

    body = "\n".join(f"<tr class=\"row-{cls}\"><th scope=\"row\">{lab}</th>"
                     f"{cell(m, 'key_in_view')}{cell(m, 'rug_present_inner8')}</tr>" for m, lab, cls in rows)
    c = a["config"]
    cap = (f"Balanced accuracy of probes on frozen latents ({c['test_episodes']} held-out episodes): from a linear "
           f"probe and from a small non-linear probe (MLP). Guessing scores one half.")
    return ("<figure class=\"table-figure\">\n"
            f"<figcaption id=\"ablation-table-caption\">{cap}</figcaption>\n"
            "<div class=\"table-wrap\" role=\"region\" tabindex=\"0\" aria-labelledby=\"ablation-table-caption\">"
            "<table class=\"results\" aria-describedby=\"ablation-table-caption\">\n"
            "<thead><tr><th scope=\"col\">Encoder</th><th scope=\"col\" class=\"num\">Key in view</th>"
            "<th scope=\"col\" class=\"num\">Rug next to the agent</th></tr></thead>\n"
            f"<tbody>\n{body}\n</tbody></table></div>\n</figure>")


BLOCKS: dict[str, Callable[[], str]] = {
    "gif_caption": gif_caption,
    "task_table": task_table,
    "ablation_table": ablation_table,
}


# ---------------------------------------------------------------- ALLOWED_LITERALS
# Structural constants that appear in no results JSON. (exact text, source)

ALLOWED_LITERALS: list[tuple[str, str]] = [
    ("5×5", "game/render.py VIEW_CELLS = 5; DECISIONS.md D2 (5×5 cell flashlight)"),
    ("20×20", "DECISIONS.md D2 (5×5 cells at 4 px = 20×20 RGB); README.md 'How it works'"),
    ("12×12", "game/dark_room.py grid_size: int = 12 (including the outer wall ring)"),
    ("15% of the time", "data/collect.py:55 P_RANDOM = 0.15; DECISIONS.md D6 (detour walk random action 15% of the time)"),
    ("15 minutes", "CLAUDE.md 'Hardware budget': every training run finishes in under 15 minutes"),
    ("M1", "CLAUDE.md title and hardware budget (M1 MacBook Air)"),
    ("8 GB", "CLAUDE.md hardware budget (8 GB RAM); README.md 'Quick start'"),
    ("8 MB", "README.md 'Quick start' (trained models about 8 MB); DECISIONS.md D16 (~7.7 MB)"),
    ("30 minutes", "README.md 'Quick start' (run_all.sh rebuilds everything in about 30 minutes)"),
    ("D3", "DECISIONS.md decision id"),
    ("D3a", "DECISIONS.md decision id"),
    ("D5", "DECISIONS.md decision id"),
    ("D9", "DECISIONS.md decision id"),
    ("D11", "DECISIONS.md decision id"),
    ("D13", "DECISIONS.md decision id"),
    ("D14", "DECISIONS.md decision id"),
    ("D15", "DECISIONS.md decision id"),
    ("D17", "DECISIONS.md decision id"),
    ("D18", "DECISIONS.md decision id"),
    ("D19", "DECISIONS.md decision id"),
]


if __name__ == "__main__":
    for k, f in NUMBERS.items():
        print(f"{k} = {f()}")
    for k, f in BLOCKS.items():
        print(f"--- {k}\n{f()}")
