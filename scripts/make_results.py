"""Generate RESULTS.md (and figures under results/figs/) from results/*.json.

    python scripts/make_results.py

Never hand-type numbers into RESULTS.md: every number below is read from a
results file. Each milestone adds a section; a missing file gives a "not run
yet" line instead of a table.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(RES, "figs")


def load(name: str):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def ci(c) -> str:
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def mg_table(tab: dict, names) -> list[str]:
    lines = ["| detour g | n rev | n ctrl | " + " | ".join(f"{n}: E_rev / E_ctrl / **MG** [95% CI]" for n in names) + " |",
             "|---|---|---|" + "---|" * len(names)]
    for lab, e in tab.items():
        cells = [f"{e[n]['E_rev']:.3f} / {e[n]['E_ctrl']:.3f} / **{e[n]['MG']:+.3f}** {ci(e[n]['MG_ci'])}" for n in names]
        few = "" if e["enough"] else " (few)"
        lines.append(f"| {lab}{few} | {e['n_rev']} | {e['n_ctrl']} | " + " | ".join(cells) + " |")
    return lines


def figures(mg: dict, hz: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        return [f"(figures skipped: {e})"]
    os.makedirs(FIGS, exist_ok=True)
    out = []
    tab = mg["main"]
    labs = list(tab)
    x = range(len(labs))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"episodic": ("#1f6feb", "o"), "none": ("#d1242f", "s"), "copy_last": ("#6e7781", "^"),
              "oracle": ("#2da44e", "D")}
    for n, (c, mk) in styles.items():
        y = [tab[b][n]["MG_rel"] for b in labs]
        lo = [tab[b][n]["MG_rel"] - tab[b][n]["MG_rel_ci"][0] for b in labs]
        hi = [tab[b][n]["MG_rel_ci"][1] - tab[b][n]["MG_rel"] for b in labs]
        ax.errorbar(list(x), y, yerr=[lo, hi], label=n, color=c, marker=mk, capsize=3, lw=1.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(list(x), labs)
    ax.set_xlabel("detour length g (steps since the cell was last visited)")
    ax.set_ylabel("relative memory gain  MG / E_ctrl")
    ax.set_title("Revisit memory gain (95% CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIGS, "memory_gain.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(f"![memory gain](results/figs/{os.path.basename(p)})")

    t = hz["table"]
    labs = list(t)
    x = range(len(labs))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    hstyles = {"episodic": ("#1f6feb", "o"), "none": ("#d1242f", "s"),
               "episodic_context_only": ("#8c959f", "v")}
    for n, (c, mk) in hstyles.items():
        if n not in t[labs[0]]:
            continue
        y = [t[b][n]["acc"] for b in labs]
        lo = [t[b][n]["acc"] - t[b][n]["ci"][0] for b in labs]
        hi = [t[b][n]["ci"][1] - t[b][n]["acc"] for b in labs]
        ax.errorbar(list(x), y, yerr=[lo, hi], label=n, color=c, marker=mk or None, capsize=3, lw=1.5)
    uni = uniform_key_cell_chance()
    if uni is not None:
        ax.axhline(uni[0], color="#000000", lw=1.0, ls="--", label=f"uniform guess (1/{uni[1]})")
    ax.set_xticks(list(x), labs)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("steps since the key was last seen")
    ax.set_ylabel("key cell predicted correctly")
    ax.set_title("Memory horizon (linear probe on held latents, 95% CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIGS, "memory_horizon.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(f"![memory horizon](results/figs/{os.path.basename(p)})")
    return out


def section_m2() -> list[str]:
    m2 = load("m2_checks.json")
    tn = load("train_none.json")
    L = ["## M2: world model without memory", ""]
    if m2 is None:
        return L + ["Not run yet (`python -m eval.m2_checks`).", ""]
    L += ["| bar | value | pass |", "|---|---|---|"]
    for k, b in m2["bars"].items():
        v = b.get("value")
        L.append(f"| {k} | {'missing' if v is None else f'{v:.4g}'} | {'yes' if b['pass'] else 'NO'} |")
    if tn:
        L += ["", f"Training: {tn['params']:,} parameters, {tn['steps_done']} steps, "
                  f"{tn['train_minutes']:.2f} min train / {tn['total_minutes']:.2f} min total on {tn['device']}."]
    return L + [""]


def uniform_key_cell_chance() -> tuple[float, int] | None:
    """1 / (number of cells the key can be placed on), computed from the game generator
    over the val seeds recorded in memory_horizon.json's data (val seeds 1_000_000..)."""
    try:
        sys.path.insert(0, ROOT)
        from game import render as R
        from game.dark_room import DarkRoom
    except Exception:  # pragma: no cover
        return None
    counts = []
    for seed in range(1_000_000, 1_000_200):       # data.collect.VAL_SEED0, --n-val 200
        env = DarkRoom(seed=seed)
        env.reset()
        cand = (env.cells != R.WALL) & (env.rooms != R.ROOM_DOOR)
        counts.append(int(cand.sum()))
    n = int(round(sum(counts) / len(counts)))
    return 1.0 / n, n


def read_this_first_m3(s: dict, mg: dict, hz: dict) -> list[str]:
    """Plain-language caveats for the M3 numbers; every figure is read from the result JSONs."""
    tn, te = load("train_none.json"), load("train_episodic.json")
    tab = mg["main"]
    bins = list(tab)
    L = ["### Read this first", ""]
    if tn and te:
        cost_n = tn["train_minutes"] * 60 / tn["steps_done"]
        cost_e = te["train_minutes"] * 60 / te["steps_done"]
        L.append(f"1. **Unequal training.** The episodic model trained {te['steps_done']} steps "
                 f"({te['train_minutes']:.1f} min) and the no-memory model {tn['steps_done']} steps "
                 f"({tn['train_minutes']:.1f} min), because a memory training step costs about "
                 f"{cost_e / cost_n:.1f}x as much ({cost_e:.3f} s vs {cost_n:.3f} s) and every run must finish in "
                 f"15 minutes. The handicap is on the memory model.")
    rel = [tab[b]["episodic"]["MG_rel"] for b in bins]
    o_rev = max(tab[b]["oracle"]["E_rev"] for b in bins)
    e_rev = [tab[b]["episodic"]["E_rev"] for b in bins]
    d = mg["paired_diff_MG_rel_episodic_minus_none"]
    L.append(f"2. **The gain is flat in detour length, not growing.** Episodic relative gain MG/E_ctrl is "
             f"{min(rel):.2f}-{max(rel):.2f} in every bin ({bins[0]} to {bins[-1]}). Why: the world is static and "
             f"memory slots never decay, so the frame seen on a revisit is identical to the stored frame however "
             f"long ago it was stored. The oracle's revisit error is exactly {o_rev:.3f}; the episodic model's "
             f"revisit error ({min(e_rev):.3f}-{max(e_rev):.3f}) measures \"find the right slot and use it\". What "
             f"grows is the advantage over the no-memory model, from {d[bins[0]]['diff']:+.2f} in the {bins[0]} bin "
             f"to {d[bins[1]]['diff']:+.2f} in the {bins[1]} bin, because the no-memory model's 2-frame context "
             f"covers the shortest detours. The original milestone wording expected the gain to grow with detour "
             f"length; that is not what was found.")
    cmg = [tab[b]["copy_last"]["MG"] for b in bins]
    excl = [b for b in bins if not (tab[b]["copy_last"]["MG_ci"][0] <= 0 <= tab[b]["copy_last"]["MG_ci"][1])]
    via10 = [b for b, v in s["gate"]["per_bin"].items()
             if v.get("checked") and not v["copy_last_ci_contains_0"] and v["copy_last_abs_lt_10pct_oracle"]]
    L.append(f"3. **Copy-last control is slightly negative.** Its MG ranges {min(cmg):+.3f} to {max(cmg):+.3f} "
             f"(oracle MG ~{min(tab[b]['oracle']['MG'] for b in bins):.2f}), with a 95% CI excluding 0 in "
             f"{len(excl)} of {len(bins)} bins ({', '.join(excl) or 'none'}); {len(via10)} bin(s) pass the sanity "
             f"gate only on the \"|MG| < 10% of oracle\" clause, which is loose. Revisit steps involve slightly "
             f"larger view changes than time-matched first visits; this bias runs against memory, not for it.")
    ep = [hz["table"][b]["episodic"]["acc"] for b in hz["table"]]
    L.append(f"4. **Memory horizon is {min(ep):.2f} for the episodic model by construction.** The slot for the cell "
             f"where the key was seen keeps that latent for the whole episode, so the probe can always read it "
             f"back. This shows the store keeps a decodable copy, not that the predictor uses it; the evidence "
             f"that the predictor uses memory is the revisit gain above. The old \"chance\" column (most common "
             f"key cell of the fit split) was degenerate (0 everywhere, because that cell never occurs in the test "
             f"split); it is replaced by a uniform guess over the cells the key can occupy.")
    return L + [""]


def section_m3() -> list[str]:
    s, mg, hz = load("sanity.json"), load("memory_gain.json"), load("memory_horizon.json")
    L = ["## M3: episodic memory", ""]
    if mg is None or s is None or hz is None:
        return L + ["Not run yet (`python -m eval.run`).", ""]
    L += read_this_first_m3(s, mg, hz)
    cfg = mg["config"]
    L += ["### Models", "", "| model | params | train steps | train min | total min | peak RSS MB |", "|---|---|---|---|---|---|"]
    for k, tr in cfg["training"].items():
        if "missing" in tr:
            L.append(f"| {k} | {cfg['params'][k]:,} | (no training file) | | | |")
        else:
            L.append(f"| {k} | {cfg['params'][k]:,} | {tr['steps_done']} | {tr['train_minutes']:.2f} | "
                     f"{tr['total_minutes']:.2f} | {tr['peak_rss_mb']:.0f} |")
    L += ["", f"Eval data: `{cfg['data']}`, {cfg['episodes']} episodes x {cfg['steps_per_episode']} steps. "
              f"Moving steps {mg['step_counts']['moving_steps']}, revisit steps {mg['step_counts']['revisit_steps']}, "
              f"control (first-visit) steps {mg['step_counts']['control_steps']}. CIs: {cfg['bootstrap']}.", ""]

    L += ["### Sanity gate", "", f"**{'PASS' if s['pass'] else 'FAIL'}** ({s['gate']['rule']}).".replace("|", "\\|"), "",
          "| bin | copy-last MG [95% CI] | oracle MG [95% CI] | pass |", "|---|---|---|---|"]
    for b, v in s["gate"]["per_bin"].items():
        if v["checked"]:
            L.append(f"| {b} | {v['copy_last_MG']:+.4f} {ci(v['copy_last_MG_ci'])} | {v['oracle_MG']:+.4f} "
                     f"{ci(v['oracle_MG_ci'])} | {'yes' if v['pass'] else 'NO'} |")
        else:
            L.append(f"| {b} | not checked: {v['reason']} | | |")
    if not s["pass"]:
        L += ["", "**The sanity gate failed, so none of the numbers below count.**"]

    names = ["none", "episodic", "copy_last", "oracle"]
    L += ["", "### Revisit memory gain", "",
          "`MG = E_ctrl - E_rev`: next-latent error on first-visit control steps (time-matched) minus error on "
          "steps that re-enter a cell last visited g steps ago. Positive = it remembers. `none` and `episodic` "
          "are each measured in their own latent space; `copy_last` and `oracle` in the episodic model's.", ""]
    L += mg_table(mg["main"], names)
    L += ["", "Relative gain `MG_rel = MG / E_ctrl` (scale-free), episodic minus none with a paired bootstrap CI:", "",
          "| bin | none MG_rel | episodic MG_rel | difference [95% CI] |", "|---|---|---|---|"]
    for b, v in mg["paired_diff_MG_rel_episodic_minus_none"].items():
        L.append(f"| {b} | {mg['main'][b]['none']['MG_rel']:+.3f} | {mg['main'][b]['episodic']['MG_rel']:+.3f} | "
                 f"{v['diff']:+.3f} {ci(v['ci'])} |")
    sec = mg["secondary_content_enters_view"]
    L += ["", "**Secondary breakdown (not a bar):** " + sec["note"], ""]
    L += mg_table(sec["table"], names)
    sec2 = mg["secondary_plain_enters_view"]
    L += ["", "**Secondary breakdown (not a bar):** " + sec2["note"], ""]
    L += mg_table(sec2["table"], names)

    L += ["", "### Memory horizon", "", hz["config"]["probe"] + ". Beliefs: " +
          "; ".join(f"`{k}` = {v}" for k, v in hz["config"]["beliefs"].items()) + ".", ""]
    t = hz["table"]
    cols = [c for c in ("none", "episodic", "episodic_context_only") if c in t[next(iter(t))]]
    uni = uniform_key_cell_chance()
    ucol = [] if uni is None else [f"uniform guess (1/{uni[1]})"]
    L += ["| steps since key seen | n | " + " | ".join(cols + ucol) + " |", "|---|---|" + "---|" * (len(cols) + len(ucol))]
    for b, e in t.items():
        L.append(f"| {b} | {e['n']} | " + " | ".join(f"{e[c]['acc']:.3f} [{e[c]['ci'][0]:.3f}, {e[c]['ci'][1]:.3f}]"
                                                    for c in cols)
                 + ("" if uni is None else f" | {uni[0]:.3f}") + " |")
    if uni is not None:
        L += ["", f"Uniform guess = 1 / {uni[1]}, the number of cells the key can be placed on (room floor, not the "
                  "doorway), counted with the game generator over the 200 val seeds. The JSON's `chance_prior_cell` "
                  "column (most common key cell of the fit split) is not shown: it is degenerate (that cell never "
                  "occurs in the test split)."]
    pa = hz["probe_frame_accuracy"]
    L += ["", "Probe accuracy on single held-out frames (26-way / given the key is in view): " +
          ", ".join(f"{k} {v['frame_acc_26way']:.3f} / {v['frame_acc_given_key_in_view']:.3f}" for k, v in pa.items()) + "."]

    L += ["", "### Bars", "", "| bar | pass | rule |", "|---|---|---|"]
    for k, b in mg["bars"].items():
        rule = b["rule"].replace("|", "\\|")
        L.append(f"| {k} | {'yes' if b['pass'] else 'NO'} | {rule} |")
    L += [""] + figures(mg, hz) + [""]

    ab = load("ablation_pure_jepa_memory.json")
    L += ["### Ablation: pure JEPA with memory from the start (w_content 0)", ""]
    if ab is None:
        L += ["Not run yet.", ""]
    else:
        L += [ab["question"], ""]
        if ab.get("ablation_training"):
            tr = ab["ablation_training"]
            L += [f"Ablation training: {tr['steps_done']} steps, {tr['train_minutes']:.2f} min.", ""]
        keys = list(next(iter(ab["content_probes"].values()))["mlp"])
        L += ["| encoder | probe | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
        for name, r in ab["content_probes"].items():
            for kind in ("linear", "mlp"):
                L.append(f"| {name} | {kind} | " + " | ".join(f"{r[kind][k]:.3f}" for k in keys) + " |")
        ref = ab["d9_reference"]
        L += ["", f"For context ({ref['source']}): key in view {ref['key_in_view_bal_acc']}, rugs "
                  f"{ref['rug_bal_acc_range'][0]}-{ref['rug_bal_acc_range'][1]}.", ""]
    return L


def read_this_first_m4(ts: dict | None, dg: dict | None, heads: dict) -> list[str]:
    """Caveats for the M4 numbers (must-fix from the M4 review). Numbers come from the JSONs,
    except the before/after figures of item 1, which only exist in DECISIONS.md D15."""
    L = ["### Read this first", ""]
    pooled = ts["table"]["pooled"] if ts else None
    pc = ts["config"]["planner"] if ts else {}
    L.append(f"1. **One planner setting changed after the test block was seen.** The CEM population was halved from "
             f"128 to {pc.get('population', '?')} (elites 16 to {pc.get('elites', '?')}) after the test block had been "
             f"run once, for speed only: the choice was made on single-episode CPU time and dev-block success, not on "
             f"test results. Pooled test success moved 0.85 to 0.86 (memory on), 0.34 to 0.35 (none), 0.28 to 0.29 "
             f"(memory off). These before/after figures are quoted as fixed text from DECISIONS.md D15; the earlier "
             f"run's JSON was overwritten, so they cannot be regenerated from `results/`.")
    if pooled:
        sp = pooled["shortest_path"]
        off_med = pooled["episodic_mem_off"]["median_steps_success"]
        none_med = pooled["none"]["median_steps_success"]
        line = (f"2. **Why memory-off still beats random** (none {pooled['none']['success']:.2f}, memory off "
                f"{pooled['episodic_mem_off']['success']:.2f}, random {pooled['random']['success']:.2f}). With no "
                f"memory the planner has nothing to steer by, so it wanders until the key comes back into its real "
                f"view; then the key detector steers it in. The detour stops as soon as the key has been out of view "
                f"for {ts['config']['out_of_view_min']} steps, so the key is usually close: the shortest path from the "
                f"detour's end to the key has median {sp['median']:.0f} steps (max {sp['max']}). Successful memory-off "
                f"runs take a median of {none_med:.0f} (none) and {off_med:.0f} (memory off) steps. This favours the "
                f"memory-off agents, i.e. it works against the headline gap.")
        pe = ts.get("per_episode", [])
        if pe and all("none_key_first_seen_step" in e for e in pe):
            import statistics
            parts = []
            n_succ_seen = n_succ = 0
            for a in ("episodic_mem_on", "none", "episodic_mem_off", "random"):
                seen = [e for e in pe if e[f"{a}_key_first_seen_step"] > 0]
                succ = [e for e in pe if e[f"{a}_success"]]
                n_succ += len(succ)
                n_succ_seen += sum(e[f"{a}_key_seen_in_return"] for e in succ)
                if not seen:
                    continue
                p_s = sum(e[f"{a}_success"] for e in seen) / len(seen)
                first = statistics.median(e[f"{a}_key_first_seen_step"] for e in seen)
                parts.append(f"{a}: key back in real view in {len(seen) / len(pe):.2f} of episodes (median at return "
                             f"step {first:.0f}), success once seen {p_s:.2f}")
            line += (" Measured from the per-episode `key_first_seen_step` field: " + "; ".join(parts) + ". "
                     f"No agent ever succeeded without the key first coming back into its real view (in "
                     f"{n_succ_seen} of {n_succ} successes it was in view before the pickup step, which the 5x5 view "
                     f"makes all but certain). So the memory-off agents succeed roughly when chance brings the key "
                     f"back into view, and then convert that into a pickup; the memory agent brings it back into view "
                     f"far more often.")
        L.append(line)
    L.append("3. **The \"memory switched off\" agent is outside its training conditions.** The episodic model always "
             "trained with memory tokens present; running it with none is a setting it never saw. The no-memory model "
             "(`none`) is the fair baseline. Both are reported.")
    splits = sorted({h["train_split"] for h in heads.values() if h})
    L.append(f"4. **The key detector and moved head use ground-truth labels offline**, on frozen latents from training "
             f"seeds only ({', '.join(f'`{s}`' for s in splits) or 'data/train.npz'}); they never train the world model. "
             f"The planner only ever applies them to latents.")
    if dg is not None:
        L.append(f"5. In imagination the key detector fires at the imagined arrival step only "
                 f"{dg['episodic_mem_on']['open_loop_true_path']['arrival_detector_under_agent']:.2f} of the time "
                 f"(open-loop diagnostic below, dev seeds); replanning every step compensates.")
    return L + [""]


def section_m4() -> list[str]:
    ts = load("task_success.json")
    L = ["## M4: planning agent", ""]
    heads = {k: load(f"heads_{k}.json") for k in ("episodic", "none")}
    L += read_this_first_m4(ts, load("planner_diagnostic.json"), heads)
    if any(heads.values()):
        L += ["### Readout heads (frozen latents, held-out `data/val.npz` frames)", "",
              "| model | key detector 26-way acc | acc given key in view | key-under-agent recall / precision | "
              "moved head acc (move actions) | on wall bumps (n) |", "|---|---|---|---|---|---|"]
        for k, h in heads.items():
            if h is None:
                L.append(f"| {k} | not run | | | | |")
                continue
            kd, mh = h["heldout"]["key_detector"], h["heldout"]["moved_head"]
            L.append(f"| {k} | {kd['acc_26way']:.4f} (majority {kd['majority_baseline_acc']:.3f}) | "
                     f"{kd['acc_given_key_in_view']:.4f} | {kd['under_agent_recall']:.3f} / {kd['under_agent_precision']:.3f} | "
                     f"{mh['acc_move_actions']:.4f} (always-moves {mh['always_moves_baseline_acc']:.3f}) | "
                     f"{mh['acc_wall_bumps']:.4f} ({mh['n_wall_bumps']}) |")
        L.append("")
    dg = load("planner_diagnostic.json")
    if dg is not None:
        L += ["### Open-loop diagnostic (dev seeds, not the reported block)", "",
              "The true shortest action sequence from the detour's end to the key is imagined with the agent's own "
              "machinery (dead-reckoned pose, memory read at imagined poses); does the key detector say \"key under "
              "agent\" at the imagined arrival step?", "",
              "| agent | arrival hit | pose correct at arrival | planner first action on a shortest path | "
              "best plan passes the key when executed |", "|---|---|---|---|---|"]
        for k in ("episodic_mem_on", "none", "episodic_mem_off"):
            if k in dg:
                o, p = dg[k]["open_loop_true_path"], dg[k]["planner_open_loop"]
                L.append(f"| {k} | {o['arrival_detector_under_agent']:.3f} | {o['arrival_pose_correct']:.3f} | "
                         f"{p['first_action_on_shortest_path']:.3f} | {p['best_plan_passes_key_when_executed']:.3f} |")
        L += ["", f"Dev seeds {dg['config']['dev_seeds'][0]}..{dg['config']['dev_seeds'][1]} x N in "
                  f"{dg['config']['detours']}; shortest path median {dg['config']['path_length_median']:.0f}, "
                  f"max {dg['config']['path_length_max']}.", ""]
    if ts is None:
        return L + ["Task eval not run yet (`python -m eval.task`).", ""]
    c = ts["config"]
    agents = ["episodic_mem_on", "none", "episodic_mem_off", "random"]
    L += ["### Task success", "",
          f"Spawn with the key in view; a momentum random walk (the same for every agent) detours for at least N "
          f"steps and until the key has been out of view for {c['out_of_view_min']} steps; then the agent has "
          f"{c['return_steps']} steps to pick the key up. Seeds {c['seeds'][0]}..{c['seeds'][1]} for every N "
          f"({c['n_seeds_per_detour']} per N, all reported, none dropped). {c['ci']}.", "",
          "| N | " + " | ".join(f"{a}: success [95% CI] (median steps)" for a in agents) +
          " | shortest path median (max) | detour length median (max) |",
          "|---|" + "---|" * (len(agents) + 2)]
    def med(x):
        return "-" if x is None else f"{x:.0f}"

    for lab, e in ts["table"].items():
        cells = [f"{e[a]['success']:.2f} [{e[a]['ci95'][0]:.2f}, {e[a]['ci95'][1]:.2f}] ({med(e[a]['median_steps_success'])})"
                 for a in agents]
        L.append(f"| {lab} | " + " | ".join(cells) + f" | {e['shortest_path']['median']:.0f} ({e['shortest_path']['max']}) | "
                 f"{e['detour_len']['median']:.0f} ({e['detour_len']['max']}) |")
    tm = ts["timing"]
    se = tm["single_episode"]
    L += ["", f"Planner: {c['planner']}; batched eval on {c['device']}. One episode at a time (the live demo's case, on "
              f"{se.get('device', '?')}): mean "
              f"{se['mean_ms']:.1f} ms per step (median {se['median_ms']:.1f}, p95 {se['p95_ms']:.1f}; "
              f"{se['n_steps']} steps over {se['n_episodes']} episodes). Batched eval: " +
          ", ".join(f"{k} {v['batched_ms_per_episode_step']:.1f} ms" for k, v in tm["batched"].items()) +
          f" per episode-step. `eval.task` wall-clock {ts['total_minutes']:.1f} min.", "",
          "| bar | pass | value |", "|---|---|---|"]
    for k, b in ts["bars"].items():
        v = b.get("value", b.get("values"))
        v = f"{v:.3f}" if isinstance(v, float) else ", ".join(f"{kk} {vv:.3f}" for kk, vv in v.items())
        L.append(f"| {k} | {'yes' if b['pass'] else 'NO'} | {v} |")
    return L + [""]


def light_figure(lj: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        return [f"(figure skipped: {e})"]
    os.makedirs(FIGS, exist_ok=True)
    t = lj["where_is_light_acc"]
    labs = list(t)
    x = list(range(len(labs)))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"predictive": ("#1f6feb", "o"), "static": ("#d1242f", "s"), "last_seen": ("#6e7781", "^"),
              "oracle_dynamics": ("#2da44e", "D")}
    for n, (c, mk) in styles.items():
        y = [t[b][n]["mean"] for b in labs]
        lo = [t[b][n]["mean"] - t[b][n]["ci"][0] for b in labs]
        hi = [t[b][n]["ci"][1] - t[b][n]["mean"] for b in labs]
        ax.errorbar(x, y, yerr=[lo, hi], label=n, color=c, marker=mk, capsize=3, lw=1.5)
    ax.set_xticks(x, labs)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("steps since the light was last in view")
    ax.set_ylabel("belief = true light cell")
    ax.set_title("Where is the light now? (95% CI)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = os.path.join(FIGS, "light_where.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return [f"![where is the light](results/figs/{os.path.basename(p)})"]


def section_m6() -> list[str]:
    lj = load("light.json")
    L = ["## M6 (stretch): predictive memory and a moving light", ""]
    if lj is None:
        return L + ["_Not run yet: `python -m eval.light`._", ""]
    c = lj["config"]
    wa, wd = lj["where_is_light_acc"], lj["where_is_light_dist"]
    tr = c.get("training") or {}
    dv = lj["drift_val"]
    beats = lj["bins_where_predictive_beats_static_nonoverlap"]
    cp = lj["content_probe"]["wm_light_episodic"]
    pc = lj["predictor_next_light"]
    L += ["### Read this first", ""]
    L.append(f"1. **The light differs from the original spec in two ways, both decided before any data was collected.** "
             f"It moves one cell per step (spec: one per 2 steps) and its 5-cell track is drawn as a rail. The "
             f"predictor sees only 2 frames, so at one cell per 2 steps half of all frame pairs show the light "
             f"standing still and its direction could not be known on exactly the steps it is about to move; and "
             f"without a visible track the turning points could not be known at all.")
    L.append(f"2. **One new training run, same recipe as the M3 episodic model.** "
             f"{tr.get('steps_done')} steps, {tr.get('train_minutes', 0):.1f} min train / "
             f"{tr.get('total_minutes', 0):.1f} min total"
             + (" (stopped early by the 13-minute wall-clock guard: the laptop was swapping heavily during the run, "
                "so the planned 3800 steps did not fit)" if tr.get("stopped_early") else "") +
             ". Predictive memory reuses these weights with no retraining.")
    L.append(f"3. **A stepped slot can only follow the light while the light stays inside that slot's own 5x5 view.** "
             f"Stepping imagines the view from the slot's cell as if the agent had stood there; a slot that did not "
             f"see the light cannot make it appear, and once the light leaves a slot's view the slot no longer "
             f"carries it. Slots that saw the light in only one of their two stored frames do not know its direction "
             f"(see the drift table: 'saw once').")
    L.append(f"4. **The belief rule is the key-horizon rule** (most confident probe vote among every latent held). "
             f"For static memory this can pick an old sighting over a recent one; the `last_seen` row (the true "
             f"cell where the light was last in view, ground truth) is the natural static reference (static memory "
             f"can beat it: the light's motion repeats every 8 steps, so an older sighting is sometimes right), and "
             f"`oracle_dynamics` (last seen cell and true direction advanced by the true rule) is exact by "
             f"construction. A secondary 'newest' rule is shown too. With the light in view (bin 0) the rule gives "
             f"static {wa['0']['static']['mean']:.2f} against {wa['0']['static_newest']['mean']:.2f} for the 'newest' "
             f"rule: an old, confident sighting in a memory slot often outvotes the current frame. Predictive memory "
             f"scores {wa['0']['predictive']['mean']:.2f} there because many of its stepped slots have faded (item 6) "
             f"and stop voting. So the 'agree at 0' bar fails because of the voting rule, not because the two "
             f"memories hold different current frames.")
    L.append(f"5. **`step_mem` was chosen on training-split episodes** by a rule fixed in advance "
             f"({c['step_mem_rule']}); chosen: `{c['step_mem_chosen']}`"
             + (f", remedy ({c['remedy']}) used" if c.get("remedy") else ", no drift remedy needed") + ".")
    pm_ = pc["in_view_t-1_t_t+1, agent moved"]
    ps_ = pc["in_view_t-1_t_t+1, agent stayed"]
    sl = lj["stepped_light_slots_val"]
    cx = lj["context_decodability"]
    tj = load("train_light_episodic.json") or {}
    ve = tj.get("val_evals", [])
    lr_end = (tj.get("curves", {}).get("lr") or [None])[-1]
    lr0 = (tj.get("config") or {}).get("lr")
    trend = ", ".join(f"{e['mse_model']:.3f} at step {e['step']}" for e in ve)

    def slot_row(k):
        e = sl[k]
        return (f"after {k} step{'s' if k != '1' else ''}: still in its stored cell {e['still_in_stored_cell']:.0%}, "
                f"gone {e['gone']:.0%}, at its true current cell {e['at_true_current_cell']:.0%}")
    L.append(f"6. **The world model did not learn to move the light; under STAY it leaves the light where it was, and "
             f"repeated stepping then makes it fade.** Stepping uses the STAY action. On real frames where the agent "
             f"stayed and the light was in view at t-1, t and t+1 (n={ps_['n']}), the light probe finds the light in "
             f"its true next cell on the predicted latent {ps_['probe_on_predicted_hits_true_cell']:.1%} of the time "
             f"and in its old cell {ps_['probe_on_predicted_at_cell_of_t']:.1%} (no light: "
             f"{ps_['probe_on_predicted_says_no_light']:.1%}): the predictor copies the frame. Slots that show the "
             f"light when written (val run, table below): " + "; ".join(slot_row(k) for k in ("1", "5", "10", "20")
                                                                        if sl[k].get("n")) +
             ". So a stepped slot behaves like a static one for the first few steps, then loses the light. Only on "
             f"frames where the agent moved (n={pm_['n']}) is the predicted light weak and smeared: the linear probe "
             f"says 'no light' {pm_['probe_on_predicted_says_no_light']:.1%}, while the light decoder still finds a "
             f"light somewhere {pm_['decoder_on_predicted_light_anywhere']:.1%} of the time (true cell "
             f"{pm_['decoder_on_predicted_light_at_true_cell']:.1%}, old cell "
             f"{pm_['decoder_on_predicted_light_at_cell_of_t']:.1%}); a squared-error hedge between possible "
             f"positions fits those frames. The direction is not missing from the input: a probe from the "
             f"predictor's own context (z_t-1, z_t, a_t-1, a_t), fitted on the training split, predicts the light's "
             f"next cell on val {cx['mlp_val_acc']:.0%} of the time (MLP; linear {cx['linear_val_acc']:.0%}). The "
             f"predictor has not learned to use it. Training was still improving when the wall-clock guard stopped it "
             f"(val one-step error {trend}) and the learning rate had not finished annealing (last "
             + (f"{lr_end:.1e}" if lr_end else "n/a") + (f" against {0.05 * lr0:.1e} at the end of the schedule"
                                                         if lr0 else "") + ").")
    L.append(f"7. **`step_mem = none` steps slots with no memory tokens**, a setting the episodic model never saw in "
             f"training (it always had memory tokens). This is not what blocks motion: on the real 'agent stayed' "
             f"frames above the predictor has full memory and still puts the light in its true cell "
             f"{ps_['probe_on_predicted_hits_true_cell']:.1%} of the time.")
    L.append(f"8. Predictive beats static with non-overlapping 95% CIs in bins: "
             f"{', '.join(beats) if beats else 'none'}.")
    L.append("")
    L += ["### Does the latent encode the light?", "",
          "Linear 26-way probe (25 view offsets + no light), fit on `light_train` latents, scored on `light_val`.", "",
          "| encoder | 26-way acc | acc given light in view | light-in-view balanced acc | per-offset recall mean / min | majority |",
          "|---|---|---|---|---|---|"]
    for name, e in lj["content_probe"].items():
        L.append(f"| {name} | {e['acc_26way']:.3f} | {e['acc_given_light_in_view']:.3f} | {e['light_in_view_bal_acc']:.3f} "
                 f"| {e['per_offset_recall_mean']:.3f} / {e['per_offset_recall_min']:.3f} | {e['majority_baseline']:.3f} |")
    ld = lj["light_decoder_val"]
    L += ["", f"Per-cell light decoder (8 classes, val): per-cell accuracy {ld['per_cell_acc']:.3f}, light-cell recall "
              f"{ld['light_cell_recall']:.3f}, precision {ld['light_cell_precision']:.3f}.", "",
          "**Predictor, one step:** probe applied to the teacher-forced prediction of the next latent; does it put the "
          "light in its true cell at t+1?", "",
          "| condition | n | probe: true cell | probe on real next latent (ceiling) | probe: no light | probe: cell at t | decoder: light anywhere | decoder: true cell | decoder: cell at t |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, e in pc.items():
        L.append(f"| {name} | {e['n']} | {e['probe_on_predicted_hits_true_cell']:.3f} | "
                 f"{e['probe_on_real_next_frame (ceiling)']:.3f} | {e['probe_on_predicted_says_no_light']:.3f} | "
                 f"{e['probe_on_predicted_at_cell_of_t']:.3f} | {e['decoder_on_predicted_light_anywhere']:.3f} | "
                 f"{e['decoder_on_predicted_light_at_true_cell']:.3f} | {e['decoder_on_predicted_light_at_cell_of_t']:.3f} |")
    L += ["", "The 'light stays put' baseline is 0 in every row (the light moves every step). Decoder columns: the "
              "per-cell light decoder applied to the predicted latent.", "",
          f"**Is the direction in the predictor's input?** A probe from (z_t-1, z_t, a_t-1, a_t) to the light's cell at "
          f"t+1, fitted on `light_train` ({cx['n_train']} frames, light in view at t-1, t, t+1), scores "
          f"{cx['mlp_val_acc']:.3f} (MLP) / {cx['linear_val_acc']:.3f} (linear) on `light_val` ({cx['n_val']} frames), "
          f"against {pc['in_view_t-1_t_t+1']['probe_on_predicted_hits_true_cell']:.3f} for the predictor."]
    L += ["", "### Drift of stepped slots (val)", "",
          "Light-free slots: the slot's 5x5 view contains no track cell, so its true view never changes. Track slots: "
          "the view contains track cells; 'light state' = the probe's class for the slot (light offset or none) equals "
          "the true current one. k = number of times the slot has been stepped.", "",
          "| k | light-free n | latent MSE (mean sq. norm) | decoder acc predictive / static | track slots: light state predictive / static (n) | saw twice | saw once | not at write |",
          "|---|---|---|---|---|---|---|---|"]

    def ps(e):
        if not e["n"]:
            return "n/a"
        return f"{e['light_state_acc_predictive']:.3f} / {e['light_state_acc_static']:.3f} ({e['n']})"
    for k, e in dv.items():
        if not e.get("light_free_slots_n"):
            continue
        L.append(f"| {k} | {e['light_free_slots_n']} | {e['light_free_latent_mse']:.4f} ({e['light_free_latent_mean_sq_norm']:.2f}) "
                 f"| {e['light_free_decoder_acc_predictive']:.3f} / {e['light_free_decoder_acc_static']:.3f} "
                 f"| {ps(e['track_slots_all'])} | {ps(e['track_slots_saw_twice'])} | {ps(e['track_slots_saw_once'])} "
                 f"| {ps(e['track_slots_not_at_write'])} |")
    L += ["", "Stepped slots that show the light (val run; under remedy (a) these are the only slots stepped): where "
              "does the light probe put the light after k steps? 'Still in stored cell' counts a light that has not "
              "moved, including the times the true light happens to be back in that cell; 'at true current cell' "
              "overlaps it in exactly those cases (e.g. k = 2 and 10, when the light's cycle has brought it back), "
              "so the columns need not sum to 1. 'Elsewhere' (moved to a wrong cell) never occurs.", "",
          "| k | n | still in stored cell | gone | at true current cell | elsewhere |", "|---|---|---|---|---|---|"]
    for k, e in sl.items():
        if e.get("n"):
            L.append(f"| {k} | {e['n']} | {e['still_in_stored_cell']:.3f} | {e['gone']:.3f} | "
                     f"{e['at_true_current_cell']:.3f} | {e['elsewhere']:.3f} |")
    L += ["", "Choice of `step_mem` on training-split episodes, stepping **every** slot (no remedy): light-free "
              "slots' latent MSE and decoder accuracy by k.", "",
          "| step_mem | " + " | ".join(f"k={k}" for k in lj["dev_step_mem_choice"][c["step_mem_chosen"]]["drift"]) + " |",
          "|---|" + "---|" * len(lj["dev_step_mem_choice"][c["step_mem_chosen"]]["drift"])]
    for v, e in lj["dev_step_mem_choice"].items():
        L.append(f"| {v} | " + " | ".join(f"{r['light_free_latent_mse']:.3f} / {r['light_free_decoder_acc_predictive']:.3f}"
                                          for r in e["drift"].values()) + " |")
    if c.get("remedy") == "a":
        L += ["", "Because no variant kept light-free slots within 95% of their decoder accuracy after 40 steps, the "
                  "val run used remedy (a): only slots whose stored latent shows the light (light probe) are stepped; "
                  "the val drift table above is therefore near zero for light-free slots by construction."]
    names = ("static", "predictive", "last_seen", "oracle_dynamics")
    L += ["", "### Where is the light now?", "",
          f"Val, {c['val_episodes']} episodes x {c['steps_per_episode']} steps; steps where the light has been seen at "
          "least once. Bin 0 = in view now. Exact-cell accuracy [95% CI] / mean cell distance.", "",
          "| steps since seen | n | " + " | ".join(names) + " | predictive - static [95% CI] |",
          "|---|---|" + "---|" * len(names) + "---|"]
    for b, e in wa.items():
        cells = [f"{e[n]['mean']:.3f} [{e[n]['ci'][0]:.3f}, {e[n]['ci'][1]:.3f}] / {wd[b][n]['mean']:.2f}" for n in names]
        dd = lj["predictive_minus_static_acc"][b]
        L.append(f"| {b} | {e['n']} | " + " | ".join(cells) + f" | {dd['diff']:+.3f} [{dd['ci'][0]:+.3f}, {dd['ci'][1]:+.3f}] |")
    L += ["", "Secondary (not a bar): the 'newest' rule, and the context frames alone. Where predictive beats "
              "static under this rule (e.g. 3-5 steps), it is an artifact, not motion prediction: for predictive "
              "memory every stepped slot stands for 'now', so 'newest' collapses to the most confident surviving "
              "slot, and a light frozen in its old cell is right again whenever the light's 8-step cycle brings it "
              "back there.", "",
          "| steps since seen | static_newest | predictive_newest | context_only |", "|---|---|---|---|"]
    for b, e in wa.items():
        L.append(f"| {b} | " + " | ".join(f"{e[n]['mean']:.3f} [{e[n]['ci'][0]:.3f}, {e[n]['ci'][1]:.3f}]"
                                          for n in ("static_newest", "predictive_newest", "context_only")) + " |")
    L += [""] + light_figure(lj) + [""]
    L += ["### Revisit memory gain (static vs predictive)", "",
          f"M3 definitions. Sanity gate on all steps (copy-last, oracle): **{'PASS' if lj['sanity_gate']['pass'] else 'FAIL'}**. "
          "Below: steps whose target cell's view contains a track cell. All four in the light model's latent space.", ""]
    L += mg_table(lj["revisit_gain_track_visible"], ("static", "predictive", "copy_last", "oracle"))
    L += ["", "The small edge of predictive over static at detours of up to 5 steps comes from slots that are frozen "
              "or fading (item 6), not from moving the light; at longer detours the faded slots cost it.", "",
          "MG predictive - static (paired bootstrap), track visible / all steps:", "",
          "| bin | track visible | all steps |", "|---|---|---|"]
    for b, e in lj["mg_predictive_minus_static_track_visible"].items():
        a_ = lj["mg_predictive_minus_static_all"][b]
        L.append(f"| {b} | {e['diff']:+.4f} {ci(e['ci'])} | {a_['diff']:+.4f} {ci(a_['ci'])} |")
    L += ["", "### Bars", "", "| bar | pass | rule |", "|---|---|---|"]
    for k, b in lj["bars"].items():
        L.append(f"| {k} | {'yes' if b['pass'] else 'NO'} | {b.get('rule', '')} |".replace("|MG|", "\\|MG\\|"))
    return L + [""]


def section_m6b() -> list[str]:
    """M6b: predictor-only fine-tune on cached frozen latents. Shown only when results/light_ft.json exists."""
    fj = load("light_ft.json")
    if fj is None:
        return []
    lj = load("light.json") or {}
    ft = load("finetune_light.json") or {}
    L = ["## M6b: does more predictor training make the light move?", ""]
    curve = ft.get("curve", [])
    c0, cN = (curve[0], curve[-1]) if curve else ({}, {})
    rows = ("in_view_t-1_t_t+1, agent stayed", "in_view_t-1_t_t+1, agent moved")
    dct = (ft.get("data_check") or {}).get("light_train", {})
    rep = ft.get("step0_reproduces_m6") or {}
    bars_b, bars_a = lj.get("bars", {}), fj["bars"]
    key_bars = ("predictive_beats_static_3_5_and_6_10", "static_and_predictive_agree_at_0")
    yes = lambda b: "PASS" if b.get("pass") else "FAIL"  # noqa: E731

    def chk(p, r):
        e = p.get(r, {})
        return (f"true cell {e.get('probe_on_predicted_hits_true_cell', float('nan')):.1%}, old cell "
                f"{e.get('probe_on_predicted_at_cell_of_t', float('nan')):.1%}, no light "
                f"{e.get('probe_on_predicted_says_no_light', float('nan')):.1%}")

    L += ["### Read this first", ""]
    L.append(f"1. **One fine-tuning run of the predictor only, on latents of the frozen M6 encoder.** Started from the "
             f"M6 weights; loss = one-step MSE + {ft.get('config', {}).get('w_roll')} x 3-step rollout MSE with the "
             f"same episodic memory reads as training (SIGReg and the content term act only on the encoder and drop "
             f"out). {ft.get('steps_done')} of {ft.get('steps_planned')} steps at batch "
             f"{ft.get('config', {}).get('batch')}, {ft.get('train_minutes', 0):.1f} min train / "
             f"{ft.get('total_minutes', 0):.1f} min total; wall-clock guard "
             f"{'fired' if ft.get('wall_clock_guard_fired') else 'did not fire'}. Encoder byte-identical afterwards: "
             f"{'yes' if ft.get('encoder_unchanged') else 'NO'}. The M6 light probe and decoder are reused unchanged "
             f"(not refit). Checkpoint: `checkpoints/wm_light_episodic_ft.pt` (not shipped).")
    L.append(f"2. **Step 0 reproduces M6** ({'yes' if rep.get('ok') else 'NO'}): val one-step MSE "
             f"{c0.get('val_one_step_mse', float('nan')):.4f}; agent stayed: {chk(c0, rows[0])}; agent moved: "
             f"{chk(c0, rows[1])}.")
    L.append(f"3. **After fine-tuning** (step {cN.get('step')}): val one-step MSE "
             f"{cN.get('val_one_step_mse', float('nan')):.4f}; agent stayed: {chk(cN, rows[0])}; agent moved: "
             f"{chk(cN, rows[1])}.")
    L.append(f"4. **Data check (training split).** Steps with the light in view at t-1, t and t+1: "
             f"{dct.get('n_light_in_view_t-1_t_t+1')}; of these the action at t was STAY in "
             f"{dct.get('action_at_t_is_STAY')} ({dct.get('frac_STAY_action_among_light_in_view_3', 0):.1%}) and a move "
             f"in {dct.get('action_at_t_is_a_move')}; the agent's position was unchanged in "
             f"{dct.get('agent_position_unchanged')} (STAY {dct.get('STAY_action_and_position_unchanged')}, bumped a "
             f"wall {dct.get('move_action_but_position_unchanged (bumped a wall)')}). STAY is "
             f"{dct.get('n_stay_action_total', 0) / max(dct.get('n_steps_total', 1), 1):.1%} of all training actions. "
             f"Memory slots are stepped with STAY, so the case predictive memory needs (light in view, agent "
             f"standing still) is a small fraction of the frames that show the light moving.")
    L.append("5. **M6 bars, unchanged** (before -> after): " + "; ".join(
        f"`{k}` {yes(bars_b.get(k, {}))} -> {yes(bars_a.get(k, {}))}" for k in key_bars) + ".")
    moved_light = all(bars_a.get(k, {}).get("pass") for k in key_bars)
    L.append("6. **Reading.** " + (
        "Both M6 bars now pass: under the same metrics, a few more minutes of predictor training made predictive "
        "memory track the light, which supports the under-training explanation." if moved_light else
        "The M6 bars still fail after the fine-tune. More predictor-only training on the frozen encoder's latents, "
        "with the same objective and data, did not make predictive memory track the light; this does not support "
        "the under-training explanation at this budget. It cannot rule out that longer joint training (encoder and "
        "predictor together), a different objective, or more STAY-with-light data would."))
    L += ["", "### Fine-tuning curve (whole val split)", "",
          "Light probe (M6, unchanged) on the predicted next latent, frames with the light in view at t-1, t, t+1.", "",
          "| step | val one-step MSE | stayed n | stayed: true / old / none | moved n | moved: true / old / none |",
          "|---|---|---|---|---|---|"]
    for p in curve:
        s, m = p[rows[0]], p[rows[1]]
        L.append(f"| {p['step']} | {p['val_one_step_mse']:.4f} | {s['n']} | {s['probe_on_predicted_hits_true_cell']:.3f} / "
                 f"{s['probe_on_predicted_at_cell_of_t']:.3f} / {s['probe_on_predicted_says_no_light']:.3f} | {m['n']} | "
                 f"{m['probe_on_predicted_hits_true_cell']:.3f} / {m['probe_on_predicted_at_cell_of_t']:.3f} / "
                 f"{m['probe_on_predicted_says_no_light']:.3f} |")
    L += ["", "### Data check: light in view at t-1, t and t+1", "",
          "| split | all steps | STAY actions (all steps) | light in view t-1, t, t+1 | action STAY | action move | "
          "position unchanged | position changed |", "|---|---|---|---|---|---|---|---|"]
    for sp, e in (ft.get("data_check") or {}).items():
        L.append(f"| {sp} | {e['n_steps_total']} | {e['n_stay_action_total']} | {e['n_light_in_view_t-1_t_t+1']} | "
                 f"{e['action_at_t_is_STAY']} | {e['action_at_t_is_a_move']} | {e['agent_position_unchanged']} | "
                 f"{e['agent_position_changed']} |")
    pb, pa = lj.get("predictor_next_light", {}), fj["predictor_next_light"]
    L += ["", "### Before / after: predictor, one step", "",
          "| condition | n | probe: true cell (M6 -> M6b) | probe: cell at t | probe: no light | decoder: true cell | "
          "decoder: cell at t |", "|---|---|---|---|---|---|---|"]
    for r, e in pa.items():
        b = pb.get(r, {})

        def ba(k):
            return f"{b.get(k, float('nan')):.3f} -> {e[k]:.3f}"
        L.append(f"| {r} | {e['n']} | {ba('probe_on_predicted_hits_true_cell')} | {ba('probe_on_predicted_at_cell_of_t')} | "
                 f"{ba('probe_on_predicted_says_no_light')} | {ba('decoder_on_predicted_light_at_true_cell')} | "
                 f"{ba('decoder_on_predicted_light_at_cell_of_t')} |")
    wb, wa = lj.get("where_is_light_acc", {}), fj["where_is_light_acc"]

    def cc(e):
        return f"{e['mean']:.3f} [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
    L += ["", "### Before / after: where is the light now?", "",
          "Exact-cell accuracy [95% CI], same bins, belief rule and bootstrap as M6. Static memory holds the same "
          "latents in both (encoder unchanged), so its column can differ only through the context frames' votes, "
          "which are also unchanged.", "",
          "| steps since seen | n | static (M6) | predictive (M6) | static (M6b) | predictive (M6b) | last_seen | "
          "M6b predictive - static [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for b, e in wa.items():
        o = wb.get(b, {})
        dd = fj["predictive_minus_static_acc"][b]
        L.append(f"| {b} | {e['n']} | {cc(o['static']) if o else 'n/a'} | {cc(o['predictive']) if o else 'n/a'} | "
                 f"{cc(e['static'])} | {cc(e['predictive'])} | {cc(e['last_seen'])} | "
                 f"{dd['diff']:+.3f} [{dd['ci'][0]:+.3f}, {dd['ci'][1]:+.3f}] |")
    sb, sa = lj.get("stepped_light_slots_val", {}), fj["stepped_light_slots_val"]
    L += ["", "### Before / after: stepped slots that show the light (val)", "",
          "| k | n (M6 / M6b) | still in stored cell | gone | at true current cell |", "|---|---|---|---|---|"]
    for k in ("1", "5", "10", "20"):
        b, e = sb.get(k, {}), sa.get(k, {})
        if not e.get("n"):
            continue
        L.append(f"| {k} | {b.get('n')} / {e['n']} | " + " | ".join(
            f"{b.get(q, float('nan')):.3f} -> {e[q]:.3f}" for q in ("still_in_stored_cell", "gone", "at_true_current_cell"))
                 + " |")
    cfg_b, cfg_a = lj.get("config", {}), fj["config"]
    L += ["", f"`step_mem` (same rule as M6, rerun with the fine-tuned predictor on training-split episodes): "
              f"M6 `{cfg_b.get('step_mem_chosen')}` remedy {cfg_b.get('remedy')} -> M6b `{cfg_a['step_mem_chosen']}` "
              f"remedy {cfg_a.get('remedy')}. Light-free slots stepped with no remedy, decoder accuracy at k = 40 / "
              "k = 0 (M6 -> M6b): " + "; ".join(
                  f"{v} {lj.get('dev_step_mem_choice', {}).get(v, {}).get('free_dec_acc_ratio_k40_vs_k0', float('nan')):.3f}"
                  f" -> {e['free_dec_acc_ratio_k40_vs_k0']:.3f}" for v, e in fj["dev_step_mem_choice"].items()) + ".", ""]
    L += ["| k | light-free decoder acc, predictive (M6 -> M6b) | track slots light state, predictive (M6 -> M6b) |",
          "|---|---|---|"]
    db, da = lj.get("drift_val", {}), fj["drift_val"]
    for k in ("1", "5", "10", "20"):
        b, e = db.get(k, {}), da.get(k, {})
        if not e.get("light_free_slots_n"):
            continue
        L.append(f"| {k} | {b.get('light_free_decoder_acc_predictive', float('nan')):.3f} -> "
                 f"{e['light_free_decoder_acc_predictive']:.3f} | "
                 f"{(b.get('track_slots_all') or {}).get('light_state_acc_predictive') or float('nan'):.3f} -> "
                 f"{(e['track_slots_all']['light_state_acc_predictive'] or float('nan')):.3f} |")
    L += ["", "### Bars (M6 definitions, unchanged)", "", "| bar | M6 | M6b | rule |", "|---|---|---|---|"]
    for k, b in bars_a.items():
        L.append(f"| {k} | {yes(bars_b.get(k, {}))} | {yes(b)} | {b.get('rule', '')} |".replace("|MG|", "\\|MG\\|"))
    L.append("")
    L.append(f"Sanity gate (copy-last, oracle) with the fine-tuned predictor: **{yes(fj['sanity_gate'])}**.")
    return L + [""]


def main() -> int:
    L = ["# Results", "", "Generated by `python scripts/make_results.py` from `results/*.json`. Do not edit by hand.", ""]
    L += section_m2()
    L += section_m3()
    L += section_m4()
    L += section_m6()
    L += section_m6b()
    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {os.path.join(ROOT, 'RESULTS.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
