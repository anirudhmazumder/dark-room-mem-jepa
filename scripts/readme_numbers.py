"""Write the numbers in README.md from results/*.json (never typed by hand).

    python scripts/readme_numbers.py

Replaces everything between ``<!-- BEGIN GENERATED: numbers -->`` and
``<!-- END GENERATED: numbers -->`` in README.md, and the one-line GIF note
between ``<!-- BEGIN GENERATED: gif -->`` and ``<!-- END GENERATED: gif -->``.
"""

from __future__ import annotations

import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load(name):
    p = os.path.join(ROOT, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x):
    return f"{100 * x:.0f}%"


def gif_block(ts) -> str:
    from demo.record import RULE

    if ts is None:
        return "_(GIF not recorded yet: run `python -m demo.record`.)_"
    pe = ts["per_episode"]
    i = next((i for i, e in enumerate(pe) if e["episodic_mem_on_success"] and not e["none_success"]), None)
    p = ts["table"]["pooled"]
    n = p["episodic_mem_on"]["n"]
    if i is None:
        seed = "no episode matched"
    else:
        e = pe[i]
        where = ("it is the very first test episode" if i == 0 else
                 f"it is test episode number {i + 1} in the stored order")
        seed = f"seed {e['seed']} with a detour of at least {e['N']} steps; {where}"
    return (f"_The GIF is one episode ({seed}), picked by a fixed rule: the {RULE}. "
            f"Over all {n} test episodes the memory agent reached the key in {pct(p['episodic_mem_on']['success'])} "
            f"of them and the no-memory agent in {pct(p['none']['success'])}, so memory-off sometimes succeeds and "
            f"memory-on sometimes fails._")


def numbers_block(ts, mg, tr_none, tr_epi, bel) -> str:
    L = []
    if ts:
        p = ts["table"]["pooled"]
        n = p["episodic_mem_on"]["n"]
        c = ts["config"]
        L += [f"**Does it get back to the key?** {n} test episodes ({c['n_seeds_per_detour']} rooms x detours of at least "
              f"{', '.join(map(str, c['detours_N']))} steps), {c['return_steps']} steps allowed, 95% intervals.", "",
              "| agent | reached the key |", "|---|---|"]
        names = {"episodic_mem_on": "memory ON (memory model)",
                 "none": "memory OFF (no-memory model, what `M` switches to)",
                 "episodic_mem_off": "memory model with its memory emptied",
                 "random": "random moves"}
        for k, lab in names.items():
            e = p[k]
            L.append(f"| {lab} | {pct(e['success'])} [{pct(e['ci95'][0])}, {pct(e['ci95'][1])}] |")
        L.append("")
    if mg:
        rows = [(lab, e) for lab, e in mg["main"].items() if lab != "1-2"]
        epi = [e["episodic"]["MG_rel"] for _, e in rows]
        non = [e["none"]["MG_rel"] for _, e in rows]
        e0 = rows[0][1]["episodic"]
        span = f"from {rows[0][0].split('-')[0]} to {rows[-1][0]} steps"
        L += [f"**Does memory help it predict?** When the agent walks back into a place it has seen before, the memory "
              f"model's prediction error drops by {pct(min(epi))}-{pct(max(epi))} compared with walking into a new place "
              f"(revisit error {e0['E_rev']:.3f} vs {e0['E_ctrl']:.3f}). For the no-memory model the drop is "
              f"between {100 * min(non):+.0f}% and {100 * max(non):+.0f}%, i.e. about nothing, once the place is more than 2 steps back. "
              f"This holds for every detour length {span}.", ""]
    if tr_none and tr_epi:
        L += [f"**Training:** no-memory model {tr_none['steps_done']} steps ({tr_none['train_minutes']:.1f} min), "
              f"memory model {tr_epi['steps_done']} steps ({tr_epi['train_minutes']:.1f} min), "
              f"{tr_epi['params']:,} parameters each, on the laptop's GPU.", ""]
    if ts:
        se = ts["timing"]["single_episode"]
        L += [f"**Speed:** planning one step takes {se['mean_ms']:.0f} ms on average on the CPU (p95 {se['p95_ms']:.0f} ms).", ""]
    if bel:
        b = ", ".join(f"{k} model {v['heldout']['per_cell_acc']:.1%} per cell (rug/key cells "
                      f"{v['heldout']['acc_rug_or_key_cells']:.1%})" for k, v in bel.items() if v)
        L += [f"**Memory panel decoder** (held-out frames): {b}.", ""]
    L.append("Full tables and caveats: [RESULTS.md](RESULTS.md).")
    return "\n".join(L)


def replace(text, tag, body):
    pat = re.compile(rf"(<!-- BEGIN GENERATED: {tag} -->\n).*?(<!-- END GENERATED: {tag} -->)", re.S)
    if not pat.search(text):
        raise SystemExit(f"README.md has no GENERATED: {tag} block")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main() -> int:
    ts = load("task_success.json")
    bel = {"memory": load("belief_episodic.json"), "no-memory": load("belief_none.json")}
    path = os.path.join(ROOT, "README.md")
    text = open(path).read()
    text = replace(text, "numbers", numbers_block(ts, load("memory_gain.json"), load("train_none.json"),
                                                  load("train_episodic.json"), bel))
    text = replace(text, "gif", gif_block(ts))
    open(path, "w").write(text)
    print(f"updated {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
