"""Record a side-by-side GIF: memory OFF (left) vs memory ON (right), same seed, same detour.

    python -m demo.record [--seed N --detour 20] [--out assets/demo.gif]

Default episode, chosen by a fixed rule (not by eye): the first episode in
``results/task_success.json``'s per-episode list (the task eval's test block, in
its stored order: N=10 seeds first) where the memory agent succeeded and the
no-memory agent failed, i.e. where both agents had their majority outcome. The
task-eval success rates are printed next to it and written into the GIF.

Both halves are the same ``DemoEpisode`` the live demo runs (same agents, same
planner settings, same task episode as ``eval.task``). The recorder re-runs the
episode on CPU and reports whether each outcome matches the stored eval outcome.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from demo.episode import CKPTS, DEFAULT_N, DemoEpisode, checkpoints_present, load_agents, missing_message

RULE = ("first test episode where the memory agent reached the key and the no-memory agent did not "
        "(the majority outcome for both)")


def pick_episode(results_path: str) -> tuple[int, int, dict]:
    with open(results_path) as f:
        ts = json.load(f)
    for e in ts["per_episode"]:
        if e["episodic_mem_on_success"] and not e["none_success"]:
            return int(e["seed"]), int(e["N"]), ts
    raise SystemExit(f"no episode in {results_path} matches the rule: {RULE}")


def rates(ts: dict) -> dict:
    p = ts["table"]["pooled"]
    return {k: (p[k]["success"], p[k]["n"]) for k in ("episodic_mem_on", "none", "episodic_mem_off", "random")}


def run_side(pygame, fonts, L, agents, decoders, seed, N, memory_on, return_steps):
    from demo import draw as D

    ep = DemoEpisode(agents, decoders, seed, N, memory_on=memory_on, return_steps=return_steps)
    header = "MEMORY ON" if memory_on else "MEMORY OFF"
    frames, phases = [], []
    while True:
        frames.append(D.side_surface(pygame, fonts, ep, L, header))
        phases.append(ep.phase)
        if ep.done:
            break
        ep.step()
    return ep, frames, phases


def write_gif(frames: list[np.ndarray], durations: list[int], out: str, colors: int = 128) -> None:
    from PIL import Image

    # One shared palette (from a few frames), no dithering: small, stable GIF.
    idx = np.linspace(0, len(frames) - 1, min(6, len(frames))).astype(int)
    sample = Image.fromarray(np.concatenate([frames[i] for i in idx], 0))
    pal = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=durations, loop=0, optimize=True, disposal=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None, help="override the rule (then --detour sets N)")
    ap.add_argument("--detour", type=int, default=DEFAULT_N)
    ap.add_argument("--out", default="assets/demo.gif")
    ap.add_argument("--results", default="results/task_success.json")
    ap.add_argument("--return-steps", type=int, default=None, help="default: the task eval's 40")
    ap.add_argument("--ckpt-on", default=CKPTS["on"])
    ap.add_argument("--ckpt-off", default=CKPTS["off"])
    ap.add_argument("--frames-dir", default=None, help="also save every composite frame as PNG here")
    args = ap.parse_args(argv)
    ckpts = {"on": args.ckpt_on, "off": args.ckpt_off}
    missing = checkpoints_present(ckpts)
    if missing:
        print(missing_message(missing))
        return 1

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from demo import draw as D
    from eval.task import RETURN_STEPS

    stored = None
    if args.seed is None:
        seed, N, ts = pick_episode(args.results)
        stored = next(e for e in ts["per_episode"] if e["seed"] == seed and e["N"] == N)
        how = f"rule: {RULE}"
    else:
        seed, N = args.seed, args.detour
        ts = json.load(open(args.results)) if os.path.exists(args.results) else None
        if ts:
            stored = next((e for e in ts["per_episode"] if e["seed"] == seed and e["N"] == N), None)
        how = "chosen by hand with --seed"
    r = rates(ts) if ts else None
    print(f"episode: seed {seed}, detour N={N} ({how})")
    if r:
        print("task-eval success over all test episodes: " +
              ", ".join(f"{k} {v:.2f} (n={n})" for k, (v, n) in r.items()))

    pygame.init()
    L = D.Layout(cell=14, view_scale=8, gap=8, title_h=20, font_title=18, font_status=17, font_badge=24,
                 font_small=15, short=True)
    fonts = D.make_fonts(pygame, L)
    agents, decoders = load_agents(ckpts)
    rs = args.return_steps or RETURN_STEPS
    ep_off, f_off, ph_off = run_side(pygame, fonts, L, agents, decoders, seed, N, False, rs)
    ep_on, f_on, ph_on = run_side(pygame, fonts, L, agents, decoders, seed, N, True, rs)
    for name, ep, key in (("memory OFF (none)", ep_off, "none_success"), ("memory ON", ep_on, "episodic_mem_on_success")):
        msg = f"  {name}: {'reached the key in ' + str(ep.k) + ' steps' if ep.success else 'did not reach the key'}"
        if stored is not None:
            msg += f"; stored eval outcome {'success' if stored[key] else 'failure'}" + \
                   ("" if bool(stored[key]) == bool(ep.success) else "  <-- DIFFERS from the eval run (CPU vs MPS numerics)")
        print(msg)

    # Compose: caption bar, OFF | ON, footer.
    side_w, side_h = f_off[0].get_width(), f_off[0].get_height()
    div = 10
    W = 2 * side_w + div
    cap = ["Same room, same random walk away from the key (pale blue trail). Then each agent must get back to it.",
           "Left: no memory, only its last 2 frames.  Right: memory of every place it has stood.",
           "Yellow box = flashlight window.  White square = the agent's own cell.  Trail: pale blue = random walk, "
           "green = with memory, orange = without.",
           "Memory panel: decoded from the latents the agent holds; floor in one colour for both rooms; "
           "dark = nothing held; gold box = where it thinks the key is."]
    foot = [f"Seed {seed}, detour N={N}: {how}.",
            (f"Over all {r['episodic_mem_on'][1]} test episodes: memory ON reached the key {r['episodic_mem_on'][0]:.0%}, "
             f"memory OFF {r['none'][0]:.0%}, random {r['random'][0]:.0%}. One GIF is one episode."
             if r else "")]
    line_h = 18
    top_h = len(cap) * line_h + 10
    bot_h = len(foot) * line_h + 8
    H = top_h + side_h + bot_h
    n = max(len(f_off), len(f_on))
    frames, durations = [], []
    for i in range(n):
        s = pygame.Surface((W, H))
        s.fill(D.BG)
        for j, t in enumerate(cap):
            s.blit(fonts["status" if j == 0 else "small"].render(t, True, D.FG if j == 0 else D.DIM), (8, 5 + j * line_h))
        s.blit(f_off[min(i, len(f_off) - 1)], (0, top_h))
        s.blit(f_on[min(i, len(f_on) - 1)], (side_w + div, top_h))
        pygame.draw.rect(s, (60, 60, 75), (side_w + div // 2 - 1, top_h, 2, side_h))
        for j, t in enumerate(foot):
            s.blit(fonts["small"].render(t, True, D.DIM), (8, top_h + side_h + 4 + j * line_h))
        frames.append(D.surface_to_array(pygame, s))
        ph = ph_off[min(i, len(ph_off) - 1)]
        durations.append(110 if ph == "detour" else 220)
    durations[-1] = 3000
    if args.frames_dir:
        from PIL import Image
        os.makedirs(args.frames_dir, exist_ok=True)
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(args.frames_dir, f"frame_{i:03d}.png"))
    write_gif(frames, durations, args.out)
    pygame.quit()
    size = os.path.getsize(args.out)
    print(f"wrote {args.out}: {len(frames)} frames, {W}x{H}, {size / 1e6:.2f} MB, "
          f"{sum(durations) / 1000:.1f} s per loop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
