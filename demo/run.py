"""Watch the agent live: real room | what it sees | what it remembers.

    python -m demo.run [--seed N] [--detour 20]
    python -m demo.run --headless-smoke 150      # no screen: run, toggle, reset, save a PNG

Each episode is the task episode of ``eval/task.py``: the agent starts with the
key in view, a random walk (not the agent) carries it away, then the agent plans
its way back. Seeds start at the task eval's test block and go up by one.

Keys: M switches between the memory agent and the no-memory agent (both have
watched every step of this episode; nothing is copied between them), R starts
the next seed, space pauses, Esc quits.
"""

from __future__ import annotations

import argparse
import os
import sys

from demo.episode import (CKPTS, DEFAULT_N, TEST_SEED0, DemoEpisode, checkpoints_present, load_agents, missing_message)

STEPS_PER_SECOND = 8
END_HOLD_TICKS = 20          # pause on the outcome before the next seed (2.5 s at 8 steps/s)


def compose(pygame, fonts, ep, L, paused: bool = False):
    from demo import draw as D

    side = D.side_surface(pygame, fonts, ep, L)
    lines = [
        ("M: switch between the memory agent and the no-memory agent. Both have watched every step "
         "so far; nothing is copied between them.", D.DIM),
        (f"seed {ep.seed}   detour >= {ep.N} steps   R: next seed   space: pause   Esc: quit"
         + ("   [PAUSED]" if paused else ""), D.DIM),
        ("Real room: yellow box = the flashlight window; white dot = the agent.  What it sees: white square = "
         "its own cell.", D.DIM),
        ("Trail: pale blue = the random walk (not the agent's choice);  green = steps with memory;  "
         "orange = steps without.", D.DIM),
        ("Memory panel: decoded from the latents it holds; floor in one colour for both rooms; dark = nothing "
         "held;", D.DIM),
        ("gold box = where it thinks the key is;  white dots = the path it just imagined.", D.DIM),
    ]
    h = side.get_height() + len(lines) * 22 + 10
    surf = pygame.Surface((side.get_width(), h))
    surf.fill(D.BG)
    surf.blit(side, (0, 0))
    for i, (t, col) in enumerate(lines):
        surf.blit(fonts["small"].render(t, True, col), (L.gap, side.get_height() + i * 22))
    return surf


class Runner:
    def __init__(self, agents, decoders, seed: int, N: int):
        self.agents, self.decoders = agents, decoders
        self.seed, self.N = seed, N
        self.memory_on = True
        self.new_episode(seed)

    def new_episode(self, seed: int) -> None:
        self.seed = seed
        self.ep = DemoEpisode(self.agents, self.decoders, seed, self.N, memory_on=self.memory_on)
        self.hold = 0

    def toggle(self) -> None:
        self.ep.toggle()
        self.memory_on = self.ep.memory_on

    def next_seed(self) -> None:
        self.new_episode(self.seed + 1)

    def tick(self) -> None:
        if self.ep.done:
            self.hold += 1
            if self.hold >= END_HOLD_TICKS:
                self.next_seed()
        else:
            self.ep.step()


def headless_smoke(n: int, seed: int, N: int, out: str, ckpts: dict = CKPTS) -> int:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from demo import draw as D

    pygame.init()
    L = D.Layout()
    fonts = D.make_fonts(pygame, L)
    agents, decoders = load_agents(ckpts)
    run = Runner(agents, decoders, seed, N)
    events = {n // 4: "reset", n // 2: "toggle", (3 * n) // 4: "toggle"}
    log = []
    keep = None          # newest frame in the return phase with memory ON (the most informative one)
    for i in range(n):
        if i in events:
            (run.next_seed if events[i] == "reset" else run.toggle)()
            log.append(f"step {i}: {events[i]} -> seed {run.seed}, memory {'ON' if run.memory_on else 'OFF'}")
        run.tick()
        surf = compose(pygame, fonts, run.ep, L)          # draw every step, as the live loop does
        if run.ep.phase == "return" and run.memory_on:
            keep = (surf, i, run.seed)
    if keep is None:
        keep = (surf, n - 1, run.seed)
    surf = keep[0]
    log.append(f"saved frame: tick {keep[1]}, seed {keep[2]} (newest return-phase frame with memory ON, else the last)")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pygame.image.save(surf, out)
    pygame.quit()
    ps = agents["on"].plan_seconds + agents["off"].plan_seconds
    ms = 1000 * sum(ps) / max(1, len(ps))
    print("\n".join(log))
    print(f"headless smoke: {n} ticks; final seed {run.seed}, phase {run.ep.phase}, memory "
          f"{'ON' if run.memory_on else 'OFF'}; {len(ps)} planning calls, mean {ms:.1f} ms; saved {out} "
          f"({surf.get_width()}x{surf.get_height()})")
    return 0


def live(seed: int, N: int, ckpts: dict = CKPTS) -> int:
    import pygame

    from demo import draw as D

    pygame.init()
    pygame.display.set_caption("Dark Room: a world model that remembers")
    L = D.Layout()
    fonts = D.make_fonts(pygame, L)
    agents, decoders = load_agents(ckpts)
    run = Runner(agents, decoders, seed, N)
    surf = compose(pygame, fonts, run.ep, L)
    screen = pygame.display.set_mode(surf.get_size())
    clock = pygame.time.Clock()
    paused = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_m:
                    run.toggle()
                elif event.key == pygame.K_r:
                    run.next_seed()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
        if not paused:
            run.tick()
        screen.blit(compose(pygame, fonts, run.ep, L, paused), (0, 0))
        pygame.display.flip()
        clock.tick(STEPS_PER_SECOND)
    pygame.quit()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=TEST_SEED0, help="first seed (default: the task eval's test block)")
    p.add_argument("--detour", type=int, default=DEFAULT_N, help="minimum detour length N (task eval uses 10/20/40)")
    p.add_argument("--headless-smoke", type=int, metavar="N", default=None,
                   help="run N steps without a display (with a reset and toggles), save scratch/demo_smoke.png")
    p.add_argument("--out", default="scratch/demo_smoke.png")
    p.add_argument("--ckpt-on", default=CKPTS["on"], help="memory model (its heads/belief files are found next to it)")
    p.add_argument("--ckpt-off", default=CKPTS["off"], help="no-memory model")
    args = p.parse_args(argv)
    ckpts = {"on": args.ckpt_on, "off": args.ckpt_off}
    missing = checkpoints_present(ckpts)
    if missing:
        print(missing_message(missing))
        return 0 if args.headless_smoke is None else 1
    if args.headless_smoke is not None:
        return headless_smoke(args.headless_smoke, args.seed, args.detour, args.out, ckpts)
    return live(args.seed, args.detour, ckpts)


if __name__ == "__main__":
    sys.exit(main())
