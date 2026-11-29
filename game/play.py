"""Play Dark Room with the keyboard.

    python -m game.play [--seed N]
    python -m game.play --headless-smoke 200     # no screen: random steps, save a PNG

Left panel: the true map (audience only; white dot = agent, yellow box = flashlight).
Right panel: what the agent sees (its 20x20 flashlight view, enlarged).
Arrows / WASD move, space stays, R new seed, Esc quits.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from game import render as R
from game.dark_room import DOWN, LEFT, RIGHT, STAY, UP, DarkRoom

MAP_CELL_PX = 20          # true map: 12 cells * 20 px = 240 px
VIEW_SCALE = 12           # agent view: 20 px * 12 = 240 px
GAP = 16
TEXT_H = 64
BG = (12, 12, 16)
FG = (220, 220, 220)


def info_lines(env: DarkRoom, info: dict, seed: int, done_msg: str = "") -> list[str]:
    ssk = info["steps_since_key_seen"]
    return [
        f"seed {seed}  t={info['t']}  pos={info['agent_pos']}  room={info['room_id']}  "
        f"key={info['key_pos']}",
        f"key_visible={info['key_visible']}  steps_since_key_seen={ssk}  "
        f"has_key={info['has_key']}  {done_msg}",
    ]


def compose(pygame, font, env: DarkRoom, info: dict, seed: int, done_msg: str = ""):
    """Build the full window surface: true map | agent view, info text below."""
    true_img = env.true_map(cell_px=MAP_CELL_PX)
    view_img = R.upscale(env.observation(), VIEW_SCALE)
    # Human-only hint: thin outline on the centre cell (the agent's own cell). It is
    # not part of the observation the brain receives.
    c0 = env.view_radius * env.cell_px * VIEW_SCALE
    c1 = c0 + env.cell_px * VIEW_SCALE
    view_img = view_img.copy()
    view_img[c0:c0 + 2, c0:c1] = R.AGENT_RGB
    view_img[c1 - 2:c1, c0:c1] = R.AGENT_RGB
    view_img[c0:c1, c0:c0 + 2] = R.AGENT_RGB
    view_img[c0:c1, c1 - 2:c1] = R.AGENT_RGB

    h = max(true_img.shape[0], view_img.shape[0])
    w = true_img.shape[1] + GAP + view_img.shape[1]
    surf = pygame.Surface((w + 2 * GAP, h + 2 * GAP + TEXT_H))
    surf.fill(BG)
    # pygame surfarray expects (W, H, 3).
    surf.blit(pygame.surfarray.make_surface(np.ascontiguousarray(true_img.transpose(1, 0, 2))), (GAP, GAP))
    surf.blit(pygame.surfarray.make_surface(np.ascontiguousarray(view_img.transpose(1, 0, 2))),
              (GAP + true_img.shape[1] + GAP, GAP))
    for k, line in enumerate(info_lines(env, info, seed, done_msg)):
        surf.blit(font.render(line, True, FG), (GAP, h + GAP + 8 + 20 * k))
    return surf


def headless_smoke(n_steps: int, seed: int, out_path: str) -> int:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    font = pygame.font.Font(None, 20)
    env = DarkRoom(seed=seed)
    obs, info = env.reset()
    rng = np.random.default_rng(seed)
    resets = 0
    for _ in range(n_steps):
        obs, r, term, trunc, info = env.step(int(rng.integers(0, env.n_actions)))
        assert obs.shape == env.obs_shape and obs.dtype == np.uint8
        if term or trunc:
            resets += 1
            obs, info = env.reset()
    surf = compose(pygame, font, env, info, seed, "(headless smoke)")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    pygame.image.save(surf, out_path)
    pygame.quit()
    print(f"headless smoke: {n_steps} random steps, {resets} episode resets, "
          f"final info={info}; saved {out_path}")
    return 0


KEYMAP_NAMES = {
    "K_UP": UP, "K_w": UP, "K_DOWN": DOWN, "K_s": DOWN,
    "K_LEFT": LEFT, "K_a": LEFT, "K_RIGHT": RIGHT, "K_d": RIGHT, "K_SPACE": STAY,
}


def play(seed: int) -> int:
    import pygame

    pygame.init()
    pygame.display.set_caption("Dark Room")
    font = pygame.font.Font(None, 20)
    keymap = {getattr(pygame, name): a for name, a in KEYMAP_NAMES.items()}

    env = DarkRoom(seed=seed)
    obs, info = env.reset(seed=seed)
    done_msg = ""
    surf = compose(pygame, font, env, info, seed)
    screen = pygame.display.set_mode(surf.get_size())
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    seed += 1
                    obs, info = env.reset(seed=seed)
                    done_msg = ""
                elif event.key in keymap:
                    if done_msg:                      # episode over: any move restarts it
                        obs, info = env.reset(seed=seed)
                        done_msg = ""
                    else:
                        obs, r, term, trunc, info = env.step(keymap[event.key])
                        if term:
                            done_msg = "GOT THE KEY! (move to replay, R for new seed)"
                        elif trunc:
                            done_msg = "out of time (move to replay, R for new seed)"
        screen.blit(compose(pygame, font, env, info, seed, done_msg), (0, 0))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--headless-smoke", type=int, metavar="N", default=None,
                   help="run N random steps without a display and save scratch/play_smoke.png")
    p.add_argument("--out", default="scratch/play_smoke.png", help="output path for --headless-smoke")
    args = p.parse_args(argv)
    if args.headless_smoke is not None:
        return headless_smoke(args.headless_smoke, args.seed, args.out)
    return play(args.seed)


if __name__ == "__main__":
    sys.exit(main())
