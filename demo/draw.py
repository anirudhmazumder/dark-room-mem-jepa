"""Drawing for the live demo and the GIF recorder (pygame surfaces).

Panels for one agent ("a side"): the real room (audience only), what the agent
sees, what the agent remembers. The belief panel is drawn only from
``DemoEpisode.belief()``, i.e. from latents the agent in control holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from brain.belief import (CELL_FLOOR, CELL_KEY, CELL_RUG_A, CELL_RUG_B, CELL_RUG_C, CELL_WALL, UNKNOWN)
from game import render as R

BG = (14, 14, 20)
FG = (230, 230, 235)
DIM = (150, 150, 165)
ON_RGB = (60, 200, 110)
OFF_RGB = (235, 120, 40)
DETOUR_RGB = (150, 165, 215)
UNKNOWN_RGB = (24, 24, 32)
UNKNOWN_GRID = (36, 36, 48)
BELIEF_FLOOR_RGB = (78, 70, 104)
PLAN_RGB = (255, 255, 255)

CLASS_RGB = {CELL_FLOOR: BELIEF_FLOOR_RGB, CELL_WALL: tuple(int(v) for v in R.WALL_RGB),
             CELL_RUG_A: tuple(int(v) for v in R.RUG_RGB[R.RUG_A]),
             CELL_RUG_B: tuple(int(v) for v in R.RUG_RGB[R.RUG_B]),
             CELL_RUG_C: tuple(int(v) for v in R.RUG_RGB[R.RUG_C])}


@dataclass
class Layout:
    cell: int = 24             # px per grid cell on the map and belief panels
    view_scale: int = 14       # agent view (20 px) upscale
    gap: int = 14
    title_h: int = 26
    font_title: int = 22
    font_status: int = 22
    font_badge: int = 30
    font_small: int = 18
    short: bool = False        # short panel titles (small GIF panels)

    @property
    def panel(self) -> int:
        return max(12 * self.cell, 20 * self.view_scale)


def make_fonts(pygame, L: Layout) -> dict:
    return {k: pygame.font.Font(None, getattr(L, f"font_{k}")) for k in ("title", "status", "badge", "small")}


def _np_surface(pygame, img: np.ndarray):
    return pygame.surfarray.make_surface(np.ascontiguousarray(img.transpose(1, 0, 2)))


def surface_to_array(pygame, surf) -> np.ndarray:
    return np.ascontiguousarray(pygame.surfarray.array3d(surf).transpose(1, 0, 2))


def _centre(cell: int, p) -> tuple[int, int]:
    return (int(p[0]) * cell + cell // 2, int(p[1]) * cell + cell // 2)


def true_panel(pygame, ep, L: Layout):
    img = ep.env.true_map(cell_px=L.cell)
    s = _np_surface(pygame, img)
    c = L.cell
    # Trail: the detour (exploration policy) in pale blue, each return step in the colour
    # of the agent that chose it.
    w = max(2, c // 8)
    for i in range(1, len(ep.poses)):
        who = ep.actor[i]
        col = DETOUR_RGB if who == "detour" else (ON_RGB if who == "on" else OFF_RGB)
        a, b = _centre(c, ep.poses[i - 1]), _centre(c, ep.poses[i])
        if a != b:
            pygame.draw.line(s, col, a, b, w if who == "detour" else w + 2)
    # Re-draw the agent on top of the trail.
    pygame.draw.circle(s, (255, 255, 255), _centre(c, ep.poses[-1]), int(0.36 * c))
    return s


def view_panel(pygame, ep, L: Layout):
    img = R.upscale(ep.obs, L.view_scale).copy()
    k = L.view_scale
    c0 = 2 * 4 * k
    c1 = c0 + 4 * k
    t = 2
    img[c0:c0 + t, c0:c1] = 255
    img[c1 - t:c1, c0:c1] = 255
    img[c0:c1, c0:c0 + t] = 255
    img[c0:c1, c1 - t:c1] = 255
    return _np_surface(pygame, img)


def belief_panel(pygame, ep, belief: dict, L: Layout):
    c = L.cell
    G = belief["grid"].shape[0]
    s = pygame.Surface((G * c, G * c))
    s.fill(UNKNOWN_RGB)
    km = R._key_mask(c)
    key_img = np.zeros((c, c, 3), np.uint8)
    key_img[:] = BELIEF_FLOOR_RGB
    key_img[km] = R.KEY_RGB
    key_surf = _np_surface(pygame, key_img)
    for y in range(G):
        for x in range(G):
            v = int(belief["grid"][y, x])
            rect = (x * c, y * c, c, c)
            if v == UNKNOWN:
                pygame.draw.rect(s, UNKNOWN_GRID, rect, 1)
            elif v == CELL_KEY:
                s.blit(key_surf, (x * c, y * c))
            else:
                pygame.draw.rect(s, CLASS_RGB.get(v, BELIEF_FLOOR_RGB), rect)
    # The plan the agent just imagined (dead-reckoned poses), dotted.
    if ep.plan_poses is not None and ep.phase == "return":
        pts = [_centre(c, p) for p in ep.plan_poses if 0 <= p[0] < G and 0 <= p[1] < G]
        for p in pts[1:]:
            pygame.draw.circle(s, PLAN_RGB, p, max(2, c // 7))
    if belief["key"] is not None:
        kx, ky = belief["key"]
        pygame.draw.rect(s, tuple(int(v) for v in R.KEY_RGB), (kx * c - 3, ky * c - 3, c + 6, c + 6), 3)
    pygame.draw.circle(s, (255, 255, 255), _centre(c, ep.poses[-1]), int(0.36 * c))
    return s


def phase_text(ep) -> str:
    if ep.phase == "detour":
        return f"Phase 1/2: a random walk carries it away ({ep.j}/{len(ep.sit.actions)})"
    if ep.phase == "return":
        return f"Phase 2/2: the agent plans its way back (step {ep.k}/{ep.return_steps})" + control_suffix(ep)
    out = (f"GOT THE KEY in {ep.k} steps" if ep.success else
           f"Did not find the key in {ep.return_steps} steps")
    return out + control_suffix(ep)


AGENT_NAME = {"on": "memory agent", "off": "no-memory agent"}


def control_suffix(ep) -> str:
    """Who acted in the return phase, when control switched (``M`` pressed mid-return)."""
    acts = ep.actor[len(ep.actor) - ep.k:] if ep.k else []
    if len(set(acts)) <= 1:
        return f" ({AGENT_NAME[acts[0]]})" if acts and acts[0] != ep.who else ""
    segs, start = [], 0
    for i in range(1, len(acts) + 1):
        if i == len(acts) or acts[i] != acts[start]:
            segs.append(f"{AGENT_NAME[acts[start]]} steps {start + 1}-{i}" if i - start > 1
                        else f"{AGENT_NAME[acts[start]]} step {i}")
            start = i
    return " (" + ", ".join(segs) + ")"


def badge(pygame, fonts, memory_on: bool, text: str | None = None):
    col = ON_RGB if memory_on else OFF_RGB
    t = fonts["badge"].render(text or ("MEMORY ON" if memory_on else "MEMORY OFF"), True, (10, 10, 10))
    s = pygame.Surface((t.get_width() + 20, t.get_height() + 10))
    s.fill(col)
    s.blit(t, (10, 5))
    return s


def side_surface(pygame, fonts, ep, L: Layout, header: str | None = None):
    """Three titled panels for the agent in control, with a header badge and a status line."""
    belief = ep.belief()
    P = L.panel
    W = 3 * P + 4 * L.gap
    head = badge(pygame, fonts, ep.memory_on, header)
    top = head.get_height() + 10
    H = top + L.title_h + P + 2 * L.gap + 30
    s = pygame.Surface((W, H))
    s.fill(BG)
    s.blit(head, (L.gap, 4))
    sub = ("episodic model: reads its memory" if ep.memory_on else "no-memory model: only its last 2 frames")
    s.blit(fonts["small"].render(sub, True, DIM), (L.gap + head.get_width() + 12, 4 + head.get_height() // 2 - 6))
    n_held = belief["n_held"]
    if L.short:
        titles = ["The real room", "What it sees", "What it remembers"]
    else:
        titles = ["The real room (only you see this)", "What the agent sees", "What it remembers"]
    panels = [true_panel(pygame, ep, L), view_panel(pygame, ep, L), belief_panel(pygame, ep, belief, L)]
    for i, (t, p) in enumerate(zip(titles, panels)):
        x = L.gap + i * (P + L.gap)
        s.blit(fonts["title"].render(t, True, FG), (x, top))
        s.blit(p, (x + (P - p.get_width()) // 2, top + L.title_h + (P - p.get_height()) // 2))
    y = top + L.title_h + P + L.gap
    col = FG if not ep.done else (ON_RGB if ep.success else OFF_RGB)
    s.blit(fonts["status"].render(phase_text(ep), True, col), (L.gap, y))
    held = fonts["small"].render(f"{n_held} view{'s' if n_held != 1 else ''} held", True, DIM)
    s.blit(held, (W - L.gap - held.get_width(), y + 2))
    return s
