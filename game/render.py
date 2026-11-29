"""Shared colour palette and drawing for Dark Room.

Everything here is pure numpy so the env, the keyboard player, the demo and the
GIF recorder all draw the world the same way.

Conventions
-----------
* Grids are indexed ``grid[y, x]``; positions are ``(x, y)`` tuples.
* Images are ``H x W x 3`` uint8, row 0 at the top.
* The *base map* is the world with no overlays (no agent marker, no flashlight
  outline). The agent's view is an exact crop of the base map (padded with black
  outside the grid), so the two can never disagree.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Geometry constants
# --------------------------------------------------------------------------- #
CELL_PX = 4          # pixels per cell in the agent's view (and default map scale)
VIEW_CELLS = 5       # flashlight window is VIEW_CELLS x VIEW_CELLS cells
VIEW_RADIUS = VIEW_CELLS // 2

# --------------------------------------------------------------------------- #
# Cell codes (values stored in the env's ``cells`` array)
# --------------------------------------------------------------------------- #
WALL = 1
FLOOR = 2
RUG_A = 3
RUG_B = 4
RUG_C = 5
KEY = 6
RUG_CODES = (RUG_A, RUG_B, RUG_C)

# Room ids (values stored in the env's ``rooms`` array)
ROOM_NONE = -1       # wall cells
ROOM_LEFT = 0
ROOM_RIGHT = 1
ROOM_DOOR = 2        # the single doorway cell in the dividing wall

# --------------------------------------------------------------------------- #
# Palette (RGB)
# --------------------------------------------------------------------------- #
OUTSIDE_RGB = np.array([0, 0, 0], np.uint8)          # beyond the grid edge
WALL_RGB = np.array([128, 128, 136], np.uint8)
ROOM_TINT = {                                         # floor base tint per room
    ROOM_LEFT: np.array([36, 26, 70], np.int16),     # dusky violet
    ROOM_RIGHT: np.array([22, 54, 34], np.int16),    # dark moss
    ROOM_DOOR: np.array([58, 44, 36], np.int16),     # warm threshold
}
RUG_RGB = {
    RUG_A: np.array([178, 40, 56], np.uint8),        # crimson
    RUG_B: np.array([44, 96, 214], np.uint8),        # cobalt
    RUG_C: np.array([30, 176, 150], np.uint8),       # teal
}
KEY_RGB = np.array([246, 204, 28], np.uint8)          # gold
AGENT_RGB = np.array([255, 255, 255], np.uint8)
# M6 stretch (only drawn when DarkRoom(moving_light=True)): the moving light and the
# rail it slides along (a 2-px band through each track cell, so the track's ends,
# where the light turns round, are visible).
LIGHT_RGB = np.array([255, 64, 224], np.uint8)        # magenta
RAIL_RGB = np.array([100, 100, 118], np.uint8)
FLASHLIGHT_RGB = np.array([255, 236, 140], np.uint8)

# Faint fixed floor gradient (DECISIONS D3): +x adds red, +y adds green, the same
# function of global position in every episode.
GRADIENT_AMP = 28


def floor_gradient(grid_h: int, grid_w: int, cell_px: int = CELL_PX) -> np.ndarray:
    """Per-pixel additive floor gradient for the whole grid, ``(H*px, W*px, 3)`` int16.

    Depends only on the grid size and pixel scale, never on the episode.
    """
    h, w = grid_h * cell_px, grid_w * cell_px
    gx = (np.arange(w) + 0.5) / w                     # 0..1 left -> right
    gy = (np.arange(h) + 0.5) / h                     # 0..1 top -> bottom
    grad = np.zeros((h, w, 3), np.int16)
    grad[:, :, 0] = np.round(GRADIENT_AMP * gx)[None, :]
    grad[:, :, 1] = np.round(GRADIENT_AMP * gy)[:, None]
    return grad


def _key_mask(cell_px: int) -> np.ndarray:
    """Diamond-shaped mask inside one cell (corners show the floor underneath)."""
    c = (cell_px - 1) / 2.0
    i = np.arange(cell_px)
    d = np.abs(i[:, None] - c) + np.abs(i[None, :] - c)
    return d <= cell_px / 2.0


def render_base_map(cells: np.ndarray, rooms: np.ndarray, cell_px: int = CELL_PX) -> np.ndarray:
    """Draw the full grid with no overlays.

    Args:
        cells: ``(H, W)`` int array of cell codes (WALL, FLOOR, RUG_*, KEY).
        rooms: ``(H, W)`` int array of room ids (used for the floor tint).
        cell_px: pixels per cell.
    Returns:
        ``(H*cell_px, W*cell_px, 3)`` uint8 image.
    """
    gh, gw = cells.shape
    grad = floor_gradient(gh, gw, cell_px)

    # Floor everywhere first (tint per room + gradient), then paint the rest.
    tint = np.zeros((gh, gw, 3), np.int16)
    for rid, rgb in ROOM_TINT.items():
        tint[rooms == rid] = rgb
    img = np.repeat(np.repeat(tint, cell_px, axis=0), cell_px, axis=1) + grad
    img = np.clip(img, 0, 255).astype(np.uint8)

    def cell_slice(y, x):
        return img[y * cell_px:(y + 1) * cell_px, x * cell_px:(x + 1) * cell_px]

    key_mask = _key_mask(cell_px)
    for y in range(gh):
        for x in range(gw):
            code = cells[y, x]
            if code == WALL:
                cell_slice(y, x)[:] = WALL_RGB
            elif code in RUG_RGB:
                cell_slice(y, x)[:] = RUG_RGB[code]
            elif code == KEY:
                cell_slice(y, x)[key_mask] = KEY_RGB
    return img


def draw_rail(img: np.ndarray, track: list[tuple[int, int]], horizontal: bool, cell_px: int = CELL_PX) -> np.ndarray:
    """Paint the light's rail (a band through the middle of each track cell) onto a map, in place."""
    b0 = max(0, cell_px // 2 - max(1, cell_px // 4))
    b1 = min(cell_px, cell_px // 2 + max(1, cell_px // 4))
    for x, y in track:
        c = img[y * cell_px:(y + 1) * cell_px, x * cell_px:(x + 1) * cell_px]
        if horizontal:
            c[b0:b1, :] = RAIL_RGB
        else:
            c[:, b0:b1] = RAIL_RGB
    return img


def draw_light(img: np.ndarray, cell: tuple[int, int], cell_px: int = CELL_PX, origin=(0, 0)) -> np.ndarray:
    """Fill grid cell ``cell`` with the light colour, in place. ``origin`` = grid cell drawn at pixel (0, 0)
    (a view crop centred on the agent at (ax, ay) has origin (ax - r, ay - r)). Cells off the image are skipped."""
    x, y = cell[0] - origin[0], cell[1] - origin[1]
    h, w = img.shape[:2]
    if 0 <= x * cell_px < w and 0 <= y * cell_px < h:
        img[y * cell_px:(y + 1) * cell_px, x * cell_px:(x + 1) * cell_px] = LIGHT_RGB
    return img


def pad_map(base_map: np.ndarray, cell_px: int = CELL_PX, radius: int = VIEW_RADIUS) -> np.ndarray:
    """Pad the base map with ``radius`` cells of black so any view is a plain slice."""
    p = radius * cell_px
    return np.pad(base_map, ((p, p), (p, p), (0, 0)), constant_values=0)


def crop_view(padded_map: np.ndarray, pos: tuple[int, int], cell_px: int = CELL_PX,
              view_cells: int = VIEW_CELLS) -> np.ndarray:
    """Agent's flashlight view centred on ``pos`` from a map padded by :func:`pad_map`.

    Returns a fresh ``(view_cells*cell_px, view_cells*cell_px, 3)`` uint8 array.
    """
    x, y = pos
    s = view_cells * cell_px
    # In padded coordinates, cell (x - radius) starts at pixel x * cell_px.
    return padded_map[y * cell_px:y * cell_px + s, x * cell_px:x * cell_px + s].copy()


def draw_overlays(base_map: np.ndarray, agent_pos: tuple[int, int], cell_px: int,
                  view_cells: int = VIEW_CELLS) -> np.ndarray:
    """Audience-only overlays: the agent marker and the outline of its flashlight window."""
    img = base_map.copy()
    h, w = img.shape[:2]
    x, y = agent_pos
    r = view_cells // 2

    # Agent: filled disc inside its cell.
    c = (cell_px - 1) / 2.0
    i = np.arange(cell_px)
    disc = (i[:, None] - c) ** 2 + (i[None, :] - c) ** 2 <= (0.38 * cell_px) ** 2 + 0.5
    img[y * cell_px:(y + 1) * cell_px, x * cell_px:(x + 1) * cell_px][disc] = AGENT_RGB

    # Flashlight outline: rectangle around the view window, clipped to the image.
    t = max(1, cell_px // 8)
    x0, y0 = (x - r) * cell_px, (y - r) * cell_px
    x1, y1 = (x + r + 1) * cell_px, (y + r + 1) * cell_px
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if y0 >= 0:
        img[y0:y0 + t, cx0:cx1] = FLASHLIGHT_RGB
    if y1 <= h:
        img[y1 - t:y1, cx0:cx1] = FLASHLIGHT_RGB
    if x0 >= 0:
        img[cy0:cy1, x0:x0 + t] = FLASHLIGHT_RGB
    if x1 <= w:
        img[cy0:cy1, x1 - t:x1] = FLASHLIGHT_RGB
    return img


def upscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbour upscale for display (keeps pixels crisp)."""
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)
