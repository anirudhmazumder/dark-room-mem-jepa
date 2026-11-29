"""Dark Room: a small partially-observed grid world (pure numpy, deterministic per seed).

The agent sees only a 5x5-cell "flashlight" window around itself, rendered at
4 px per cell to a 20x20x3 uint8 image. A vertical wall with one doorway splits
the 12x12 grid into two rooms. Each episode places a key and 6-10 coloured rugs
at random; stepping onto the key picks it up and ends the episode.

API (gym-style)::

    env = DarkRoom(seed=3)
    obs, info = env.reset()                    # or env.reset(seed=7)
    obs, reward, terminated, truncated, info = env.step(action)
    img = env.true_map()                        # full-grid RGB, audience only

Actions: 0 up, 1 down, 2 left, 3 right, 4 stay. Up decreases y.
Positions are (x, y); arrays are indexed [y, x].
"""

from __future__ import annotations

import numpy as np

from game import render as R

UP, DOWN, LEFT, RIGHT, STAY = 0, 1, 2, 3, 4
N_ACTIONS = 5
ACTION_NAMES = ("up", "down", "left", "right", "stay")
ACTION_DELTAS = np.array([(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)], dtype=np.int64)


class DarkRoom:
    """Two-room grid world with a key, rugs and a flashlight-sized view.

    Args:
        seed: seed for the episode generator. ``reset()`` without a seed draws the
            next episode from this generator, so a fixed seed gives a fixed
            sequence of episodes.
        grid_size: side of the square grid including the outer wall ring.
        cell_px: pixels per cell in the observation.
        view_cells: side of the flashlight window in cells (odd).
        n_rugs: inclusive (min, max) number of rug cells per episode.
        wall_col_range: inclusive range of x for the dividing wall. The default
            keeps both rooms at least 3 cells wide.
        max_steps: episode is truncated after this many steps.
        spawn_near_key: if True the agent starts on a floor cell (not the key)
            from which the key is inside its view.
        pickup_enabled: if False, stepping onto the key does nothing (the key
            stays in the world and the episode does not terminate). Used for
            data collection so trajectories keep going past the key.
        moving_light: M6 stretch, off by default. Adds one "light": a magenta
            cell sliding back and forth along a straight track of
            ``light_track_len`` plain floor cells inside one room (a per-seed row
            or column segment, drawn as a rail so its ends are visible), one cell
            every ``light_period`` steps, turning round at the track ends. It
            does not block the agent and is visible only inside the flashlight
            window. It is placed with draws made *after* everything else, so the
            walls, rugs, key and start are the same as without it. With the flag
            off nothing changes (observations, info, RNG use).
        light_track_len: track length in cells (>= 5).
        light_period: the light moves one cell every ``light_period`` steps.
            Default 1 (one cell per step), not the 2 first planned: the
            predictor sees 2 frames, and with a move every 2nd step half of all
            frame pairs show the light standing still, so its direction would be
            unknowable exactly on the steps where it is about to move.
    """

    def __init__(
        self,
        seed: int | None = 0,
        *,
        grid_size: int = 12,
        cell_px: int = R.CELL_PX,
        view_cells: int = R.VIEW_CELLS,
        n_rugs: tuple[int, int] = (6, 10),
        wall_col_range: tuple[int, int] | None = None,
        max_steps: int = 200,
        spawn_near_key: bool = False,
        pickup_enabled: bool = True,
        moving_light: bool = False,
        light_track_len: int = 5,
        light_period: int = 1,
    ):
        if view_cells % 2 != 1:
            raise ValueError("view_cells must be odd")
        if grid_size < 8:
            raise ValueError("grid_size must be at least 8")
        self.grid_size = grid_size
        self.cell_px = cell_px
        self.view_cells = view_cells
        self.view_radius = view_cells // 2
        self.n_rugs = n_rugs
        if wall_col_range is None:
            # Interior x runs 1..grid_size-2. Both rooms at least 3 cells wide.
            wall_col_range = (4, grid_size - 5)
        self.wall_col_range = wall_col_range
        self.max_steps = max_steps
        self.spawn_near_key = spawn_near_key
        self.pickup_enabled = pickup_enabled
        self.moving_light = bool(moving_light)
        if light_track_len < 2 or light_period < 1:
            raise ValueError("light_track_len must be >= 2 and light_period >= 1")
        self.light_track_len = int(light_track_len)
        self.light_period = int(light_period)

        self.n_actions = N_ACTIONS
        self.obs_shape = (view_cells * cell_px, view_cells * cell_px, 3)

        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._needs_reset = True

    # ------------------------------------------------------------------ #
    # Episode generation
    # ------------------------------------------------------------------ #
    def _generate(self, rng: np.random.Generator) -> None:
        g = self.grid_size
        cells = np.full((g, g), R.FLOOR, dtype=np.int8)
        cells[0, :] = cells[-1, :] = cells[:, 0] = cells[:, -1] = R.WALL

        wall_col = int(rng.integers(self.wall_col_range[0], self.wall_col_range[1] + 1))
        door_row = int(rng.integers(1, g - 1))
        cells[:, wall_col] = R.WALL
        cells[door_row, wall_col] = R.FLOOR

        rooms = np.full((g, g), R.ROOM_NONE, dtype=np.int8)
        rooms[1:-1, 1:wall_col] = R.ROOM_LEFT
        rooms[1:-1, wall_col + 1:-1] = R.ROOM_RIGHT
        rooms[door_row, wall_col] = R.ROOM_DOOR

        # Candidate cells for rugs and the key: room floor, never the doorway.
        ys, xs = np.nonzero((cells == R.FLOOR) & (rooms != R.ROOM_DOOR))
        floor_cells = np.stack([xs, ys], axis=1)           # (N, 2) as (x, y)
        n_rugs = int(rng.integers(self.n_rugs[0], self.n_rugs[1] + 1))
        picks = rng.choice(len(floor_cells), size=n_rugs + 1, replace=False)
        kx, ky = floor_cells[picks[0]]
        for idx in picks[1:]:
            x, y = floor_cells[idx]
            cells[y, x] = R.RUG_CODES[int(rng.integers(0, len(R.RUG_CODES)))]
        cells[ky, kx] = R.KEY

        self.cells = cells
        self.rooms = rooms
        self.wall_col = wall_col
        self.door_row = door_row
        self.key_pos = (int(kx), int(ky))

        # Agent start: any walkable cell (rugs and doorway included) except the key.
        walk_ys, walk_xs = np.nonzero(self.walkable() & (cells != R.KEY))
        starts = np.stack([walk_xs, walk_ys], axis=1)
        if self.spawn_near_key:
            r = self.view_radius
            near = (np.abs(starts[:, 0] - kx) <= r) & (np.abs(starts[:, 1] - ky) <= r)
            starts = starts[near]
        sx, sy = starts[int(rng.integers(0, len(starts)))]
        self.agent_pos = (int(sx), int(sy))
        if self.moving_light:
            self._place_light(rng)

    def _place_light(self, rng: np.random.Generator) -> None:
        """M6: pick the light's track and its starting cell and direction (draws come
        after all base-game draws, so the base layout is unchanged)."""
        n = self.light_track_len
        cells, rooms = self.cells, self.rooms
        in_room = (rooms == R.ROOM_LEFT) | (rooms == R.ROOM_RIGHT)

        def segments(ok):
            segs = []
            g = self.grid_size
            for y in range(g):
                for x in range(g - n + 1):
                    if ok[y, x:x + n].all() and len(set(rooms[y, x:x + n].tolist())) == 1:
                        segs.append((x, y, True))
            for x in range(g):
                for y in range(g - n + 1):
                    if ok[y:y + n, x].all() and len(set(rooms[y:y + n, x].tolist())) == 1:
                        segs.append((x, y, False))
            return segs

        segs = segments(in_room & (cells == R.FLOOR))          # plain floor only (no rug, no key)
        if not segs:                                             # pragma: no cover - very rare
            segs = segments(in_room & (cells != R.KEY))
        x0, y0, horiz = segs[int(rng.integers(0, len(segs)))]
        self.light_track = [(x0 + i, y0) if horiz else (x0, y0 + i) for i in range(n)]
        self.light_horizontal = bool(horiz)
        self._light_i = int(rng.integers(0, n))
        self._light_d = 1 if rng.random() < 0.5 else -1
        if self._light_i == 0:
            self._light_d = 1
        elif self._light_i == n - 1:
            self._light_d = -1

    @property
    def light_pos(self) -> tuple[int, int]:
        return self.light_track[self._light_i]

    @property
    def light_dir(self) -> tuple[int, int]:
        """(dx, dy) of the light's next move."""
        return (self._light_d, 0) if self.light_horizontal else (0, self._light_d)

    def set_pickup(self, enabled: bool) -> None:
        """Switch key pickup on or off mid-episode (M4 task episodes: off during the
        detour, on for the return). Takes effect from the next ``step``."""
        self.pickup_enabled = bool(enabled)

    def walkable(self) -> np.ndarray:
        """``(H, W)`` bool: cells the agent can stand on (everything but walls)."""
        return self.cells != R.WALL

    # ------------------------------------------------------------------ #
    # Rendering helpers
    # ------------------------------------------------------------------ #
    def _rebuild_map(self) -> None:
        self._base_map = R.render_base_map(self.cells, self.rooms, self.cell_px)
        if self.moving_light:
            R.draw_rail(self._base_map, self.light_track, self.light_horizontal, self.cell_px)
        self._padded_map = R.pad_map(self._base_map, self.cell_px, self.view_radius)

    def _obs(self) -> np.ndarray:
        o = R.crop_view(self._padded_map, self.agent_pos, self.cell_px, self.view_cells)
        if self.moving_light and self.in_view(self.light_pos):
            r = self.view_radius
            R.draw_light(o, self.light_pos, self.cell_px, (self.agent_pos[0] - r, self.agent_pos[1] - r))
        return o

    def observation(self) -> np.ndarray:
        """The agent's current flashlight view (same array ``reset``/``step`` return)."""
        return self._obs()

    def base_map(self) -> np.ndarray:
        """Full grid at observation scale with no overlays (copy). With ``moving_light``
        the rail is included and the light itself is not (it moves)."""
        return self._base_map.copy()

    def true_map(self, cell_px: int | None = None, overlays: bool = True) -> np.ndarray:
        """Full-grid RGB image for the audience panel (the agent never sees this).

        Args:
            cell_px: pixels per cell (defaults to the observation scale).
            overlays: draw the agent marker and its flashlight outline.
        """
        px = self.cell_px if cell_px is None else cell_px
        if px == self.cell_px:
            img = self._base_map.copy()
        else:
            img = R.render_base_map(self.cells, self.rooms, px)
            if self.moving_light:
                R.draw_rail(img, self.light_track, self.light_horizontal, px)
        if self.moving_light:
            R.draw_light(img, self.light_pos, px)
        if overlays:
            img = R.draw_overlays(img, self.agent_pos, px, self.view_cells)
        return img

    # ------------------------------------------------------------------ #
    # Ground truth
    # ------------------------------------------------------------------ #
    def in_view(self, pos: tuple[int, int]) -> bool:
        """True if grid cell ``pos`` lies inside the agent's flashlight window."""
        ax, ay = self.agent_pos
        return abs(pos[0] - ax) <= self.view_radius and abs(pos[1] - ay) <= self.view_radius

    def _key_visible(self) -> bool:
        # Once picked up, the key is gone from the world.
        return (not self.has_key) and self.in_view(self.key_pos)

    def _info(self, got_key: bool) -> dict:
        x, y = self.agent_pos
        info = {
            "t": self.t,
            "agent_pos": self.agent_pos,
            "key_pos": self.key_pos,
            # On the pickup step the agent is standing on the key: count it as seen.
            "key_visible": got_key or self._key_visible(),
            "steps_since_key_seen": self.steps_since_key_seen,
            "room_id": int(self.rooms[y, x]),
            "has_key": self.has_key,
            "got_key": got_key,
        }
        if self.moving_light:
            info["light_pos"] = self.light_pos
            info["light_visible"] = self.in_view(self.light_pos)
            info["steps_since_light_seen"] = self.steps_since_light_seen
            info["light_dir"] = self.light_dir
        return info

    # ------------------------------------------------------------------ #
    # Gym-style API
    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None):
        """Start a new episode. Returns ``(obs, info)``."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._generate(self._rng)
        self.t = 0
        self.has_key = False
        self.steps_since_key_seen = 0 if self.in_view(self.key_pos) else -1
        if self.moving_light:
            self.steps_since_light_seen = 0 if self.in_view(self.light_pos) else -1
        self._rebuild_map()
        self._needs_reset = False
        return self._obs(), self._info(got_key=False)

    def _advance_dynamic_objects(self) -> None:
        """Move dynamic objects after ``t`` has been incremented. No-op in the base game;
        with ``moving_light`` the light moves one cell when ``t % light_period == 0``
        and turns round as soon as it reaches a track end (so ``light_dir`` is always
        the direction of its next move)."""
        if not self.moving_light or self.t % self.light_period != 0:
            return
        self._light_i += self._light_d
        if self._light_i == 0 or self._light_i == self.light_track_len - 1:
            self._light_d = -self._light_d

    def step(self, action: int):
        """Apply one action. Returns ``(obs, reward, terminated, truncated, info)``.

        Moving into a wall leaves the agent in place. Stepping onto the key picks
        it up: ``info["got_key"]`` is True, reward is 1, and the episode
        terminates. Calling ``step`` after the episode ended is an error.
        """
        if self._needs_reset:
            raise RuntimeError("call reset() before step() (episode not started or already over)")
        a = int(action)
        if not 0 <= a < N_ACTIONS:
            raise ValueError(f"invalid action {action!r}")

        dx, dy = ACTION_DELTAS[a]
        nx, ny = self.agent_pos[0] + int(dx), self.agent_pos[1] + int(dy)
        if self.cells[ny, nx] != R.WALL:
            self.agent_pos = (nx, ny)
        self.t += 1
        self._advance_dynamic_objects()

        got_key = False
        if self.pickup_enabled and not self.has_key and self.agent_pos == self.key_pos:
            got_key = True
            self.has_key = True
            kx, ky = self.key_pos
            self.cells[ky, kx] = R.FLOOR
            self._rebuild_map()

        # Key seen on this step? (The step it is picked up counts as seen.)
        if got_key or self._key_visible():
            self.steps_since_key_seen = 0
        elif self.steps_since_key_seen >= 0:
            self.steps_since_key_seen += 1

        if self.moving_light:
            if self.in_view(self.light_pos):
                self.steps_since_light_seen = 0
            elif self.steps_since_light_seen >= 0:
                self.steps_since_light_seen += 1

        reward = 1.0 if got_key else 0.0
        terminated = got_key
        truncated = (not terminated) and self.t >= self.max_steps
        if terminated or truncated:
            self._needs_reset = True
        return self._obs(), reward, terminated, truncated, self._info(got_key)
