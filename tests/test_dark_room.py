"""Tests for the Dark Room environment (milestone 1)."""

from collections import deque

import numpy as np
import pytest

from game import render as R
from game.dark_room import ACTION_DELTAS, DOWN, LEFT, N_ACTIONS, RIGHT, STAY, UP, DarkRoom


def rollout(env, actions, seed=None):
    obs, info = env.reset(seed=seed)
    obs_list, info_list = [obs], [info]
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        obs_list.append(obs)
        info_list.append(info)
        if term or trunc:
            break
    return obs_list, info_list


def expected_view(env, pos):
    """Reference crop of the base map built independently of render.crop_view."""
    px, r = env.cell_px, env.view_radius
    base = env.base_map()
    out = np.zeros(env.obs_shape, np.uint8)
    for j in range(env.view_cells):
        for i in range(env.view_cells):
            cx, cy = pos[0] - r + i, pos[1] - r + j
            if 0 <= cx < env.grid_size and 0 <= cy < env.grid_size:
                out[j * px:(j + 1) * px, i * px:(i + 1) * px] = \
                    base[cy * px:(cy + 1) * px, cx * px:(cx + 1) * px]
    return out


def bfs_reachable(walkable, start):
    seen = np.zeros_like(walkable, bool)
    q = deque([start])
    seen[start[1], start[0]] = True
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = x + dx, y + dy
            if walkable[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((nx, ny))
    return seen


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_same_seed_same_actions_identical():
    actions = np.random.default_rng(123).integers(0, N_ACTIONS, size=150)
    o1, i1 = rollout(DarkRoom(seed=7, max_steps=1000), actions)
    o2, i2 = rollout(DarkRoom(seed=7, max_steps=1000), actions)
    assert len(o1) == len(o2)
    for a, b in zip(o1, o2):
        np.testing.assert_array_equal(a, b)
    assert i1 == i2


def test_reset_with_seed_matches_constructor_seed():
    e1 = DarkRoom(seed=11)
    o1, i1 = e1.reset()
    e2 = DarkRoom(seed=999)
    o2, i2 = e2.reset(seed=11)
    np.testing.assert_array_equal(o1, o2)
    assert i1 == i2
    np.testing.assert_array_equal(e1.true_map(), e2.true_map())


def test_episode_sequence_deterministic():
    e1, e2 = DarkRoom(seed=5), DarkRoom(seed=5)
    for _ in range(4):
        e1.reset()
        e2.reset()
        np.testing.assert_array_equal(e1.true_map(), e2.true_map())


def test_different_seeds_differ():
    maps = []
    for s in range(10):
        e = DarkRoom(seed=s)
        e.reset()
        maps.append(e.true_map(overlays=False))
    n_distinct = len({m.tobytes() for m in maps})
    assert n_distinct == len(maps)


# --------------------------------------------------------------------------- #
# Movement and walls
# --------------------------------------------------------------------------- #
def test_walls_block_and_moves_work():
    env = DarkRoom(seed=0, max_steps=10_000)
    env.reset()
    rng = np.random.default_rng(0)
    checked_block = checked_move = 0
    for _ in range(2000):
        a = int(rng.integers(0, N_ACTIONS))
        x, y = env.agent_pos
        dx, dy = ACTION_DELTAS[a]
        target_is_wall = env.cells[y + dy, x + dx] == R.WALL
        obs, r, term, trunc, info = env.step(a)
        if target_is_wall:
            assert info["agent_pos"] == (x, y)
            checked_block += a != STAY
        else:
            assert info["agent_pos"] == (x + dx, y + dy)
            checked_move += a != STAY
        assert env.cells[env.agent_pos[1], env.agent_pos[0]] != R.WALL
        if term or trunc:
            env.reset()
    assert checked_block > 50 and checked_move > 50


def test_walk_into_outer_wall_stays():
    env = DarkRoom(seed=1, max_steps=10_000)
    env.reset()
    # Walk far up and left: must end at y == 1 and stay there, never on a wall.
    for _ in range(15):
        _, _, term, _, info = env.step(UP)
        if term:
            pytest.skip("picked up key on the way")
    assert info["agent_pos"][1] == 1
    _, _, _, _, info2 = env.step(UP)
    assert info2["agent_pos"] == info["agent_pos"]


def test_step_requires_reset_and_rejects_bad_action():
    env = DarkRoom(seed=0)
    with pytest.raises(RuntimeError):
        env.step(UP)
    env.reset()
    with pytest.raises(ValueError):
        env.step(5)


def test_truncation_at_max_steps():
    env = DarkRoom(seed=0, max_steps=7)
    env.reset()
    # Stay put: never picks up the key (start is never the key cell).
    for k in range(1, 8):
        _, _, term, trunc, info = env.step(STAY)
        assert not term
        assert trunc == (k == 7)
        assert info["t"] == k


# --------------------------------------------------------------------------- #
# Observations
# --------------------------------------------------------------------------- #
def test_view_shape_and_dtype():
    env = DarkRoom(seed=2)
    obs, _ = env.reset()
    assert obs.shape == (20, 20, 3)
    assert obs.dtype == np.uint8
    obs2, *_ = env.step(RIGHT)
    assert obs2.shape == (20, 20, 3) and obs2.dtype == np.uint8


def test_view_matches_true_map_crop_including_border():
    env = DarkRoom(seed=4, max_steps=10_000)
    env.reset()
    g = env.grid_size
    walk = env.walkable() & (env.cells != R.KEY)
    # Teleport (test only) to every walkable cell, including those against the
    # outer wall and in the corners where part of the view is off-grid.
    positions = [(x, y) for y in range(g) for x in range(g) if walk[y, x]]
    corners = [(1, 1), (g - 2, 1), (1, g - 2), (g - 2, g - 2)]
    assert any(p in positions for p in corners)
    for pos in positions:
        env.agent_pos = pos
        np.testing.assert_array_equal(env.observation(), expected_view(env, pos))


def test_view_offgrid_is_black_and_walls_render_as_wall():
    env = DarkRoom(seed=4)
    env.reset()
    env.agent_pos = (1, 1)
    v = env.observation()
    px = env.cell_px
    # View cells span grid x, y in -1..3: the top cell row and left cell column are
    # outside the grid and render black.
    assert (v[:px] == 0).all() and (v[:, :px] == 0).all()
    # The rest of view row 1 / column 1 is the outer wall ring (grid y == 0 / x == 0).
    np.testing.assert_array_equal(v[px:2 * px, px:], np.broadcast_to(R.WALL_RGB, (px, 4 * px, 3)))
    np.testing.assert_array_equal(v[px:, px:2 * px], np.broadcast_to(R.WALL_RGB, (4 * px, px, 3)))
    # The agent's own cell (view centre) is not wall.
    assert not (v[2 * px:3 * px, 2 * px:3 * px] == R.WALL_RGB).all()


def test_observation_returned_by_step_matches_view():
    env = DarkRoom(seed=9, max_steps=10_000)
    obs, _ = env.reset()
    rng = np.random.default_rng(1)
    for _ in range(300):
        np.testing.assert_array_equal(obs, expected_view(env, env.agent_pos))
        obs, _, term, trunc, _ = env.step(int(rng.integers(0, N_ACTIONS)))
        if term or trunc:
            obs, _ = env.reset()


def test_true_map_shapes():
    env = DarkRoom(seed=0)
    env.reset()
    assert env.true_map().shape == (48, 48, 3)
    assert env.true_map(cell_px=20).shape == (240, 240, 3)
    assert env.true_map().dtype == np.uint8
    # Overlays only add the agent marker / flashlight outline, base map unchanged.
    assert not np.array_equal(env.true_map(), env.true_map(overlays=False))
    np.testing.assert_array_equal(env.true_map(overlays=False), env.base_map())


# --------------------------------------------------------------------------- #
# Key
# --------------------------------------------------------------------------- #
def shortest_path_actions(env, start, goal):
    walk = env.walkable()
    prev = {start: None}
    q = deque([start])
    while q:
        p = q.popleft()
        if p == goal:
            break
        for a in (UP, DOWN, LEFT, RIGHT):
            dx, dy = ACTION_DELTAS[a]
            n = (p[0] + int(dx), p[1] + int(dy))
            if walk[n[1], n[0]] and n not in prev:
                prev[n] = (p, a)
                q.append(n)
    acts = []
    p = goal
    while prev[p] is not None:
        p, a = prev[p]
        acts.append(a)
    return acts[::-1]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 17])
def test_key_pickup_sets_got_key_and_terminates(seed):
    env = DarkRoom(seed=seed, max_steps=10_000)
    _, info = env.reset()
    acts = shortest_path_actions(env, info["agent_pos"], info["key_pos"])
    assert len(acts) > 0
    for k, a in enumerate(acts):
        obs, r, term, trunc, info = env.step(a)
        if k < len(acts) - 1:
            assert not term and not info["got_key"] and r == 0.0
    assert info["got_key"] and info["has_key"] and term and r == 1.0
    assert info["agent_pos"] == info["key_pos"]
    # Key is gone from the world after pickup.
    kx, ky = info["key_pos"]
    assert env.cells[ky, kx] != R.KEY
    with pytest.raises(RuntimeError):
        env.step(STAY)


def test_key_and_start_layout_rules():
    for s in range(200):
        env = DarkRoom(seed=s)
        _, info = env.reset()
        kx, ky = info["key_pos"]
        assert env.cells[ky, kx] == R.KEY
        assert (env.cells == R.KEY).sum() == 1
        assert info["agent_pos"] != info["key_pos"]
        n_rugs = np.isin(env.cells, R.RUG_CODES).sum()
        assert 6 <= n_rugs <= 10
        # Exactly one doorway in the dividing wall.
        col = env.cells[1:-1, env.wall_col]
        assert (col != R.WALL).sum() == 1


# --------------------------------------------------------------------------- #
# Visibility ground truth
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [0, 3, 8, 21])
def test_key_visible_and_steps_since_seen_follow_geometry(seed):
    """Random rollout over several episodes; every info (terminal ones included) checked."""
    env = DarkRoom(seed=seed, max_steps=150)
    rng = np.random.default_rng(seed)
    obs, info = env.reset()
    first = True
    expected_ssk = None
    n_visible = n_unseen_counting = n_never_seen = n_pickups = 0
    for _ in range(3000):
        ax, ay = info["agent_pos"]
        kx, ky = info["key_pos"]
        vis = abs(ax - kx) <= 2 and abs(ay - ky) <= 2
        assert info["key_visible"] == vis
        # The key's pixels appear in the view exactly when it is visible (on the
        # pickup step the agent stands on the key and it has been removed).
        has_key_px = (obs == R.KEY_RGB).all(axis=-1).any()
        if info["got_key"]:
            assert not has_key_px and vis
        else:
            assert has_key_px == vis
        if first:
            expected_ssk = 0 if vis else -1
        elif vis:
            expected_ssk = 0
        elif expected_ssk >= 0:
            expected_ssk += 1
        assert info["steps_since_key_seen"] == expected_ssk
        n_visible += vis
        n_unseen_counting += expected_ssk > 0
        n_never_seen += expected_ssk == -1
        obs, _, term, trunc, info = env.step(int(rng.integers(0, N_ACTIONS)))
        first = False
        if term or trunc:
            n_pickups += term
            # Check the terminal info too, then start a new episode.
            ax, ay = info["agent_pos"]
            kx, ky = info["key_pos"]
            vis = abs(ax - kx) <= 2 and abs(ay - ky) <= 2
            assert info["key_visible"] == vis
            if vis:
                assert info["steps_since_key_seen"] == 0
            elif expected_ssk >= 0:
                assert info["steps_since_key_seen"] == expected_ssk + 1
            else:
                assert info["steps_since_key_seen"] == -1
            obs, info = env.reset()
            first = True
    # The rollout must exercise every case for the check to mean anything.
    assert n_visible > 0 and n_unseen_counting > 0 and n_never_seen > 0


def test_steps_since_key_seen_counts_up_after_leaving_view():
    n_left_view = 0
    for s in range(20):
        env = DarkRoom(seed=s, spawn_near_key=True, max_steps=10_000)
        _, info = env.reset()
        assert info["steps_since_key_seen"] == 0
        # Walk away from the key (never towards it, so once out of view it stays out).
        kx, ky = info["key_pos"]
        away_h = LEFT if info["agent_pos"][0] <= kx else RIGHT
        away_v = UP if info["agent_pos"][1] <= ky else DOWN
        counts = []
        for _ in range(12):
            for a in (away_h, away_v):
                _, _, term, _, info = env.step(a)
                assert not term
                counts.append(info["steps_since_key_seen"])
        if counts[-1] == 0:
            continue                                   # boxed in by walls, key still in view
        n_left_view += 1
        first_unseen = next(i for i, c in enumerate(counts) if c > 0)
        assert all(c == 0 for c in counts[:first_unseen])
        tail = counts[first_unseen:]
        assert tail == list(range(1, len(tail) + 1))
    assert n_left_view >= 10


def test_spawn_near_key_puts_key_in_view():
    for s in range(200):
        env = DarkRoom(seed=s, spawn_near_key=True)
        obs, info = env.reset()
        assert info["key_visible"]
        assert info["steps_since_key_seen"] == 0
        assert info["agent_pos"] != info["key_pos"]
        assert env.cells[info["agent_pos"][1], info["agent_pos"][0]] != R.WALL
        assert (obs == R.KEY_RGB).all(axis=-1).any()


# --------------------------------------------------------------------------- #
# Layout connectivity
# --------------------------------------------------------------------------- #
def test_every_seed_connected_and_key_reachable():
    for s in range(200):
        for snk in (False, True):
            env = DarkRoom(seed=s, spawn_near_key=snk)
            _, info = env.reset()
            walk = env.walkable()
            seen = bfs_reachable(walk, info["agent_pos"])
            kx, ky = info["key_pos"]
            assert seen[ky, kx], f"seed {s}: key unreachable"
            assert (seen == walk).all(), f"seed {s}: walkable area not connected"
            # Outer ring is all wall.
            g = env.grid_size
            ring = np.ones((g, g), bool)
            ring[1:-1, 1:-1] = False
            assert (env.cells[ring] == R.WALL).all()


# --------------------------------------------------------------------------- #
# Fixed floor gradient (DECISIONS D3)
# --------------------------------------------------------------------------- #
def plain_floor_mask(env):
    return (env.cells == R.FLOOR)


def test_gradient_identical_across_seeds_on_shared_floor():
    px = R.CELL_PX
    envs = []
    for s in range(30):
        e = DarkRoom(seed=s)
        e.reset()
        envs.append(e)
    n_compared = 0
    for a, b in zip(envs[:-1], envs[1:]):
        ma, mb = a.base_map().astype(np.int16), b.base_map().astype(np.int16)
        both = plain_floor_mask(a) & plain_floor_mask(b)
        for y, x in zip(*np.nonzero(both)):
            ga = ma[y * px:(y + 1) * px, x * px:(x + 1) * px] - R.ROOM_TINT[int(a.rooms[y, x])]
            gb = mb[y * px:(y + 1) * px, x * px:(x + 1) * px] - R.ROOM_TINT[int(b.rooms[y, x])]
            np.testing.assert_array_equal(ga, gb)
            if a.rooms[y, x] == b.rooms[y, x]:
                np.testing.assert_array_equal(ma[y * px:(y + 1) * px, x * px:(x + 1) * px],
                                              mb[y * px:(y + 1) * px, x * px:(x + 1) * px])
            n_compared += 1
    assert n_compared > 1000


def test_gradient_is_nontrivial_and_faint():
    grad = R.floor_gradient(12, 12, R.CELL_PX)
    # Varies with x in red, with y in green, nothing in blue.
    assert grad[:, :, 0].min() < grad[:, :, 0].max()
    assert grad[:, :, 1].min() < grad[:, :, 1].max()
    assert (grad[:, :, 2] == 0).all()
    assert (grad[:, :, 0] == grad[:1, :, 0]).all()     # red depends on x only
    assert (grad[:, :, 1] == grad[:, :1, 1]).all()     # green depends on y only
    assert grad.max() <= 32                             # faint


def test_floor_pixels_equal_tint_plus_gradient():
    env = DarkRoom(seed=6)
    env.reset()
    px = env.cell_px
    m = env.base_map().astype(np.int16)
    grad = R.floor_gradient(env.grid_size, env.grid_size, px)
    for y, x in zip(*np.nonzero(plain_floor_mask(env))):
        sl = (slice(y * px, (y + 1) * px), slice(x * px, (x + 1) * px))
        np.testing.assert_array_equal(m[sl], grad[sl] + R.ROOM_TINT[int(env.rooms[y, x])])
