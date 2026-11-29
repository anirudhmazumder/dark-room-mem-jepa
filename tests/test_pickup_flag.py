"""The one M2 game change: ``pickup_enabled=False`` keeps episodes going past the key."""

from collections import deque

import numpy as np
import pytest

from game import render as R
from game.dark_room import ACTION_DELTAS, DarkRoom


def path_to(env, start, goal):
    walk = env.walkable()
    prev = {tuple(start): None}
    q = deque([tuple(start)])
    while q:
        c = q.popleft()
        if c == tuple(goal):
            break
        for a in range(4):
            dx, dy = ACTION_DELTAS[a]
            n = (c[0] + int(dx), c[1] + int(dy))
            if walk[n[1], n[0]] and n not in prev:
                prev[n] = (c, a)
                q.append(n)
    acts, c = [], tuple(goal)
    while prev[c] is not None:
        c, a = prev[c]
        acts.append(a)
    return acts[::-1]


@pytest.mark.parametrize("seed", [0, 1, 5])
def test_pickup_disabled_keeps_key_and_episode(seed):
    env = DarkRoom(seed=seed, max_steps=500, pickup_enabled=False)
    _, info = env.reset()
    for a in path_to(env, info["agent_pos"], info["key_pos"]):
        obs, r, term, trunc, info = env.step(a)
    assert info["agent_pos"] == info["key_pos"]
    assert not term and r == 0.0 and not info["got_key"] and not info["has_key"]
    assert info["key_visible"] and info["steps_since_key_seen"] == 0
    kx, ky = info["key_pos"]
    assert env.cells[ky, kx] == R.KEY
    # Can keep stepping off and back onto the key.
    env.step(4)
    obs, r, term, trunc, info = env.step(4)
    assert not term


def test_pickup_default_true_and_same_trajectory_until_key():
    a = DarkRoom(seed=3)
    b = DarkRoom(seed=3, pickup_enabled=False)
    assert a.pickup_enabled
    oa, ia = a.reset()
    ob, ib = b.reset()
    np.testing.assert_array_equal(oa, ob)
    rng = np.random.default_rng(0)
    for _ in range(50):
        act = int(rng.integers(0, 5))
        oa, _, ta, _, ia = a.step(act)
        ob, _, tb, _, ib = b.step(act)
        if ta:
            break
        np.testing.assert_array_equal(oa, ob)
        assert ia == ib
