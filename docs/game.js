/* Dark Room in the browser: a JavaScript port of the rules in game/dark_room.py and
   the drawing in game/render.py. No model, no network, no DOM needed (usable from
   Node: exported below when `module` exists).

   Rooms are not generated here: the Python game draws them with numpy's
   default_rng, so they are exported from Python (docs/game_levels.js, written by
   scripts/site_game_levels.py). tests/test_site_game.py replays seeded action
   sequences through both games and compares state and every observation pixel.

   Conventions as in Python: positions are [x, y]; grids are indexed [y][x];
   images are RGB, row 0 at the top, stored as flat Uint8Array(h * w * 3). */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- game/render.py
  var CELL_PX = 4;
  var VIEW_CELLS = 5;

  var WALL = 1, FLOOR = 2, RUG_A = 3, RUG_B = 4, RUG_C = 5, KEY = 6;
  var ROOM_NONE = -1, ROOM_LEFT = 0, ROOM_RIGHT = 1, ROOM_DOOR = 2;

  var WALL_RGB = [128, 128, 136];
  var ROOM_TINT = {};
  ROOM_TINT[ROOM_LEFT] = [36, 26, 70];     // dusky violet
  ROOM_TINT[ROOM_RIGHT] = [22, 54, 34];    // dark moss
  ROOM_TINT[ROOM_DOOR] = [58, 44, 36];     // warm threshold
  var RUG_RGB = {};
  RUG_RGB[RUG_A] = [178, 40, 56];          // crimson
  RUG_RGB[RUG_B] = [44, 96, 214];          // cobalt
  RUG_RGB[RUG_C] = [30, 176, 150];         // teal
  var KEY_RGB = [246, 204, 28];            // gold
  var AGENT_RGB = [255, 255, 255];
  var FLASHLIGHT_RGB = [255, 236, 140];
  var GRADIENT_AMP = 28;

  // Actions: 0 up, 1 down, 2 left, 3 right, 4 stay. Up decreases y.
  var UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3, STAY = 4, N_ACTIONS = 5;
  var ACTION_DELTAS = [[0, -1], [0, 1], [-1, 0], [1, 0], [0, 0]];

  // numpy.round: round half to even.
  function roundHalfEven(v) {
    var f = Math.floor(v), d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return (f % 2 === 0) ? f : f + 1;
  }

  function clip255(v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

  /* floor_gradient: per-pixel additive (red by x, green by y) for the whole grid. */
  function floorGradient(gridH, gridW, px) {
    var h = gridH * px, w = gridW * px, i;
    var gx = new Int16Array(w), gy = new Int16Array(h);
    for (i = 0; i < w; i++) gx[i] = roundHalfEven(GRADIENT_AMP * ((i + 0.5) / w));
    for (i = 0; i < h; i++) gy[i] = roundHalfEven(GRADIENT_AMP * ((i + 0.5) / h));
    return { gx: gx, gy: gy };
  }

  /* _key_mask: diamond inside one cell. */
  function keyMask(px) {
    var c = (px - 1) / 2.0, m = [], i, j;
    for (i = 0; i < px; i++) {
      m.push([]);
      for (j = 0; j < px; j++) m[i].push(Math.abs(i - c) + Math.abs(j - c) <= px / 2.0);
    }
    return m;
  }

  function setPx(img, w, x, y, rgb) {
    var o = (y * w + x) * 3;
    img[o] = rgb[0]; img[o + 1] = rgb[1]; img[o + 2] = rgb[2];
  }

  /* render_base_map: the full grid with no overlays. Returns {data, w, h}. */
  function renderBaseMap(cells, rooms, px) {
    px = px || CELL_PX;
    var gh = cells.length, gw = cells[0].length;
    var h = gh * px, w = gw * px;
    var g = floorGradient(gh, gw, px);
    var img = new Uint8Array(h * w * 3);
    var x, y, X, Y, t, o, NONE = [0, 0, 0];
    // Floor everywhere first (tint per room, zero for walls, + gradient), then paint the rest.
    for (y = 0; y < gh; y++) {
      for (x = 0; x < gw; x++) {
        t = ROOM_TINT[rooms[y][x]] || NONE;
        for (Y = y * px; Y < (y + 1) * px; Y++) {
          for (X = x * px; X < (x + 1) * px; X++) {
            o = (Y * w + X) * 3;
            img[o] = clip255(t[0] + g.gx[X]);
            img[o + 1] = clip255(t[1] + g.gy[Y]);
            img[o + 2] = clip255(t[2]);
          }
        }
      }
    }
    var km = keyMask(px), code, i, j, rgb;
    for (y = 0; y < gh; y++) {
      for (x = 0; x < gw; x++) {
        code = cells[y][x];
        if (code === WALL || RUG_RGB[code]) {
          rgb = code === WALL ? WALL_RGB : RUG_RGB[code];
          for (j = 0; j < px; j++) for (i = 0; i < px; i++) setPx(img, w, x * px + i, y * px + j, rgb);
        } else if (code === KEY) {
          for (j = 0; j < px; j++) for (i = 0; i < px; i++) if (km[j][i]) setPx(img, w, x * px + i, y * px + j, KEY_RGB);
        }
      }
    }
    return { data: img, w: w, h: h };
  }

  /* crop_view of the map padded with black (pad_map): the agent's flashlight view. */
  function cropView(base, pos, px, viewCells) {
    px = px || CELL_PX;
    viewCells = viewCells || VIEW_CELLS;
    var r = Math.floor(viewCells / 2), s = viewCells * px;
    var out = new Uint8Array(s * s * 3);
    var x0 = (pos[0] - r) * px, y0 = (pos[1] - r) * px, X, Y, sx, sy, o, p;
    for (Y = 0; Y < s; Y++) {
      sy = y0 + Y;
      if (sy < 0 || sy >= base.h) continue;
      for (X = 0; X < s; X++) {
        sx = x0 + X;
        if (sx < 0 || sx >= base.w) continue;
        o = (Y * s + X) * 3; p = (sy * base.w + sx) * 3;
        out[o] = base.data[p]; out[o + 1] = base.data[p + 1]; out[o + 2] = base.data[p + 2];
      }
    }
    return { data: out, w: s, h: s };
  }

  /* draw_overlays: audience-only agent disc and flashlight outline (on a copy). */
  function drawOverlays(base, agentPos, px, viewCells) {
    viewCells = viewCells || VIEW_CELLS;
    var img = new Uint8Array(base.data), h = base.h, w = base.w;
    var x = agentPos[0], y = agentPos[1], r = Math.floor(viewCells / 2);
    var c = (px - 1) / 2.0, rad = Math.pow(0.38 * px, 2) + 0.5, i, j;
    for (i = 0; i < px; i++) {
      for (j = 0; j < px; j++) {
        if (Math.pow(i - c, 2) + Math.pow(j - c, 2) <= rad) setPx(img, w, x * px + j, y * px + i, AGENT_RGB);
      }
    }
    var t = Math.max(1, Math.floor(px / 8));
    var x0 = (x - r) * px, y0 = (y - r) * px, x1 = (x + r + 1) * px, y1 = (y + r + 1) * px;
    var cx0 = Math.max(x0, 0), cy0 = Math.max(y0, 0), cx1 = Math.min(x1, w), cy1 = Math.min(y1, h);
    function fill(ya, yb, xa, xb) {
      // numpy slice semantics: negative starts never occur here (guarded below), ends clip to the image.
      for (var Y = Math.max(ya, 0); Y < Math.min(yb, h); Y++)
        for (var X = Math.max(xa, 0); X < Math.min(xb, w); X++) setPx(img, w, X, Y, FLASHLIGHT_RGB);
    }
    if (y0 >= 0) fill(y0, y0 + t, cx0, cx1);
    if (y1 <= h) fill(y1 - t, y1, cx0, cx1);
    if (x0 >= 0) fill(cy0, cy1, x0, x0 + t);
    if (x1 <= w) fill(cy0, cy1, x1 - t, x1);
    return { data: img, w: w, h: h };
  }

  // ---------------------------------------------------------------- game/dark_room.py

  /* A new episode from an exported level (the state DarkRoom(seed).reset() produced). */
  function newGame(level) {
    var g = {
      level: level,
      gridSize: level.gridSize,
      cellPx: level.cellPx || CELL_PX,
      viewCells: level.viewCells || VIEW_CELLS,
      maxSteps: level.maxSteps,
      cells: level.cells.map(function (row) { return row.slice(); }),
      rooms: level.rooms,
      agentPos: [level.agent[0], level.agent[1]],
      keyPos: [level.key[0], level.key[1]],
      t: 0,
      hasKey: false,
      done: false,
      lastGotKey: false
    };
    g.viewRadius = Math.floor(g.viewCells / 2);
    g.stepsSinceKeySeen = inView(g, g.keyPos) ? 0 : -1;
    rebuildMap(g);
    return g;
  }

  function rebuildMap(g) { g.baseMap = renderBaseMap(g.cells, g.rooms, g.cellPx); }

  function inView(g, pos) {
    return Math.abs(pos[0] - g.agentPos[0]) <= g.viewRadius && Math.abs(pos[1] - g.agentPos[1]) <= g.viewRadius;
  }

  function keyVisibleNow(g) { return !g.hasKey && inView(g, g.keyPos); }

  function info(g, gotKey) {
    var x = g.agentPos[0], y = g.agentPos[1];
    return {
      t: g.t,
      agent_pos: [x, y],
      key_pos: [g.keyPos[0], g.keyPos[1]],
      // On the pickup step the agent is standing on the key: count it as seen.
      key_visible: gotKey || keyVisibleNow(g),
      steps_since_key_seen: g.stepsSinceKeySeen,
      room_id: g.rooms[y][x],
      has_key: g.hasKey,
      got_key: gotKey
    };
  }

  function reset(level) {
    var g = newGame(level);
    return { game: g, obs: observation(g), info: info(g, false) };
  }

  /* DarkRoom.step: moving into a wall leaves the agent in place; stepping onto the
     key picks it up (reward 1, terminated). Truncated after maxSteps. */
  function step(g, action) {
    if (g.done) throw new Error("call reset() before step() (episode not started or already over)");
    var a = action;
    if (!(a === (a | 0)) || a < 0 || a >= N_ACTIONS) throw new Error("invalid action " + action);
    var d = ACTION_DELTAS[a];
    var nx = g.agentPos[0] + d[0], ny = g.agentPos[1] + d[1];
    if (g.cells[ny][nx] !== WALL) g.agentPos = [nx, ny];
    g.t += 1;

    var gotKey = false;
    if (!g.hasKey && g.agentPos[0] === g.keyPos[0] && g.agentPos[1] === g.keyPos[1]) {
      gotKey = true;
      g.hasKey = true;
      g.cells[g.keyPos[1]][g.keyPos[0]] = FLOOR;
      rebuildMap(g);
    }

    if (gotKey || keyVisibleNow(g)) g.stepsSinceKeySeen = 0;
    else if (g.stepsSinceKeySeen >= 0) g.stepsSinceKeySeen += 1;

    var reward = gotKey ? 1.0 : 0.0;
    var terminated = gotKey;
    var truncated = !terminated && g.t >= g.maxSteps;
    if (terminated || truncated) g.done = true;
    g.lastGotKey = gotKey;
    return { obs: observation(g), reward: reward, terminated: terminated, truncated: truncated, info: info(g, gotKey) };
  }

  function observation(g) { return cropView(g.baseMap, g.agentPos, g.cellPx, g.viewCells); }

  /* DarkRoom.true_map(cell_px, overlays=True): the audience's map (the agent never sees it). */
  function trueMap(g, px) {
    px = px || g.cellPx;
    var base = px === g.cellPx ? g.baseMap : renderBaseMap(g.cells, g.rooms, px);
    return drawOverlays(base, g.agentPos, px, g.viewCells);
  }

  var api = {
    CELL_PX: CELL_PX, VIEW_CELLS: VIEW_CELLS,
    WALL: WALL, FLOOR: FLOOR, KEY: KEY,
    ROOM_NONE: ROOM_NONE, ROOM_LEFT: ROOM_LEFT, ROOM_RIGHT: ROOM_RIGHT, ROOM_DOOR: ROOM_DOOR,
    UP: UP, DOWN: DOWN, LEFT: LEFT, RIGHT: RIGHT, STAY: STAY, N_ACTIONS: N_ACTIONS,
    ACTION_DELTAS: ACTION_DELTAS,
    reset: reset, step: step, observation: observation, trueMap: trueMap, inView: inView,
    renderBaseMap: renderBaseMap, cropView: cropView, drawOverlays: drawOverlays, roundHalfEven: roundHalfEven
  };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DarkRoomGame = api;
})(this);
