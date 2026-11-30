/* "Play it yourself" panel: canvases, keyboard, buttons and the live status text.
   Rules and drawing live in game.js (a port of the Python game); rooms in
   game_levels.js (exported from Python). No model, no network, no storage. */
(function () {
  "use strict";
  var G = window.DarkRoomGame, LEVELS = window.DARK_ROOM_LEVELS;
  var panel = document.getElementById("play-panel");
  if (!panel || !G || !LEVELS || !LEVELS.length) return;   // the fallback line stays

  var MAP_PX = 20;   // the true map is drawn at 20 px per cell (as in game/play.py)
  var KEYS = {
    ArrowUp: G.UP, ArrowDown: G.DOWN, ArrowLeft: G.LEFT, ArrowRight: G.RIGHT,
    w: G.UP, s: G.DOWN, a: G.LEFT, d: G.RIGHT, W: G.UP, S: G.DOWN, A: G.LEFT, D: G.RIGHT
  };
  var ROOM_NAMES = {};
  ROOM_NAMES[G.ROOM_LEFT] = "in the left room";
  ROOM_NAMES[G.ROOM_RIGHT] = "in the right room";
  ROOM_NAMES[G.ROOM_DOOR] = "in the doorway between the rooms";

  var $ = function (id) { return document.getElementById(id); };
  var ui = panel.querySelector(".play-ui");
  var stage = $("play-stage");
  var viewCv = $("play-view"), mapCv = $("play-map");
  var viewCtx = viewCv.getContext("2d"), mapCtx = mapCv.getContext("2d");
  var statusEl = $("play-status"), stepsEl = $("play-steps"), roomEl = $("play-room"), winEl = $("play-win");
  var toggle = $("play-toggle");

  var levelIndex = 0, game = null, bumped = false;

  function paint(ctx, cv, img) {
    if (cv.width !== img.w || cv.height !== img.h) { cv.width = img.w; cv.height = img.h; }
    var id = ctx.createImageData(img.w, img.h), n = img.w * img.h, i;
    for (i = 0; i < n; i++) {
      id.data[4 * i] = img.data[3 * i];
      id.data[4 * i + 1] = img.data[3 * i + 1];
      id.data[4 * i + 2] = img.data[3 * i + 2];
      id.data[4 * i + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
  }

  function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }

  function keyDirection() {
    var dx = game.keyPos[0] - game.agentPos[0], dy = game.keyPos[1] - game.agentPos[1], parts = [];
    if (dy < 0) parts.push(plural(-dy, "cell") + " up");
    if (dy > 0) parts.push(plural(dy, "cell") + " down");
    if (dx < 0) parts.push(plural(-dx, "cell") + " left");
    if (dx > 0) parts.push(plural(dx, "cell") + " right");
    return parts.join(" and ");
  }

  function statusText() {
    var x = game.agentPos[0], y = game.agentPos[1];
    var where = "You are " + (ROOM_NAMES[game.rooms[y][x]] || "somewhere") + ".";
    if (game.hasKey) return "You found the key.";
    var key;
    if (G.inView(game, game.keyPos)) key = "The key is in view, " + keyDirection() + ".";
    else if (game.stepsSinceKeySeen >= 0)
      key = "The key is not in view. You last saw it " + plural(game.stepsSinceKeySeen, "step") + " ago.";
    else key = "The key is not in view.";
    var out = (bumped ? "You bumped into a wall. " : "") + where + " " + key;
    if (game.done) out += " Out of steps: this room ends after " + game.maxSteps + " steps.";
    return out;
  }

  function render() {
    paint(viewCtx, viewCv, G.observation(game));
    paint(mapCtx, mapCv, G.trueMap(game, MAP_PX));
    stepsEl.textContent = String(game.t);
    roomEl.textContent = (levelIndex + 1) + " of " + LEVELS.length;
    statusEl.textContent = statusText();
    if (game.hasKey) {
      winEl.textContent = "You found the key in " + plural(game.t, "step") + ".";
      winEl.hidden = false;
    } else if (game.done) {
      winEl.textContent = "Out of steps. Try again or pick a new room.";
      winEl.hidden = false;
    } else {
      winEl.hidden = true;
      winEl.textContent = "";
    }
    panel.setAttribute("data-t", String(game.t));
    panel.setAttribute("data-done", game.done ? "true" : "false");
  }

  function load(i) {
    levelIndex = (i + LEVELS.length) % LEVELS.length;
    game = G.reset(LEVELS[levelIndex]).game;
    bumped = false;
    render();
  }

  function act(a) {
    if (game.done) return;
    var before = game.agentPos;
    G.step(game, a);
    bumped = a !== G.STAY && before[0] === game.agentPos[0] && before[1] === game.agentPos[1];
    render();
  }

  // Keyboard: only while focus is inside the panel, so the page scrolls normally otherwise.
  ui.addEventListener("keydown", function (e) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    var a = KEYS[e.key];
    // Space means "stay" only on the board itself (on a button it presses the button).
    if (a === undefined && (e.key === " " || e.key === "Spacebar") && e.target === stage) a = G.STAY;
    if (a === undefined) return;
    e.preventDefault();
    act(a);
  });

  Array.prototype.forEach.call(panel.querySelectorAll("[data-action]"), function (b) {
    b.addEventListener("click", function () { act(Number(b.getAttribute("data-action"))); });
  });
  $("play-new").addEventListener("click", function () { load(levelIndex + 1); });
  $("play-restart").addEventListener("click", function () { load(levelIndex); });
  toggle.addEventListener("click", function () {
    var show = toggle.getAttribute("aria-pressed") !== "true";
    toggle.setAttribute("aria-pressed", show ? "true" : "false");
    toggle.textContent = show ? "Hide the real room" : "Show the real room";
    panel.classList.toggle("map-shown", show);
    mapCv.setAttribute("aria-hidden", show ? "false" : "true");
  });

  // Text that describes the running game (the caption) is shown only once the game is there.
  Array.prototype.forEach.call(panel.querySelectorAll(".play-js-only"), function (el) { el.hidden = false; });
  var fallback = panel.querySelector(".play-fallback");
  if (fallback) fallback.parentNode.removeChild(fallback);
  ui.hidden = false;
  load(0);
})();
