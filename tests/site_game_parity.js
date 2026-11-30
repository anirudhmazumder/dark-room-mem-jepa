// Node side of tests/test_site_game.py: replay action sequences through the JS port.
//
//   node tests/site_game_parity.js <game.js> <game_levels.js>   (cases as JSON on stdin)
//
// stdin:  {"cases": [{"level": <index into DARK_ROOM_LEVELS>, "actions": [..]}], "mapPx": [4, 20]}
// stdout: {"results": [{"steps": [record, ...], "after_done": "error" | "no error" | null}]}
// Record 0 is the reset; record i is after actions[i-1]. Each record has the full
// observation (base64 of the 20x20x3 RGB bytes), the true map at every scale in mapPx
// (sha256 of its RGB bytes, plus the full bytes at the first scale), and the state flags.
"use strict";
const path = require("path");
const crypto = require("crypto");

const G = require(path.resolve(process.argv[2]));
const LEVELS = require(path.resolve(process.argv[3]));

const b64 = (img) => Buffer.from(img.data).toString("base64");
const sha = (img) => crypto.createHash("sha256").update(Buffer.from(img.data)).digest("hex");

function record(g, obs, info, flags, mapPx) {
  const maps = {};
  for (const px of mapPx) maps[px] = sha(G.trueMap(g, px));
  return Object.assign({
    obs: b64(obs), obs_w: obs.w, obs_h: obs.h,
    map_full: b64(G.trueMap(g, mapPx[0])),
    maps: maps,
  }, info, flags);
}

let input = "";
process.stdin.on("data", (d) => { input += d; });
process.stdin.on("end", () => {
  const req = JSON.parse(input);
  const mapPx = req.mapPx || [4];
  const results = req.cases.map((c) => {
    const r = G.reset(LEVELS[c.level]);
    const g = r.game;
    const steps = [record(g, r.obs, r.info, { reward: 0, terminated: false, truncated: false }, mapPx)];
    let afterDone = null;
    for (const a of c.actions) {
      if (g.done) {
        try { G.step(g, a); afterDone = "no error"; } catch (e) { afterDone = "error"; }
        break;
      }
      const s = G.step(g, a);
      steps.push(record(g, s.obs, s.info,
        { reward: s.reward, terminated: s.terminated, truncated: s.truncated }, mapPx));
    }
    return { steps: steps, after_done: afterDone };
  });
  process.stdout.write(JSON.stringify({ results: results }));
});
