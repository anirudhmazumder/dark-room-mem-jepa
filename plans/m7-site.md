# M7: project page / blog post

A static, self-contained page in `docs/` that explains this project to a smart non-expert who has never heard of JEPA, with enough depth that a researcher takes it seriously. GitHub Pages compatible, but **not published**: no push, no Pages, no public URL. Branch `site/m7` (already created). Implementers do not commit; the orchestrator commits in parts.

Everyone reads first: `CLAUDE.md`, `README.md`, `RESULTS.md`, `DECISIONS.md`, `PROGRESS.md`, this brief.

## Hard rules (all implementers)

1. **No hand-typed numbers.** Every result number on the page comes from `results/*.json` through `scripts/site_numbers.py` (contract below). `--check` must fail if a number on the page differs from the JSON, and must fail on any digit in visible text that is neither generated nor on the explicit allowlist.
2. **Every claim traceable** to `RESULTS.md`, `DECISIONS.md` or the code. This is a toy demo with disclosed caveats, not proof of anything at scale. Never write "first", "breakthrough", "state of the art", "novel", or imply the result transfers to large models. Negative results are stated as plainly as positive ones.
3. **Read-only inputs.** Do not change anything under `game/`, `brain/`, `eval/`, `data/`, `checkpoints/`, `results/`, or `README.md`, `RESULTS.md`, `assets/`. The site only reads them. Existing tests (122 passed, 1 strict xfail) must stay as they are.
4. **Self-contained.** Plain HTML/CSS/JS, no build step to view, no frameworks, no CDNs, no web fonts, no analytics, no network requests at all. Works opened from disk (`file://`, so no `fetch`) and via `python -m http.server`. Total weight of `docs/` under 2 MB.
5. **No author contact details**, no usernames, no repository URL (it contains the owner's username). The footer has a clearly marked placeholder for the research write-up link.
6. Stay in your own files (ownership below). No git commits. Do not edit `PROGRESS.md`, `DECISIONS.md`, `CLAUDE.md`.

## The page: sections in order

1. **Hero.** Title "Dark Room: a tiny world model that remembers", a one-sentence hook, the side-by-side GIF (`assets/demo.gif`, copied into `docs/assets/`), and the headline numbers (task success with memory / without, with the episode count). The GIF caption states the selection rule (see README's generated gif block).
2. **The problem.** World models that only look at the last few frames forget anything out of view; why that matters for agents. Two short paragraphs. No jargon without an inline explanation.
3. **How the brain works.** Encoder → latent → predictor → memory (write by position, read nearby cells) → planner imagining futures. One clean SVG diagram drawn in the page (real SVG shapes and text, not an image of text).
4. **Results.** The task-success table (four agents, 95% intervals) and the revisit memory-gain figure re-plotted as SVG from `results/memory_gain.json`. Each with one plain-language takeaway sentence.
5. **What we learned** (the interesting part):
   (a) Pure next-latent prediction threw away the key and rugs, because things entering view cannot be predicted; a small content term fixed it, and that is a departure from pure JEPA (D9, D11; the M3 ablation table).
   (b) Predictive memory is a negative result, and why: memory slots are stepped with STAY and under STAY the predictor copies the frame, so a stepped slot freezes and then fades; more predictor training did not change it; what is and is not ruled out (D17, D18, D19).
   (c) The memory benefit is flat with detour length because the room never changes and memory never fades (D13).
6. **Honest notes.** Every caveat in the README's "Honest notes" (all eleven bullets: detour walk, GIF selection rule, oracle position, floor gradient, not pure JEPA, flat benefit, training-step handicap, key-detector head trained on labels, planner change after the test block, why memory-off sometimes wins, CPU vs GPU), as a tidy list. None may be dropped or softened.
7. **Run it yourself.** Quick-start commands and controls from the README. No clone URL; say "clone the repository".
8. **Footer.** "Part of ongoing research on memory in JEPA world models; full results coming." plus the marked placeholder link.

## Number contract

Inline number in HTML: `<!--n:KEY-->86%<!--/n-->`. The generator rewrites the text between the comments.
Generated block: `<!-- BEGIN GENERATED: NAME -->` … `<!-- END GENERATED: NAME -->`. The generator replaces the body.

- `scripts/site_registry.py` (owner: B) defines
  - `NUMBERS: dict[str, Callable[[], str]]`: key → formatted string computed from `results/*.json` (use a small cached `load(name)` helper; ranges and differences are computed here, never typed);
  - `BLOCKS: dict[str, Callable[[], str]]`: block name → HTML (the task-success table, the GIF caption);
  - `ALLOWED_LITERALS: list[tuple[str, str]]`: (exact text such as `5×5`, `20×20`, `8 GB`, `D9`, `M1`, source: a code path or doc line). Only for structural constants that are not in any results JSON. If a value exists in a results JSON (parameter count, steps, minutes, planner horizon and population, episode counts, seeds), it must be a `NUMBERS` key.
- `scripts/site_figures.py` (owner: C) defines `BLOCKS: dict[str, Callable[[], str]]` returning inline `<svg>` strings built from the JSON (`fig_memory_gain`, optionally `fig_task_success`).
- `scripts/site_numbers.py` (owner: A) is the engine: merges both `BLOCKS`, fills `docs/index.html` in place, copies `assets/demo.gif` to `docs/assets/demo.gif`, writes a still first frame `docs/assets/demo_still.png` (pillow) for reduced motion. `--check` writes nothing and exits non-zero if: any token or block would change; a key or block is unknown or unused-but-required; the copied GIF differs from the source; any digit in visible text (after stripping tags, tokens, blocks, `<code>`/`<pre>` in section 7, and SVG the figures generate) is not covered by `ALLOWED_LITERALS`; a forbidden word from rule 2 appears.

## Design contract

- Prose column max-width about 720px, body 17–18px, line-height about 1.6, system font stack. Figures and the GIF may go wider (up to about 1000px) and must never overflow a 360px-wide phone: tables scroll inside their own container.
- Light and dark mode via `prefers-color-scheme`, no flash, no JS required. Shared CSS custom properties, used by page and SVGs alike: `--bg`, `--surface`, `--fg`, `--muted`, `--line`, `--mem` (memory on), `--nomem` (no memory), `--other` (other baselines), `--accent` (links). Contrast at least WCAG AA for text in both modes.
- `prefers-reduced-motion: reduce`: no animation or smooth scrolling, and the still PNG is shown in place of the GIF (`<picture>` with a media source), with a text link to the animated version.
- Alt text on every image; SVGs have `role="img"`, `<title>` and `<desc>`. Semantic HTML, one `h1`, skip link, visible focus styles, in-page table of contents.
- If the `dataviz` skill is available to you, load it before drawing any chart.

## Phase 1: three implementers in parallel

**A, skeleton and engine.** Owns `docs/index.html`, `docs/style.css`, optional tiny `docs/site.js`, `docs/.nojekyll`, `docs/assets/`, `scripts/site_numbers.py`, `tests/test_site.py`. Build the full page structure with the eight sections, table of contents, placeholder prose clearly marked `TODO-PROSE`, and placeholder blocks for the diagram and figures. Build the engine against the contract above, tolerant of `scripts/site_registry.py` / `scripts/site_figures.py` not existing yet (use a tiny stub of your own under `tests/` for the engine's unit tests, not the real files). Tests: fill then `--check` passes; a tampered number fails; a stray digit fails; every `src`/`href` that is not `#…` or the placeholder resolves to a file in `docs/`; every `<img>` has alt; no `http://`/`https://` resource is loaded; `docs/` under 2 MB.

**B, prose and numbers.** Owns `site_src/prose/1-hero.html` … `8-footer.html` (HTML fragments: section inner content only, using the token and block syntax), `scripts/site_registry.py`, `site_src/CLAIMS.md` (one line per factual claim: the sentence, its source file and line or table). Voice: plain, concrete, short sentences, second person sparingly, no hype, no em-dash-heavy filler; explain latent, world model, JEPA, planner, probe the first time each appears, in half a sentence. Target about 1,300–1,800 words in total. Section 5 is where the depth goes. Run your registry once and paste every key's current value into `CLAIMS.md` so a reader can check them.

**C, figures.** Owns `site_src/figures/architecture.svg` (hand-written SVG for section 3, about 960 wide viewBox, readable when scaled to 340px: if it cannot be, provide a second stacked layout `architecture_narrow.svg`), `scripts/site_figures.py`, and `site_src/figures/preview.html` (a throwaway page defining the CSS variables in light and dark so you can look at your own work). The diagram shows: flashlight view → encoder → latent; memory written under the agent's grid cell and read from nearby cells; predictor taking recent latents, an action and memory tokens → next latent; planner imagining several futures and scoring them with the key detector; and, visibly marked as "for drawing only", nothing else. Labels must match the README's wording. The memory-gain figure: relative gain by detour bin for the memory model and the no-memory model with 95% intervals where the JSON has them, direct labels, a zero line, colours from the CSS variables only (no hard-coded hex inside the SVG except via `var(--x, fallback)`). All text in the SVGs that is a number comes from the JSON at generation time.

## Phase 2: integration (implementer A, resumed)

Inline B's fragments and C's diagram into `docs/index.html`, wire the real registry and figures, run the generator, make `--check` and the tests pass, then delete nothing of B's or C's sources (the orchestrator decides what is kept). Report page weight and word count.

## Phase 3: orchestrator acceptance

```
uv run python scripts/site_numbers.py --check
uv run pytest -q
```
Serve `docs/` locally and look at screenshots at desktop and phone widths in light and dark mode; open `docs/index.html` from disk; click every internal link.

## Phase 4: independent review (fresh context)

Reads the page against README, RESULTS and DECISIONS; checks every number and claim; reruns the generator and diffs; returns APPROVE or a numbered list of fixes.

## Stretch (only after the core is approved)

A "play it yourself" panel: a JS port of `game/` rules (keyboard and on-screen buttons, flashlight view next to the true map, no model in the browser), with a test that replays seeded action sequences through both the Python game and the JS port (via `node` if installed, otherwise skipped with a stated reason) and compares positions, walls, key and observations.

## Stretch brief (added after the core was approved)

Core review: APPROVE WITH FIXES, then APPROVE after the fix pass. The stretch goes ahead with one implementer, who also closes the reviewer's two remaining should-fix items.

### "Play it yourself" panel

A new section between "Honest notes" and "Run it yourself" (id `play`, added to the contents list): the Dark Room game running in the browser. Left: what the agent sees (the flashlight view). Right: the true map, hidden behind a "show the real room" toggle that is off by default, so the reader feels the problem first. No model in the browser, and the text must say so: this is the game the agent plays, played by you.

- **Rules are a JS port of `game/dark_room.py` and `game/render.py`**: actions, walls, doorway, key pickup with pickup enabled from the start, the 5×5 view, rendering colours, floor gradient, rugs. Read both files completely before writing a line; do not change them.
- **Rooms come from Python, not from a JS random generator.** The Python game draws rooms with numpy's `default_rng`, which a JS port cannot reproduce bit for bit without reimplementing numpy. So `scripts/site_game_levels.py` asks the real game for the full initial state of a fixed list of seeds (about 12, stated in the script) and writes `docs/game_levels.js` (a plain script that assigns one global; `file://` safe, no `fetch`). `scripts/site_numbers.py` fill regenerates it and `--check` fails if it is stale. "New room" cycles through these rooms. Say in the panel's caption that the rooms are a fixed set exported from the Python game.
- **Files:** `docs/game.js` (pure rules + renderer, usable from Node without a DOM: export the step and render functions when `module` exists), `docs/game_ui.js` (canvas, keyboard, buttons), `docs/game_levels.js` (generated), `scripts/site_game_levels.py`, `tests/test_site_game.py`.
- **Parity test (the point of the stretch):** for at least 5 seeds × 3 seeded action sequences of at least 60 steps (including wall bumps, the doorway, stay, and walking onto the key), run the Python game and the JS port (through `node`, which is installed, v24; skip with a stated reason if `node` is missing) and compare at every step: agent position, key picked up or not, done/reward flags as far as the port models them, key visibility, and the full 20×20×3 observation pixel for pixel. Any mismatch fails. The test must fail if a rule in `game.js` is changed (demonstrate with one mutation in your report; do not leave the mutation in).
- **Controls:** arrow keys and WASD only while the panel has focus (never hijack page scrolling otherwise; show a visible focus ring and a "click or tab here to play" hint), on-screen buttons for touch (at least 44px targets), a stay button, "new room", the map toggle, a step counter and a "you found the key in N steps" message. Canvas drawn crisp (`image-rendering: pixelated`), scaled by CSS, never wider than the screen at 360px. Works with JS off in the sense that the rest of the page is unaffected and the panel shows a one-line fallback. `prefers-reduced-motion`: no animation is needed at all; do not add any.
- **Accessibility:** the canvases have `role="img"` and a live text status ("You are in the left room. The key is not in view.") updated each step from game state, so the panel is usable without seeing the canvas.
- **Number rule:** static text in the panel obeys the same no-stray-digit rule; dynamic counters written by JS are fine. Colours in the game canvases are the game's own (they are the game); the panel chrome uses the page's CSS variables and works in light and dark.
- **Weight:** `docs/` stays under 2 MB; no external requests; no trackers; the tests in `tests/test_site.py` that forbid `<script>`-related things must be updated deliberately (local scripts only, no inline event handlers, no `fetch`, no network), not deleted.

### Reviewer's remaining should-fix items

1. `--check` holes: also scan CSS `content:` strings (inline `<style>` and `docs/style.css`), the attributes `value`, `placeholder`, `aria-description`, and treat Unicode digit-like characters (categories Nd, No, Nl, including superscripts and fullwidth) as digits. Add a test per case.
2. Ablation table: the MLP probe value under the linear one is styled like the task table's confidence interval and reads as one. Label both values or give them equal weight (e.g. two sub-columns, or "linear 0.56 · MLP 0.61"), still fitting 360px without sideways scroll.
