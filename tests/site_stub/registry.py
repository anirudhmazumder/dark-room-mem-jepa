"""Stand-in for scripts/site_registry.py, used only by tests/test_site.py.

Values are fixed strings (the real registry computes them from results/*.json)."""

NUMBERS = {
    "succ_on": lambda: "86%",
    "succ_none": lambda: "35%",
    "n_episodes": lambda: "300",
    "params": lambda: "780,299",
}

BLOCKS = {
    "gif_caption": lambda: "<span>Picked by a fixed rule over 300 test episodes.</span>",
    "task_table": lambda: ("<table><thead><tr><th>agent</th><th class=\"num\">reached the key</th></tr></thead>"
                           "<tbody><tr class=\"row-mem\"><th>memory on</th><td class=\"num\">86% [82%, 89%]</td></tr>"
                           "<tr class=\"row-nomem\"><th>memory off</th><td class=\"num\">35% [30%, 41%]</td></tr>"
                           "</tbody></table>"),
}

ALLOWED_LITERALS = [
    ("5×5", "game/dark_room.py view size"),
    ("8 GB", "CLAUDE.md hardware budget"),
    ("D1", "DECISIONS.md D1 (test of literal boundaries)"),
]
