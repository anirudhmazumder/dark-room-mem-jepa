"""Stand-in for scripts/site_figures.py, used only by tests/test_site.py."""

BLOCKS = {
    "fig_memory_gain": lambda: ('<svg viewBox="0 0 200 100" role="img" aria-labelledby="t d">'
                                '<title id="t">Memory gain by detour</title><desc id="d">Stub figure.</desc>'
                                '<text x="10" y="20" fill="var(--fg, #000)">77%</text>'
                                '<text x="10" y="40">3-5 steps</text></svg>'),
    "fig_architecture": lambda: ('<svg viewBox="0 0 200 100" role="img" aria-labelledby="a b">'
                                 '<title id="a">How the brain works</title><desc id="b">Stub diagram.</desc>'
                                 '<text x="10" y="20">Encoder</text></svg>'),
}
