"""M7 tests: the project page engine (scripts/site_numbers.py) and the page in docs/.

Engine tests use the stand-in registry and figures under tests/site_stub/, never the
real scripts/site_registry.py or scripts/site_figures.py, so they pass on their own."""

import importlib.util
import os
import re
import shutil
from html.parser import HTMLParser

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
STUB = os.path.join(ROOT, "tests", "site_stub")
STUB_REG = os.path.join(STUB, "registry.py")
STUB_FIG = os.path.join(STUB, "figures.py")
GIF = os.path.join(ROOT, "assets", "demo.gif")

_spec = importlib.util.spec_from_file_location("site_numbers", os.path.join(ROOT, "scripts", "site_numbers.py"))
sn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sn)


def make_site(tmp_path, page=os.path.join(STUB, "page.html")):
    d = tmp_path / "docs"
    d.mkdir()
    shutil.copyfile(page, d / "index.html")
    return d


def run(d, check, **kw):
    msgs = []
    kw.setdefault("registry", STUB_REG)
    kw.setdefault("figures", STUB_FIG)
    kw.setdefault("gif", GIF)
    code = sn.run(str(d), check=check, out=msgs.append, **kw)
    return code, "\n".join(msgs)


def filled(tmp_path, **kw):
    d = make_site(tmp_path, **({"page": kw.pop("page")} if "page" in kw else {}))
    code, msg = run(d, check=False, **kw)
    assert code == 0, msg
    return d


def edit(d, old, new, count=1):
    p = d / "index.html"
    s = p.read_text()
    assert old in s, old
    p.write_text(s.replace(old, new, count))


# --------------------------------------------------------------------------- fill and check


def test_fill_then_check_passes(tmp_path):
    d = filled(tmp_path)
    s = (d / "index.html").read_text()
    assert "<!--n:succ_on-->86%<!--/n-->" in s
    assert "<!--n:n_episodes-->300<!--/n-->" in s
    assert "Picked by a fixed rule" in s and "<svg" in s and "<table>" in s
    assert sn.same_bytes(GIF, str(d / "assets" / "demo.gif"))
    assert sn.still_matches(GIF, str(d / "assets" / "demo_still.png"))
    code, msg = run(d, check=True)
    assert code == 0, msg
    assert "check passed" in msg


def test_fill_is_idempotent(tmp_path):
    d = filled(tmp_path)
    before = (d / "index.html").read_text()
    code, msg = run(d, check=False)
    assert code == 0, msg
    assert (d / "index.html").read_text() == before


def test_check_writes_nothing(tmp_path):
    d = make_site(tmp_path)
    before = (d / "index.html").read_text()
    code, _ = run(d, check=True)
    assert code == 1  # stale tokens and no GIF copied yet
    assert (d / "index.html").read_text() == before
    assert not (d / "assets").exists()


def test_tampered_number_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, "<!--n:succ_on-->86%<!--/n-->", "<!--n:succ_on-->87%<!--/n-->")
    code, msg = run(d, check=True)
    assert code == 1
    assert "1 inline number(s)" in msg


def test_tampered_block_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, "86% [82%, 89%]", "88% [82%, 89%]")
    code, msg = run(d, check=True)
    assert code == 1
    assert "1 block(s) would change" in msg


@pytest.mark.parametrize("old,new", [
    ("(see D1).", "(see D1), in 12 rooms."),                      # bare digit in prose
    ('alt="The agent in a dark room"', 'alt="The agent in room 7"'),  # digit in alt text
    ("<code>python -m demo.run</code>", "<code>python -m demo.run --seed 3</code>"),  # code outside the run section
    ("(see D1).", "(see D17)."),                                   # allowed literal does not cover a longer one
    ("an <b>8</b> GB", "a <b>128</b> GB"),                         # nor a number that merely ends in it
    ("<title>Stub page</title>", "<title>Stub page 2</title>"),    # the document title is visible text
])
def test_stray_digit_fails(tmp_path, old, new):
    d = filled(tmp_path)
    edit(d, old, new)
    code, msg = run(d, check=True)
    assert code == 1
    assert "digit in visible text" in msg


def test_digits_that_are_allowed(tmp_path):
    """Generated values, allowed literals (also split by inline tags or written as entities),
    shell commands in the run section, scripts, styles and comments do not trip the scan."""
    d = filled(tmp_path)
    text = sn.visible_text((d / "index.html").read_text())
    assert "5×5" in text and "8 GB" in text
    assert "1200000" not in text and "12345" not in text and "42px" not in text
    assert "86%" not in text and "77%" not in text  # generated tokens and blocks are stripped
    edit(d, "</main>", "<!-- a comment with 99 in it --></main>")
    code, msg = run(d, check=True)
    assert code == 0, msg


# Reviewer should-fix 1: holes in the digit scan.
@pytest.mark.parametrize("old,new", [
    ("(see D1).", "(see D1). Squared: x\u00b2."),                          # superscript two (No)
    ("(see D1).", "(see D1). In room \uff17."),                            # fullwidth seven (Nd)
    ("(see D1).", "(see D1). Chapter \u216b."),                            # Roman numeral twelve (Nl)
    ("(see D1).", "(see D1). Half: \u00bd."),                              # vulgar fraction (No)
    ("(see D1).", "(see D1). Circled \u2462."),                            # circled three (No)
    ("(see D1).", "(see D1). Arabic-Indic \u0663."),                       # Arabic-Indic three (Nd)
    ("(see D1).", '(see D1). <input value="12 rooms">'),                   # value attribute
    ("(see D1).", '(see D1). <input placeholder="seed 7">'),               # placeholder attribute
    ("(see D1).", '(see D1). <span aria-description="room 4">x</span>'),   # aria-description
    ("(see D1).", "(see D1). <noscript>Needs JavaScript, version 6.</noscript>"),  # noscript is shown without JS
    ("(see D1).", '(see D1).</p><ol start="3"><li>a step</li></ol><p>'),       # list numbering start
    ("(see D1).", '(see D1).</p><ol><li value="4">a step</li></ol><p>'),       # list item number
    ("(see D1).", '(see D1). <span aria-roledescription="slide 2">x</span>'),  # any aria-* attribute
    ("(see D1).", '(see D1). <span role="meter" aria-valuetext="86 percent">x</span>'),
    ("(see D1).", '(see D1). <select><option label="seed 5">a</option></select>'),  # label attribute
    ("</head>", '<meta name="description" content="Finds the key 86 times in a hundred"></head>'),
    ("</head>", '<meta property="og:title" content="Dark Room in 3 steps"></head>'),
])
def test_stray_digit_holes_closed(tmp_path, old, new):
    d = filled(tmp_path)
    edit(d, old, new)
    code, msg = run(d, check=True)
    assert code == 1, msg
    assert "digit in visible text" in msg


@pytest.mark.parametrize("css", [
    'p::after { content: "7 rooms"; }',                 # plain digit
    "p::after { content: '\\37 rooms'; }",           # CSS escape for 7
    'p::before { content: "a;b" " \u00b2"; }',         # superscript, after a ; inside a string
    'p::before { CONTENT : "x" counter(n) "3"; }',      # any case, several strings
])
def test_css_content_digit_fails(tmp_path, css):
    """CSS content: strings are shown on the page: scanned in docs/*.css and inline <style>."""
    d = filled(tmp_path)
    (d / "style.css").write_text("body { margin: 0; }\n" + css + "\n")
    code, msg = run(d, check=True)
    assert code == 1 and "digit in CSS content: string in style.css" in msg, msg
    (d / "style.css").write_text("body { margin: 0; }\n")
    assert run(d, check=True)[0] == 0
    edit(d, "</head>", f"<style>{css}</style></head>")
    code, msg = run(d, check=True)
    assert code == 1 and "digit in CSS content: string in inline <style>" in msg, msg


@pytest.mark.parametrize("css,what", [
    ("ol { counter-reset: list-item 5; }", "counter-reset with a digit"),
    ("li { counter-set: n 2; }", "counter-set with a digit"),
    ("li { COUNTER-INCREMENT: n 10; }", "counter-increment with a digit"),
    ("li::before { content: counter(n) \". \"; }", "content: uses counter()"),
    ("li::before { content: counters(n, \".\"); }", "content: uses counters()"),
    ("a::after { content: \" (\" attr(data-n) \")\"; }", "content: uses attr()"),
])
def test_css_generated_text_fails(tmp_path, css, what):
    """CSS that shows text the scan cannot read: counters set with digits, content from attr()/counter()."""
    d = filled(tmp_path)
    (d / "style.css").write_text(css + "\n")
    code, msg = run(d, check=True)
    assert code == 1 and "shows text the digit scan cannot read" in msg and what in msg, msg
    (d / "style.css").write_text("")
    assert run(d, check=True)[0] == 0
    edit(d, "</head>", f"<style>{css}</style></head>")
    code, msg = run(d, check=True)
    assert code == 1 and "in inline <style>" in msg and what in msg, msg


def test_counter_in_style_attribute_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, "(see D1).", '(see D1).</p><ol style="counter-reset: list-item 9"><li>a</li></ol><p>')
    code, msg = run(d, check=True)
    assert code == 1 and "style attribute" in msg and "counter-reset with a digit" in msg, msg


def test_css_counters_without_digits_pass(tmp_path):
    d = filled(tmp_path)
    (d / "style.css").write_text('ol { counter-reset: item; } li { counter-increment: item; }\n'
                                 'q::before { content: "attr(x) and counter(y) as plain words"; }\n')
    code, msg = run(d, check=True)
    assert code == 0, msg


def test_css_without_digits_in_content_passes(tmp_path):
    d = filled(tmp_path)
    (d / "style.css").write_text('a { width: 12px; } /* content: "9" */ p::before { content: ""; }\n'
                                 'q::before { content: "\\201C"; } .x { --content: "5"; }\n')
    code, msg = run(d, check=True)
    assert code == 0, msg
    assert sn.css_content_text('q::before { content: "\\201C" attr(x) "a\\"b"; }') == "\u201c\na\"b"


def test_unicode_digits_helper():
    for ch in "0\u00b2\uff11\u216b\u00bd\u0663":
        assert sn.has_digit(ch), repr(ch)
    for ch in "x\u00d7\u2212%":
        assert not sn.has_digit(ch), repr(ch)


def test_game_levels_generated_and_checked(tmp_path):
    """docs/game_levels.js is written by fill from the Python game; check fails when missing or stale."""
    d = filled(tmp_path)
    lv = d / "game_levels.js"
    assert lv.exists() and "var DARK_ROOM_LEVELS" in lv.read_text()
    lv.write_text(lv.read_text().replace('"seed":0,', '"seed":0, ', 1))
    code, msg = run(d, check=True)
    assert code == 1 and "game_levels.js is missing or stale" in msg
    lv.unlink()
    code, msg = run(d, check=True)
    assert code == 1 and "game_levels.js is missing or stale" in msg
    assert run(d, check=False)[0] == 0 and run(d, check=True)[0] == 0


def test_stray_digit_found_by_fill_too(tmp_path):
    d = make_site(tmp_path)
    edit(d, "(see D1).", "(see D1), in 12 rooms.")
    code, msg = run(d, check=False)
    assert code == 1 and "digit in visible text" in msg


@pytest.mark.parametrize("phrase", [
    "the first-ever world model that remembers", "the world's first memory agent", "a first of its kind result",
    "we were the first to try", "the First model to do this", "a first world model", "our first results",
    "a breakthrough", "state-of-the-art", "state of the art", "a novel method",
])
def test_forbidden_word_fails(tmp_path, phrase):
    d = filled(tmp_path)
    edit(d, "(see D1).", f"(see D1). It is {phrase}.")
    code, msg = run(d, check=True)
    assert code == 1
    assert "forbidden word" in msg


def test_descriptive_first_and_whole_words_pass(tmp_path):
    d = filled(tmp_path)
    edit(d, "(see D1).", "(see D1). The first-visit error, the first test episode, the first step, firstly, "
                         "novelty and thirsty are all fine.")
    code, msg = run(d, check=True)
    assert code == 0, msg


def test_forbidden_word_in_generated_block_fails(tmp_path):
    p = tmp_path / "reg.py"
    p.write_text(open(STUB_REG).read().replace("Picked by a fixed rule", "A breakthrough picked by a fixed rule"))
    d = make_site(tmp_path)
    code, msg = run(d, check=False, registry=str(p))
    assert code == 1 and "forbidden word" in msg


def test_unknown_key_fails(tmp_path):
    d = make_site(tmp_path)
    edit(d, "<!--n:params-->old<!--/n-->", "<!--n:no_such_key-->old<!--/n-->")
    code, msg = run(d, check=False)
    assert code == 1 and "unknown number 'no_such_key'" in msg
    assert "<!--n:no_such_key-->old" in (d / "index.html").read_text()  # nothing written


def test_unknown_block_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, "</main>", "<!-- BEGIN GENERATED: nope -->\n<!-- END GENERATED: nope -->\n</main>")
    code, msg = run(d, check=True)
    assert code == 1 and "unknown block 'nope'" in msg


def test_unused_registry_block_fails(tmp_path):
    d = filled(tmp_path)
    s = (d / "index.html").read_text()
    s = re.sub(r"<!-- BEGIN GENERATED: task_table -->.*?<!-- END GENERATED: task_table -->", "", s, flags=re.S)
    (d / "index.html").write_text(s)
    code, msg = run(d, check=True)
    assert code == 1
    assert "'task_table' is defined in the registry but never used" in msg
    assert "required block 'task_table' is not on the page" in msg


def test_malformed_token_and_block_fail(tmp_path):
    d = filled(tmp_path)
    edit(d, "<!--n:params-->780,299<!--/n-->", "<!--n:params-->780,299")
    code, msg = run(d, check=True)
    assert code == 1 and "malformed inline number tokens" in msg
    (tmp_path / "b").mkdir()
    d2 = make_site(tmp_path / "b")
    edit(d2, "<!-- END GENERATED: gif_caption -->", "")
    code, msg = run(d2, check=True)
    assert code == 1 and "malformed generated blocks" in msg


def test_gif_and_still_must_match_source(tmp_path):
    d = filled(tmp_path)
    gif = d / "assets" / "demo.gif"
    gif.write_bytes(gif.read_bytes() + b"\0")
    code, msg = run(d, check=True)
    assert code == 1 and "differs from" in msg
    shutil.copyfile(GIF, gif)
    from PIL import Image
    png = d / "assets" / "demo_still.png"
    im = Image.open(png).convert("RGB")
    im.putpixel((0, 0), (255, 0, 255))
    im.save(png)
    code, msg = run(d, check=True)
    assert code == 1 and "first frame" in msg
    code, msg = run(d, check=False)  # fill repairs both
    assert code == 0, msg
    assert run(d, check=True)[0] == 0


def test_todo_marker_fails_unless_allowed(tmp_path):
    d = filled(tmp_path)
    edit(d, "</main>", "<p>TODO-PROSE</p></main>")
    code, msg = run(d, check=True)
    assert code == 1 and "TODO-PROSE" in msg
    assert run(d, check=True, allow_todo=True)[0] == 0


def test_missing_registry_is_reported_not_crashed(tmp_path):
    reg = sn.Registry.load(str(tmp_path / "none.py"), str(tmp_path / "nofig.py"))
    assert reg.numbers == {} and reg.blocks == {}
    assert any("registry not found" in n for n in reg.notes)
    assert any("figures not found" in n for n in reg.notes)
    d = make_site(tmp_path)
    code, msg = run(d, check=True, registry=str(tmp_path / "none.py"), figures=str(tmp_path / "nofig.py"))
    assert code == 1 and "registry not found" in msg


def test_bad_allowed_literal_is_reported(tmp_path):
    p = tmp_path / "reg.py"
    p.write_text(open(STUB_REG).read() + "\nALLOWED_LITERALS += [('GB', 'no digit'), ('9', '')]\n")
    reg = sn.Registry.load(str(p), STUB_FIG)
    assert any("has no digit" in n for n in reg.notes)
    assert any("non-empty" in n for n in reg.notes)


def test_unused_number_key_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, " and <!--n:params-->780,299<!--/n--> parameters", "")
    code, msg = run(d, check=True)
    assert code == 1 and "NUMBERS key 'params' is defined in the registry but never used" in msg


def test_unused_allowed_literal_fails(tmp_path):
    d = filled(tmp_path)
    edit(d, " (see D1).", ".")
    code, msg = run(d, check=True)
    assert code == 1 and "ALLOWED_LITERALS entry 'D1' is never used" in msg


def test_allowed_literal_equal_to_a_result_fails(tmp_path):
    """A result value can never be allowlisted as a structural constant."""
    p = tmp_path / "reg.py"
    p.write_text(open(STUB_REG).read() + "\nALLOWED_LITERALS += [('86%', 'pretend constant')]\n")
    reg = sn.Registry.load(str(p), STUB_FIG)
    assert any("'86%' equals the value of NUMBERS key(s) succ_on" in n for n in reg.notes)
    d = filled(tmp_path)
    edit(d, "(see D1).", "(see D1). It worked 86% of the time.")
    code, msg = run(d, check=True, registry=str(p))
    assert code == 1 and "equals the value of NUMBERS key(s) succ_on" in msg


REAL_REG = os.path.join(ROOT, "scripts", "site_registry.py")
REAL_FIG = os.path.join(ROOT, "scripts", "site_figures.py")


def test_reviewer_tamper_hand_typed_result_fails(tmp_path):
    """The M7 review's tamper: the fine-tune's error drop typed by hand instead of generated.

    With the phrase-form allowlist ("15% of the time") the bare "15%" is a stray digit, and the
    now-unused key is an error too. With the old bare "15%" allowlist entry the loader refuses it."""
    d = make_site(tmp_path, page=os.path.join(DOCS, "index.html"))
    s = (d / "index.html").read_text()
    m = re.search(r"<!--n:ft_mse_drop-->(.*?)<!--/n-->", s)
    assert m, "the page no longer quotes ft_mse_drop; update this test"
    (d / "index.html").write_text(s.replace(m.group(0), m.group(1)))
    shutil.copytree(os.path.join(DOCS, "assets"), d / "assets")
    code, msg = run(d, check=True, registry=REAL_REG, figures=REAL_FIG)
    assert code == 1
    assert "digit in visible text" in msg and "'ft_mse_drop' is defined in the registry but never used" in msg
    old = tmp_path / "old_reg.py"
    src = open(REAL_REG).read()
    root_line = "ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
    assert root_line in src
    old.write_text(src.replace(root_line, f"ROOT = {ROOT!r}").replace('("15% of the time",', f'("{m.group(1)}",'))
    reg = sn.Registry.load(str(old), REAL_FIG)
    assert any("equals the value of NUMBERS key(s)" in n and "ft_mse_drop" in n for n in reg.notes)


def test_real_page_check_in_place():
    """The orchestrator's acceptance command on the real page, registry and figures."""
    msgs = []
    code = sn.run(check=True, out=msgs.append)
    assert code == 0, "\n".join(msgs)


# --------------------------------------------------------------------------- the page in docs/


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []  # (tag, attrs dict)
        self.ids = set()
        self.svg_children = []  # tags directly inside an <svg>
        self._depth = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if "id" in a:
            self.ids.add(a["id"])
        if self._depth and self._depth[-1] == "svg":
            self.svg_children.append((len(self.tags) - 1, tag))
        if tag not in sn.VOID:
            self._depth.append(tag)

    def handle_endtag(self, tag):
        if tag in self._depth:
            while self._depth and self._depth.pop() != tag:
                pass


@pytest.fixture(scope="module")
def page():
    p = _Page()
    p.feed(open(os.path.join(DOCS, "index.html"), encoding="utf-8").read())
    return p


def _urls(page):
    for tag, a in page.tags:
        for k in ("src", "href"):
            if a.get(k) is not None:
                yield tag, k, a[k]
        if a.get("srcset"):
            for part in a["srcset"].split(","):
                yield tag, "srcset", part.strip().split()[0]


def test_every_local_reference_resolves(page):
    for tag, k, url in _urls(page):
        if url.startswith("#"):
            assert url[1:] in page.ids, f"<{tag} {k}={url!r}> points to a missing id"
            continue
        if url.startswith("data:"):
            continue
        assert not re.match(r"^[a-z]+:|^//", url, re.I), f"<{tag} {k}={url!r}> is not a local file"
        path = os.path.normpath(os.path.join(DOCS, url.split("#")[0].split("?")[0]))
        assert path.startswith(DOCS + os.sep), f"{url!r} leaves docs/"
        assert os.path.isfile(path), f"<{tag} {k}={url!r}> does not resolve to a file in docs/"


def test_no_remote_resources():
    for root, _, files in os.walk(DOCS):
        for f in files:
            if f.endswith((".html", ".css", ".js", ".svg")):
                s = open(os.path.join(root, f), encoding="utf-8").read()
                assert not re.search(r"(src|href|srcset|url)\s*[=(]\s*[\"']?\s*(https?:)?//", s, re.I), f
                assert not re.search(r"@import|fetch\(|XMLHttpRequest|<iframe", s, re.I), f
                # The play panel's scripts may not reach the network or store anything either.
                assert not re.search(r"\bfetch\b|WebSocket|EventSource|sendBeacon|importScripts|\bimport\s*\(|"
                                     r"\beval\s*\(|new\s+Function|localStorage|sessionStorage|indexedDB|"
                                     r"document\.cookie|https?:", s if f.endswith(".js") else "", re.I), f


# The only scripts allowed on the page: the three local files of the "Play it yourself" panel.
ALLOWED_SCRIPTS = ["game_levels.js", "game.js", "game_ui.js"]


def test_scripts_are_local_files_only(page):
    html = open(os.path.join(DOCS, "index.html"), encoding="utf-8").read()
    scripts = [a for t, a in page.tags if t == "script"]
    assert [a.get("src") for a in scripts] == ALLOWED_SCRIPTS
    for a in scripts:
        assert set(a) == {"src"}, f"unexpected script attributes {a}"
    # No inline script bodies, no inline event handlers, no javascript: URLs.
    assert all(not body.strip() for body in re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.S | re.I))
    for t, a in page.tags:
        on = [k for k in a if k.lower().startswith("on")]
        assert not on, f"inline event handler {on} on <{t}>"
        for k, v in a.items():
            assert not (v or "").strip().lower().startswith("javascript:"), f"<{t} {k}={v!r}>"
    js = sorted(f for f in os.listdir(DOCS) if f.endswith(".js"))
    assert js == sorted(ALLOWED_SCRIPTS), f"unexpected script files in docs/: {js}"


def test_images_have_alt_and_svgs_are_labelled(page):
    imgs = [a for t, a in page.tags if t == "img"]
    assert imgs
    for a in imgs:
        assert (a.get("alt") or "").strip(), f"<img src={a.get('src')!r}> has no alt text"
    for i, (t, a) in enumerate(page.tags):
        if t == "svg":
            assert a.get("role") == "img", "inline <svg> needs role=img"
            kids = {tag for j, tag in page.svg_children if j > i}
            assert "title" in kids and "desc" in kids, "inline <svg> needs <title> and <desc>"


def test_page_structure(page):
    tags = [t for t, _ in page.tags]
    assert tags.count("h1") == 1
    for sid in ("top", "problem", "how", "results", "learned", "notes", "play", "run", "main"):
        assert sid in page.ids, sid
    assert "footer" in tags and "nav" in tags
    skip = [a for t, a in page.tags if t == "a" and "skip-link" in (a.get("class") or "")]
    assert skip and skip[0]["href"] == "#main"
    sources = [a for t, a in page.tags if t == "source"]
    assert any(a.get("media") == "(prefers-reduced-motion: reduce)" and a.get("srcset", "").endswith(".png")
               for a in sources)
    html = open(os.path.join(DOCS, "index.html"), encoding="utf-8").read()
    assert 'data-placeholder="research-write-up"' in html
    assert os.path.isfile(os.path.join(DOCS, ".nojekyll"))


def test_css_tokens_light_and_dark():
    css = open(os.path.join(DOCS, "style.css"), encoding="utf-8").read()
    dark = css[css.index("prefers-color-scheme: dark"):]
    for v in ("--bg", "--surface", "--fg", "--muted", "--line", "--mem", "--nomem", "--other", "--accent"):
        assert re.search(rf"{v}\s*:", css), v
        assert re.search(rf"{v}\s*:", dark), f"{v} not redefined for dark mode"
    assert "prefers-reduced-motion: reduce" in css


def test_docs_under_two_megabytes():
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(DOCS) for f in fs)
    assert total < 2 * 1024 * 1024, f"docs/ is {total} bytes"
