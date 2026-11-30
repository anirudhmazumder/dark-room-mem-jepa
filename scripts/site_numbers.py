"""Fill the numbers and generated blocks in docs/index.html from results/*.json.

    python scripts/site_numbers.py            # rewrite docs/index.html in place, copy the GIF, write the still
    python scripts/site_numbers.py --check    # write nothing; exit 1 if anything is stale or not allowed

The page never contains a hand-typed result number. Two kinds of generated text:

* inline numbers ``<!--n:KEY-->86%<!--/n-->``: the text between the comments is
  replaced by ``NUMBERS[KEY]()`` from ``scripts/site_registry.py``;
* blocks ``<!-- BEGIN GENERATED: NAME -->`` ... ``<!-- END GENERATED: NAME -->``:
  the body is replaced by ``BLOCKS[NAME]()`` from ``scripts/site_registry.py``
  merged with ``scripts/site_figures.py``.

Both registry files are imported lazily from their paths, so this engine runs (and
reports what is missing) before they exist.

``--check`` fails (exit 1) when:

1. any token or block would change if the page were filled now;
2. a token key or block name is not in the registry, a token or block is
   malformed (unclosed), a registry block or ``NUMBERS`` key is never used on the
   page, or one of ``REQUIRED_BLOCKS`` is missing from the page;
3. ``docs/assets/demo.gif`` is not byte-identical to ``assets/demo.gif``, or
   ``docs/assets/demo_still.png`` is missing or does not show the GIF's first frame;
4. a digit appears in visible text that is not covered by ``ALLOWED_LITERALS``
   (see ``visible_text`` and ``shown_attrs`` for exactly what counts as visible, and
   ``css_content_text`` for the CSS ``content:`` strings, which count too), or CSS
   generates text the scan cannot read (``css_display_problems``: ``content:`` with
   ``attr()``/``counter()``, or a ``counter-*`` property set with a digit). A digit is any character of
   Unicode category Nd, No or Nl, so superscripts, fullwidth digits, fractions and
   Roman numerals count as well as 0-9; an allowed literal
   is never used on the page; or an allowed literal is exactly equal to a
   ``NUMBERS`` value (a result must never pass as a structural constant, so
   allow the phrase, e.g. "15% of the time", not the bare "15%");
5. a forbidden word or phrase (``FORBIDDEN``, from rule 2 of plans/m7-site.md)
   appears anywhere in the visible text, generated blocks and numbers included.
   Whole words, case-insensitive: ``breakthrough(s)``, ``state of the art`` /
   ``state-of-the-art``, ``novel``, and "first" only where it claims priority:
   ``first-ever`` / ``first ever``, ``world's first``, ``first of its kind``, and
   ``first`` directly followed by ``to`` or by ``model``, ``system``, ``work``,
   ``method``, ``demonstration``, ``result``, ``agent`` or ``world model`` (plural
   allowed). Descriptive uses such as "first-visit error" or "the first test
   episode" are fine;
6. a ``TODO-`` placeholder marker is still on the page (unless ``--allow-todo``);
7. ``docs/game_levels.js`` (the rooms of the "Play it yourself" panel) is missing or
   differs from what ``scripts/site_game_levels.py`` exports from the Python game now.
   Fill regenerates it;
8. a URL on the page points outside ``docs/`` other than through the one allowed form
   (see ``external_link_problems``): a plain ``<a href>`` to ``REPO_URL`` itself or to
   ``REPO_URL/blob/main/<file>`` (a file tracked by git, per ``git ls-files``) /
   ``REPO_URL/tree/main/<dir>`` (a prefix of at least one tracked file). Nothing may be
   loaded from any external host (``src``, ``srcset``, ``<link href>`` and the like stay
   local), and no CSS ``url(...)`` (inline ``style=""``, ``<style>``, ``docs/*.css``) may be
   external. URLs are normalised as a browser does before they are judged
   (``browser_url``: character references decoded, tab/newline/CR removed, surrounding
   spaces and control characters stripped, backslashes read as slashes), so
   ``ht&#x09;tps://…`` and ``\\\\host`` are external too;
9. a local ``href``/``src``/``srcset`` (not ``#…``, not ``data:``) does not resolve to a
   file inside ``docs/`` (``local_ref_problems``), e.g. ``../RESULTS.md``, which GitHub
   Pages cannot serve.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import sys
import unicodedata
from html.parser import HTMLParser
from typing import Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DEFAULT_DOCS = os.path.join(ROOT, "docs")
DEFAULT_REGISTRY = os.path.join(ROOT, "scripts", "site_registry.py")
DEFAULT_FIGURES = os.path.join(ROOT, "scripts", "site_figures.py")
DEFAULT_GIF = os.path.join(ROOT, "assets", "demo.gif")
DEFAULT_LEVELS = os.path.join(ROOT, "scripts", "site_game_levels.py")
LEVELS_JS = "game_levels.js"

# The public repository. GitHub Pages serves only docs/, so a reader who clicks a reference to
# RESULTS.md, DECISIONS.md, results/, scripts/ or tests/ must land here. The only external
# link target the page may use (see ``external_link_problems``); nothing is ever loaded from it.
REPO_URL = "https://github.com/anirudhmazumder/dark-room-mem-jepa"

# Blocks the page structure needs: the GIF caption (hero), the architecture diagram
# (how it works), the task-success table and the memory-gain figure (results).
REQUIRED_BLOCKS = ("gif_caption", "task_table", "fig_memory_gain", "fig_architecture")

# Section whose <code>/<pre> content is exempt from the digit scan (shell commands).
CODE_EXEMPT_SECTION = "run"

TOKEN_RE = re.compile(r"<!--n:([A-Za-z0-9_.-]+)-->(.*?)<!--/n-->", re.S)
TOKEN_OPEN_RE = re.compile(r"<!--n:")
TOKEN_CLOSE_RE = re.compile(r"<!--/n-->")
BLOCK_RE = re.compile(r"(<!-- BEGIN GENERATED: ([A-Za-z0-9_.-]+) -->)(.*?)(<!-- END GENERATED: \2 -->)", re.S)
BLOCK_OPEN_RE = re.compile(r"<!-- BEGIN GENERATED: ([A-Za-z0-9_.-]+) -->")
BLOCK_CLOSE_RE = re.compile(r"<!-- END GENERATED: ([A-Za-z0-9_.-]+) -->")
TODO_RE = re.compile(r"TODO-[A-Z]+")

# Rule 2 of plans/m7-site.md. Whole words, case-insensitive. "first" only as a priority claim.
_PRIORITY_NOUNS = r"(?:world[\s-]+models?|models?|systems?|works?|methods?|demonstrations?|results?|agents?)"
FORBIDDEN = {
    "first (priority claim)": (r"\bfirst[\s-]+ever\b|\bworld[\u2019']s\s+first\b|\bfirst[\s-]+of[\s-]+its[\s-]+kind\b"
                               r"|\bfirst\s+to\b|\bfirst\s+" + _PRIORITY_NOUNS + r"\b"),
    "breakthrough": r"\bbreakthroughs?\b",
    "state of the art": r"\bstate[\s-]+of[\s-]+the[\s-]+art\b",
    "novel": r"\bnovel\b",
}

# Elements that start a new line of visible text (so "Step" + "2" in two cells never merge).
BLOCK_LEVEL = {
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "details", "div", "dl", "dt",
    "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li",
    "main", "nav", "ol", "p", "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead",
    "tr", "ul", "title", "desc", "text", "tspan", "option", "label", "picture", "img",
}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
# Never visible. (<noscript> is not here: readers without JavaScript see it.)
HIDDEN = {"script", "style", "template"}
# Attributes whose values are read out or shown (alt text, tooltips, labels, form text, list numbering).
# Every ``aria-*`` attribute is read too (see ``shown_attrs``), as are ``start`` on ``<ol>`` and the
# ``content`` of ``<meta>`` descriptions and titles (shown in search results and link previews).
TEXT_ATTRS = ("alt", "title", "aria-label", "aria-description", "value", "placeholder", "label")
META_TEXT = {"description", "og:description", "og:title", "twitter:description", "twitter:title"}


def shown_attrs(tag: str, attrs) -> list[str]:
    """Attribute values of one start tag that are shown or read out (see ``TEXT_ATTRS``)."""
    a = dict(attrs)
    out = []
    for k, v in attrs:
        if not v:
            continue
        if k in TEXT_ATTRS or k.startswith("aria-") or (tag == "ol" and k == "start"):
            out.append(v)
        elif tag == "meta" and k == "content" and (a.get("name") in META_TEXT or a.get("property") in META_TEXT):
            out.append(v)
    return out
# Unicode categories that count as digits: decimal (0-9, fullwidth, other scripts),
# other numbers (superscripts, fractions, circled) and letter numbers (Roman numerals).
DIGIT_CATEGORIES = ("Nd", "No", "Nl")


def has_digit(s: str) -> bool:
    """True if ``s`` contains any digit-like character (see ``DIGIT_CATEGORIES``)."""
    return any(unicodedata.category(ch) in DIGIT_CATEGORIES for ch in s)


# --------------------------------------------------------------------------- registry


def _load_module(path: str, name: str):
    if not path or not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Registry:
    """NUMBERS, BLOCKS and ALLOWED_LITERALS merged from the registry and figures modules."""

    def __init__(self, numbers=None, blocks=None, allowed=None, notes=None):
        self.numbers: dict[str, Callable[[], str]] = dict(numbers or {})
        self.blocks: dict[str, Callable[[], str]] = dict(blocks or {})
        self.allowed: list[tuple[str, str]] = list(allowed or [])
        self.notes: list[str] = list(notes or [])  # problems found while loading

    @classmethod
    def load(cls, registry_path: str = DEFAULT_REGISTRY, figures_path: str = DEFAULT_FIGURES) -> "Registry":
        reg = cls()
        r = _load_module(registry_path, "_site_registry")
        f = _load_module(figures_path, "_site_figures")
        if r is None:
            reg.notes.append(f"registry not found: {registry_path} (NUMBERS, BLOCKS, ALLOWED_LITERALS empty)")
        else:
            reg.numbers.update(getattr(r, "NUMBERS", {}))
            reg.blocks.update(getattr(r, "BLOCKS", {}))
            reg.allowed.extend(getattr(r, "ALLOWED_LITERALS", []))
        if f is None:
            reg.notes.append(f"figures not found: {figures_path} (figure BLOCKS empty)")
        else:
            fb = getattr(f, "BLOCKS", {})
            clash = sorted(set(fb) & set(reg.blocks))
            if clash:
                reg.notes.append(f"block names defined in both registry and figures: {', '.join(clash)}")
            reg.blocks.update(fb)
        for i, item in enumerate(reg.allowed):
            if not (isinstance(item, tuple) and len(item) == 2 and all(isinstance(s, str) and s.strip() for s in item)):
                reg.notes.append(f"ALLOWED_LITERALS[{i}] must be (text, source) with both non-empty: {item!r}")
            elif not has_digit(item[0]):
                reg.notes.append(f"ALLOWED_LITERALS[{i}] {item[0]!r} has no digit, so it is not needed")
        values = {}
        for k, f in reg.numbers.items():
            try:
                values.setdefault(f(), []).append(k)
            except Exception:  # noqa: BLE001 - reported again by fill()
                pass
        for item in reg.allowed:
            if isinstance(item, tuple) and item and item[0] in values:
                reg.notes.append(f"ALLOWED_LITERALS entry {item[0]!r} equals the value of NUMBERS key(s) "
                                 f"{', '.join(values[item[0]])}: allow a longer phrase, never a bare result")
        return reg


# --------------------------------------------------------------------------- fill


def fill(html: str, reg: Registry) -> tuple[str, list[str]]:
    """Return (filled html, errors). Errors cover unknown keys, malformed tokens/blocks, bad values."""
    errors: list[str] = []
    cache: dict[str, str] = {}

    def value(kind: str, table: dict, key: str) -> str | None:
        ck = f"{kind}:{key}"
        if ck in cache:
            return cache[ck]
        if key not in table:
            errors.append(f"unknown {kind} {key!r} (not in the registry)")
            return None
        try:
            v = table[key]()
        except Exception as e:  # noqa: BLE001 - report, do not crash the check
            errors.append(f"{kind} {key!r} raised {type(e).__name__}: {e}")
            return None
        if not isinstance(v, str):
            errors.append(f"{kind} {key!r} returned {type(v).__name__}, not str")
            return None
        if kind == "number" and ("<!--" in v or "\n" in v):
            errors.append(f"number {key!r} value {v!r} contains a comment or newline")
            return None
        if kind == "block" and ("<!-- BEGIN GENERATED" in v or "<!-- END GENERATED" in v):
            errors.append(f"block {key!r} contains generated-block markers")
            return None
        cache[ck] = v
        return v

    # Structure: every open has a close.
    opens, closes = BLOCK_OPEN_RE.findall(html), BLOCK_CLOSE_RE.findall(html)
    matched = [m.group(2) for m in BLOCK_RE.finditer(html)]
    if len(opens) != len(matched) or len(closes) != len(matched):
        errors.append(f"malformed generated blocks: {len(opens)} BEGIN, {len(closes)} END, {len(matched)} matched pairs")

    def sub_block(m):
        v = value("block", reg.blocks, m.group(2))
        return m.group(0) if v is None else f"{m.group(1)}\n{v.strip()}\n{m.group(4)}"

    out = BLOCK_RE.sub(sub_block, html)

    # Tokens outside blocks (block bodies are generated wholesale).
    outside = BLOCK_RE.sub("", out)
    n_tok = len(TOKEN_RE.findall(outside))
    if len(TOKEN_OPEN_RE.findall(outside)) != n_tok or len(TOKEN_CLOSE_RE.findall(outside)) != n_tok:
        errors.append("malformed inline number tokens (an <!--n:KEY--> without its <!--/n-->, or the reverse)")

    def sub_tok(m):
        v = value("number", reg.numbers, m.group(1))
        return m.group(0) if v is None else f"<!--n:{m.group(1)}-->{v}<!--/n-->"

    pieces, last = [], 0
    for m in BLOCK_RE.finditer(out):
        pieces.append(TOKEN_RE.sub(sub_tok, out[last:m.start()]))
        pieces.append(m.group(0))
        last = m.end()
    pieces.append(TOKEN_RE.sub(sub_tok, out[last:]))
    out = "".join(pieces)

    used_blocks = set(matched)
    for name in REQUIRED_BLOCKS:
        if name not in used_blocks:
            errors.append(f"required block {name!r} is not on the page")
    for name in sorted(set(reg.blocks) - used_blocks):
        errors.append(f"block {name!r} is defined in the registry but never used on the page")
    return out, errors


def unused_numbers(html: str, reg: Registry) -> list[str]:
    used = {m.group(1) for m in TOKEN_RE.finditer(html)}
    return sorted(set(reg.numbers) - used)


# --------------------------------------------------------------------------- visible text


class _TextCollector(HTMLParser):
    """Collect visible text: character data outside hidden elements, plus alt/title/aria-label.

    Character references are decoded (``5&times;5`` becomes ``5×5``). Block-level
    elements start a new line; inline elements join their neighbours directly, so
    ``<b>5</b>×5`` is read as ``5×5``. ``<code>``/``<pre>`` inside
    ``<section id="run">`` are skipped.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, is_exempt_code_section)
        self.hidden = 0
        self.in_run = 0
        self.code_skip = 0

    def _nl(self):
        self.parts.append("\n")

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in HIDDEN:
            self.hidden += 1
        if not self.hidden:
            for v in shown_attrs(tag, attrs):
                self._nl()
                self.parts.append(v)
                self._nl()
        if tag in BLOCK_LEVEL:
            self._nl()
        if tag in VOID:
            return
        is_run = tag == "section" and a.get("id") == CODE_EXEMPT_SECTION
        self.in_run += is_run
        is_code = tag in ("code", "pre") and self.in_run > 0
        self.code_skip += is_code
        self.stack.append((tag, is_run, is_code))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        # Pop to the matching tag (tolerates unclosed <p>/<li>).
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                for t, is_run, is_code in self.stack[i:]:
                    self.in_run -= is_run
                    self.code_skip -= is_code
                    if t in HIDDEN:
                        self.hidden -= 1
                del self.stack[i:]
                break
        if tag in BLOCK_LEVEL:
            self._nl()

    def handle_data(self, data):
        if not self.hidden and not self.code_skip:
            self.parts.append(data)


def strip_generated(html: str) -> str:
    """Remove generated blocks (bodies and markers), inline tokens (with their values) and comments."""
    html = BLOCK_RE.sub(" ", html)
    html = TOKEN_RE.sub(" ", html)
    return re.sub(r"<!--.*?-->", " ", html, flags=re.S)


def visible_text(html: str, keep_generated: bool = False) -> str:
    """Visible text of the page (see the module docstring).

    By default all generated text (blocks and inline numbers) is removed, which is
    what the digit scan reads. With ``keep_generated`` only comments are removed, so
    block bodies and number values stay in: the forbidden-word scan reads that."""
    p = _TextCollector()
    p.feed(re.sub(r"<!--.*?-->", " ", html, flags=re.S) if keep_generated else strip_generated(html))
    p.close()
    return "".join(p.parts)


def literal_pattern(lit: str) -> re.Pattern:
    """An allowed literal matches only as a whole: not glued to a letter, digit or underscore."""
    pre = r"(?<!\w)" if re.match(r"\w", lit) else ""
    post = r"(?!\w)" if re.search(r"\w$", lit) else ""
    return re.compile(pre + re.escape(lit) + post)


def stray_digits(text: str, allowed: list[tuple[str, str]]) -> list[str]:
    """Lines of visible text that still contain a digit after removing allowed literals."""
    lits = sorted({a[0] for a in allowed if isinstance(a, tuple) and a}, key=len, reverse=True)
    pats = [literal_pattern(lit) for lit in lits]
    bad = []
    for line in text.splitlines():
        line = " ".join(line.split())
        rest = line
        for p in pats:
            rest = p.sub(" ", rest)
        if has_digit(rest):
            bad.append(line)
    return bad


_CSS_STRING_RE = re.compile(r'"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\'', re.S)
_CSS_CONTENT_RE = re.compile(r"""(?<![\w-])content\s*:\s*((?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^;}"'])*)""",
                             re.I | re.S)


def _css_unescape(s: str) -> str:
    """Decode CSS escapes: ``\\2014`` (hex, optional trailing space) and ``\\"`` (literal)."""
    def one(m):
        if m.group(1):
            cp = int(m.group(1), 16)
            return chr(cp) if 0 < cp <= 0x10FFFF else "\ufffd"
        return m.group(2)
    return re.sub(r"\\(?:([0-9a-fA-F]{1,6})\s?|(.))", one, s, flags=re.S)


def css_content_text(css: str) -> str:
    """The strings a stylesheet shows through ``content:`` (pseudo-elements), one per line, escapes decoded."""
    css = re.sub(r"/\*.*?\*/", " ", css, flags=re.S)
    out = []
    for m in _CSS_CONTENT_RE.finditer(css):
        for sm in _CSS_STRING_RE.finditer(m.group(1)):
            out.append(_css_unescape(sm.group(1) if sm.group(1) is not None else sm.group(2)))
    return "\n".join(out)


_CSS_COUNTER_RE = re.compile(r"(?<![\w-])(counter-(?:reset|set|increment))\s*:\s*([^;}]*)", re.I)
_CSS_GENERATED_RE = re.compile(r"(?<![\w-])(attr|counters?)\s*\(", re.I)


def css_display_problems(css: str) -> list[str]:
    """CSS that makes the page show text the digit scan cannot read: ``content:`` built from ``attr()``,
    ``counter()`` or ``counters()``, and a counter property set with a digit (``counter-reset:
    list-item 5`` renumbers an ordinary list's markers)."""
    css = re.sub(r"/\*.*?\*/", " ", css, flags=re.S)
    bad = []
    for m in _CSS_CONTENT_RE.finditer(css):
        unquoted = _CSS_STRING_RE.sub(" ", m.group(1))
        g = _CSS_GENERATED_RE.search(unquoted)
        if g:
            bad.append(f"content: uses {g.group(1).lower()}(): {' '.join(m.group(0).split())[:120]!r}")
    for m in _CSS_COUNTER_RE.finditer(css):
        if has_digit(m.group(2)):
            bad.append(f"{m.group(1).lower()} with a digit: {' '.join(m.group(0).split())[:120]!r}")
    return bad


def page_css(html: str, docs: str) -> list[tuple[str, str]]:
    """(where, css) for every inline <style> element, every style="" attribute and every .css file under ``docs``."""
    out = [(f"inline <style> #{i + 1}", m.group(1))
           for i, m in enumerate(re.finditer(r"<style\b[^>]*>(.*?)</style\s*>", html, re.S | re.I))]
    out += [(f"style attribute #{i + 1}", m.group(2))
            for i, m in enumerate(re.finditer(r"\sstyle\s*=\s*([\"'])(.*?)\1", html, re.S | re.I))]
    for root, _, files in os.walk(docs):
        for f in sorted(files):
            if f.endswith(".css"):
                path = os.path.join(root, f)
                out.append((os.path.relpath(path, docs), open(path, encoding="utf-8").read()))
    return out


def forbidden_words(text: str) -> list[str]:
    hits = []
    for word, pat in FORBIDDEN.items():
        for m in re.finditer(pat, text, re.I):
            ctx = " ".join(text[max(0, m.start() - 40):m.end() + 40].split())
            hits.append(f"{word!r} in: ...{ctx}...")
    return hits


# --------------------------------------------------------------------------- external links

# Attributes that hold a URL (a link or a resource the browser loads).
URL_ATTRS = ("href", "src", "srcset", "action", "formaction", "data", "poster", "background", "cite",
             "xlink:href", "manifest", "ping")
_SCHEME_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.I)


def browser_url(url: str) -> str:
    """A URL as a browser reads it (WHATWG URL parsing), after the HTML parser has decoded character
    references: tab, newline and carriage return are removed anywhere, leading and trailing C0
    control characters and spaces are stripped, and a backslash counts as a slash (so ``\\\\host``
    is ``//host``)."""
    u = re.sub(r"[\t\n\r]", "", url)
    u = u.strip("".join(chr(c) for c in range(0x21)))
    return u.replace("\\", "/")


def is_external(url: str) -> bool:
    """True for anything with a scheme or a ``//`` (network-path) prefix, after ``browser_url``."""
    return bool(_SCHEME_RE.match(browser_url(url)))


class _UrlCollector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)  # also decodes character references in attribute values
        self.urls: list[tuple[str, str, str]] = []  # (tag, attribute, url as written, decoded)

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in URL_ATTRS and v is not None:
                parts = [p.strip().split()[0] for p in v.split(",") if p.strip()] if k == "srcset" else [v]
                self.urls += [(tag, k, p) for p in parts]


def page_urls(html: str) -> list[tuple[str, str, str]]:
    """(tag, attribute, url) for every URL-valued attribute on the page (comments ignored). The url has
    its character references decoded; pass it through ``browser_url`` before judging it."""
    p = _UrlCollector()
    p.feed(re.sub(r"<!--.*?-->", " ", html, flags=re.S))
    p.close()
    return p.urls


class GitUnavailable(RuntimeError):
    pass


_TRACKED: dict[str, frozenset[str]] = {}


def tracked_files(root: str = ROOT) -> frozenset[str]:
    """Paths (relative, with /) of the files git tracks under ``root`` (``git ls-files``), cached.
    Raises ``GitUnavailable`` with a clear message if git cannot answer; never falls back to the
    working tree, which may hold untracked or ignored files that 404 on GitHub."""
    root = os.path.abspath(root)
    if root not in _TRACKED:
        import subprocess
        try:
            r = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            raise GitUnavailable(f"cannot run git ls-files in {root} ({type(e).__name__}: {e}); repository links "
                                 f"are checked against tracked files and cannot be verified without git") from e
        if r.returncode != 0:
            raise GitUnavailable(f"git ls-files failed in {root}: {r.stderr.decode(errors='replace').strip()}; "
                                 f"repository links are checked against tracked files and cannot be verified")
        _TRACKED[root] = frozenset(f for f in r.stdout.decode("utf-8", errors="replace").split("\0") if f)
    return _TRACKED[root]


def external_link_problems(html: str, root: str = ROOT) -> list[str]:
    """Problems with URLs that leave docs/. Allowed: ``data:`` URIs (nothing is fetched) and a plain
    ``<a href>`` to ``REPO_URL``, ``REPO_URL/blob/main/<file>`` with <file> tracked by git under
    ``root``, or ``REPO_URL/tree/main/<dir>`` with <dir> a prefix of at least one tracked file.
    Anything else that is external after ``browser_url`` is refused, and so is any external URL in an
    attribute that loads a resource. If git cannot list the tracked files, that is reported as a
    problem (the links cannot be verified)."""
    from urllib.parse import unquote
    import posixpath
    bad = []
    tracked = None
    for tag, attr, url in page_urls(html):
        u = browser_url(url)
        if not is_external(u) or u.lower().startswith("data:"):
            continue
        where = f"<{tag} {attr}={url!r}>"
        if not (tag == "a" and attr == "href"):
            bad.append(f"{where}: only a plain <a href> may point outside docs/, and nothing may be loaded from it")
            continue
        if u in (REPO_URL, REPO_URL + "/"):
            continue
        m = re.fullmatch(re.escape(REPO_URL) + r"/(blob|tree)/main/([^?#]+)(#[^?]*)?", u)
        if not m:
            bad.append(f"{where}: external links must be {REPO_URL} or {REPO_URL}/blob/main/<file> "
                       f"or {REPO_URL}/tree/main/<dir>")
            continue
        kind, raw = m.group(1), unquote(m.group(2)).rstrip("/")
        path = posixpath.normpath(raw)
        if path != raw or path.startswith("../") or path in ("..", ".") or path.startswith("/"):
            bad.append(f"{where}: path leaves the repository or is not in normal form")
            continue
        if tracked is None:
            try:
                tracked = tracked_files(root)
            except GitUnavailable as e:
                return bad + [f"{where}: {e}"]
        if kind == "blob" and path not in tracked:
            bad.append(f"{where}: {path} is not a file tracked by git (git ls-files), so it would 404 on GitHub")
        elif kind == "tree" and not any(f.startswith(path + "/") for f in tracked):
            bad.append(f"{where}: {path} is not a directory holding any file tracked by git (git ls-files)")
    return bad


def local_ref_problems(html: str, docs: str) -> list[str]:
    """Local ``href``/``src``/``srcset`` values (not ``#…``, not ``data:``, not external) that do not
    resolve to a file inside ``docs`` (GitHub Pages serves only that folder)."""
    from urllib.parse import unquote
    bad = []
    root = os.path.normpath(os.path.abspath(docs))
    for tag, attr, url in page_urls(html):
        if attr not in ("href", "src", "srcset"):
            continue
        u = browser_url(url)
        if not u or u.startswith("#") or is_external(u):
            continue
        path = unquote(u.split("#")[0].split("?")[0])
        full = os.path.normpath(os.path.join(root, path.lstrip("/") if path.startswith("/") else path))
        where = f"<{tag} {attr}={url!r}>"
        if not full.startswith(root + os.sep):
            bad.append(f"{where}: leaves docs/ (GitHub Pages serves only docs/; link to {REPO_URL} instead)")
        elif not os.path.isfile(full):
            bad.append(f"{where}: does not resolve to a file in docs/")
    return bad


_CSS_URL_RE = re.compile(r"""(?<![\w-])url\(\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^)]*))\s*\)""", re.I | re.S)


def css_url_problems(css: str) -> list[str]:
    """External URLs in CSS ``url(...)`` (escapes decoded, normalised like ``browser_url``)."""
    css = re.sub(r"/\*.*?\*/", " ", css, flags=re.S)
    bad = []
    for m in _CSS_URL_RE.finditer(css):
        raw = next(g for g in m.groups() if g is not None)
        u = _css_unescape(raw)
        if is_external(u) and not browser_url(u).lower().startswith("data:"):
            bad.append(f"url({raw.strip()[:100]!r}) loads from outside docs/")
    return bad


# --------------------------------------------------------------------------- assets


def write_still(gif_path: str, png_path: str) -> None:
    from PIL import Image

    with Image.open(gif_path) as im:
        im.seek(0)
        im.convert("RGB").save(png_path, optimize=True)


def still_matches(gif_path: str, png_path: str) -> bool:
    from PIL import Image, ImageChops

    if not os.path.exists(png_path):
        return False
    with Image.open(gif_path) as g, Image.open(png_path) as p:
        g.seek(0)
        a, b = g.convert("RGB"), p.convert("RGB")
        return a.size == b.size and ImageChops.difference(a, b).getbbox() is None


def same_bytes(a: str, b: str) -> bool:
    if not (os.path.exists(a) and os.path.exists(b)):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        return fa.read() == fb.read()


# --------------------------------------------------------------------------- main


def levels_js(levels: str = DEFAULT_LEVELS) -> tuple[str | None, str | None]:
    """(contents of docs/game_levels.js as the Python game exports it now, error)."""
    try:
        mod = _load_module(levels, "_site_game_levels")
        if mod is None:
            return None, f"level exporter not found: {levels}"
        if list(mod.SEEDS) != mod.level_seeds():
            return None, f"{levels}: SEEDS do not follow the stated selection rule ({mod.level_seeds()})"
        return mod.render_js(), None
    except Exception as e:  # noqa: BLE001 - report, do not crash the check
        return None, f"level exporter {levels} raised {type(e).__name__}: {e}"


def run(docs: str = DEFAULT_DOCS, registry: str = DEFAULT_REGISTRY, figures: str = DEFAULT_FIGURES,
        gif: str = DEFAULT_GIF, check: bool = False, allow_todo: bool = False, out=print,
        levels: str = DEFAULT_LEVELS) -> int:
    reg = Registry.load(registry, figures)
    page = os.path.join(docs, "index.html")
    html = open(page, encoding="utf-8").read()
    filled, errors = fill(html, reg)
    errors = list(reg.notes) + errors
    gif_dst = os.path.join(docs, "assets", "demo.gif")
    png_dst = os.path.join(docs, "assets", "demo_still.png")
    lv_dst = os.path.join(docs, LEVELS_JS)
    lv_js, lv_err = levels_js(levels)
    if lv_err:
        errors.append(lv_err)

    if check:
        if filled != html:
            n_stale = sum(1 for a, b in zip(TOKEN_RE.finditer(html), TOKEN_RE.finditer(filled))
                          if a.group(2) != b.group(2))
            n_blk = sum(1 for a, b in zip(BLOCK_RE.finditer(html), BLOCK_RE.finditer(filled))
                        if a.group(3).strip() != b.group(3).strip())
            errors.append(f"page is stale: {n_stale} inline number(s) and {n_blk} block(s) would change "
                          f"(run python scripts/site_numbers.py)")
        if not same_bytes(gif, gif_dst):
            errors.append(f"{gif_dst} is missing or differs from {gif}")
        if not still_matches(gif, png_dst):
            errors.append(f"{png_dst} is missing or is not the GIF's first frame")
        if lv_js is not None:
            cur = open(lv_dst, encoding="utf-8").read() if os.path.exists(lv_dst) else None
            if cur != lv_js:
                errors.append(f"{lv_dst} is missing or stale: it differs from what {levels} exports "
                              f"from the Python game (run python scripts/site_numbers.py)")
    else:
        if errors:
            for e in errors:
                out(f"ERROR: {e}")
            out("nothing written")
            return 1
        os.makedirs(os.path.dirname(gif_dst), exist_ok=True)
        if not same_bytes(gif, gif_dst):
            shutil.copyfile(gif, gif_dst)
        if not still_matches(gif, png_dst):
            write_still(gif, png_dst)
        cur = open(lv_dst, encoding="utf-8").read() if os.path.exists(lv_dst) else None
        if cur != lv_js:
            open(lv_dst, "w", encoding="utf-8").write(lv_js)
        if filled != html:
            open(page, "w", encoding="utf-8").write(filled)
        out(f"updated {page}")

    # Content checks run on what the page is (check) or now is (fill).
    text = visible_text(filled)
    for line in stray_digits(text, reg.allowed):
        errors.append(f"digit in visible text not generated and not in ALLOWED_LITERALS: {line[:160]!r}")
    css_text = []
    for where, css in page_css(filled, docs):
        shown = css_content_text(css)
        css_text.append(shown)
        for line in stray_digits(shown, reg.allowed):
            errors.append(f"digit in CSS content: string in {where} not in ALLOWED_LITERALS: {line[:160]!r}")
        for problem in css_display_problems(css):
            errors.append(f"CSS in {where} shows text the digit scan cannot read: {problem}")
        for problem in css_url_problems(css):
            errors.append(f"external URL not allowed in CSS in {where}: {problem}")
    errors += [f"forbidden word {h} (CSS content:)" for h in forbidden_words("\n".join(css_text))]
    errors += [f"forbidden word {h}" for h in forbidden_words(visible_text(filled, keep_generated=True))]
    errors += [f"external URL not allowed: {p}" for p in external_link_problems(filled)]
    errors += [f"local reference not in docs/: {p}" for p in local_ref_problems(filled, docs)]
    if not allow_todo:
        for m in sorted(set(TODO_RE.findall(filled))):
            errors.append(f"placeholder marker {m} still on the page")
    for k in unused_numbers(filled, reg):
        errors.append(f"NUMBERS key {k!r} is defined in the registry but never used on the page")
    for a in reg.allowed:
        if isinstance(a, tuple) and a and not literal_pattern(a[0]).search(text):
            errors.append(f"ALLOWED_LITERALS entry {a[0]!r} is never used in the visible text")

    for e in errors:
        out(f"ERROR: {e}")
    if check:
        out("check failed" if errors else "check passed")
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 if anything is stale or not allowed")
    ap.add_argument("--allow-todo", action="store_true", help="do not fail on TODO- placeholder markers")
    ap.add_argument("--docs", default=DEFAULT_DOCS, help="site directory holding index.html (default docs/)")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY, help="path of the NUMBERS/BLOCKS/ALLOWED_LITERALS module")
    ap.add_argument("--figures", default=DEFAULT_FIGURES, help="path of the figure BLOCKS module")
    ap.add_argument("--gif", default=DEFAULT_GIF, help="source GIF copied to <docs>/assets/demo.gif")
    ap.add_argument("--levels", default=DEFAULT_LEVELS, help="level exporter that writes <docs>/game_levels.js")
    a = ap.parse_args(argv)
    return run(a.docs, a.registry, a.figures, a.gif, check=a.check, allow_todo=a.allow_todo, levels=a.levels)


if __name__ == "__main__":
    sys.exit(main())
