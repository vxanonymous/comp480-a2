"""Content-level reuse: do not hand the model the same text twice.

Every tool result the model receives stays in its context and is sent again on each
later turn. When a new result is a near-duplicate of one the model already has in
full, this layer returns a short reference to the earlier result plus the exact
lines that differ:

  1. Detect.  MinHash over three-word shingles (numbers masked, so two files that
              differ only in counters still match) and an LSH lookup find earlier
              results that look like the new one.
  2. Diff.    An exact line diff against that earlier result. Every line that
              differs is copied verbatim with its line number, so numbers,
              identifiers and configuration values are never summarised away.
              The masked text is used only to find look-alikes, never to diff.
  3. Check.   The folded text is expanded again from the earlier result and must
              reproduce the new result line for line. If it does not, or if it
              saves less than `min_saving`, the original result is returned.

Only results that were shown in full serve as references, so a fold never points at
another fold.
"""

import dataclasses
import difflib
import re
import time

from minhash import LSHIndex, MinHasher, shingles

MARK = "[reuse]"
_NUMBERED = re.compile(r"^(\d+)\t(.*)$", re.S)        # read_file prints "N<TAB>line"
_CHANGE = re.compile(r"^([-+~])(\d+)\t(.*)$", re.S)   # one line of a fold
_SECTION = re.compile(r"^(\[.+\]|#{1,6} .+)$")        # [section] or markdown heading
FOLDED_TOOLS = {"read_file": "path", "bash": "command", "grep": "regex"}


def _plain(text):
    """Lines of a tool result, without read_file's line numbers when it carries them."""
    lines = text.split("\n")
    parsed = [_NUMBERED.match(line) for line in lines]
    if all(m and int(m.group(1)) == n for n, m in enumerate(parsed, 1)):
        return [m.group(2) for m in parsed]
    return lines


def _scope(lines, i):
    """The section or enclosing block of line i, as a reading aid for one changed line."""
    indent = len(lines[i]) - len(lines[i].lstrip())
    for line in reversed(lines[:i]):
        if line.strip() and (_SECTION.match(line) or len(line) - len(line.lstrip()) < indent):
            return line.strip()
    return ""


def _mask(line):
    """A line with its numbers blanked: equal masks mean 'same line, other values'."""
    return re.sub(r"\d+", "0", line)


def _hunks(base, lines):
    """The exact difference, one list of (marker, base index, new index) per changed region.

    "~" pairs a new line with the base line it stands in for when the two differ only
    in their numbers; "-" is a base line with no counterpart; "+" is a new line with none.
    """
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base, lines, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        hunk = []
        inner = difflib.SequenceMatcher(None, [_mask(x) for x in base[i1:i2]],
                                        [_mask(x) for x in lines[j1:j2]], autojunk=False)
        for sub, a1, a2, b1, b2 in inner.get_opcodes():
            if sub == "equal":
                hunk += [("~", i1 + a1 + k, j1 + b1 + k) for k in range(a2 - a1)]
            else:
                hunk += [("-", i, None) for i in range(i1 + a1, i1 + a2)]
                hunk += [("+", None, j) for j in range(j1 + b1, j1 + b2)]
        yield hunk


def fold(label, lines, base_label, base):
    """`lines` written as an exact diff against `base`, which the model already has in full."""
    out, scope, untouched = [], None, len(lines)
    for hunk in _hunks(base, lines):
        marker, i, j = hunk[0]
        where = _scope(base, i) if marker == "-" else _scope(lines, j)
        if where != scope:
            scope = where
            out.append("@@ " + where if where else "@@")
        for marker, i, j in hunk:
            if marker == "-":
                out.append("-%d\t%s" % (i + 1, base[i]))
            else:
                out.append("%s%d\t%s" % (marker, j + 1, lines[j]))
                untouched -= 1
    if not out:
        same = "unchanged since it was last shown" if label == base_label else "identical to " + base_label
        return "%s %s is %s; all %d lines are shown in full above." % (MARK, label, same, len(lines))
    head = ("%s %s repeats %s (shown in full above) except for the lines listed here; "
            "its other %d lines are identical.\n"
            "~N: line N of this file, the same line as in %s with other values. "
            "+N: line N of this file, not in %s. -N: line N of %s, not in this file. @@: section."
            % (MARK, label, base_label, untouched, base_label, base_label, base_label))
    return head + "\n" + "\n".join(out)


def expand(folded, base):
    """Rebuild the full lines from a fold and its base. Used to prove a fold lost nothing."""
    removed, added, shift = set(), {}, 0          # shift: new line number minus base line number
    for line in folded.split("\n")[2:]:
        change = _CHANGE.match(line)
        if not change:
            continue
        marker, number, text = change.group(1), int(change.group(2)), change.group(3)
        if marker == "-":
            removed.add(number)
            shift -= 1
        else:
            added[number] = text
            if marker == "~":
                removed.add(number - shift)
            else:
                shift += 1
    kept = iter([line for n, line in enumerate(base, 1) if n not in removed])
    total = len(base) - len(removed) + len(added)
    return [added[n] if n in added else next(kept) for n in range(1, total + 1)]


class ContentCache:
    """Per-trajectory memory of the tool results the model has seen in full."""

    def __init__(self, threshold=0.5, min_saving=0.3, min_chars=400, max_lines=3000, seed=0):
        self.threshold, self.min_saving = threshold, min_saving
        self.min_chars, self.max_lines = min_chars, max_lines
        self.hasher = MinHasher(seed=seed)
        self.index = LSHIndex(bands=32, rows=4)
        self.seen = {}                                    # label -> lines shown in full
        self.last_base = None
        self.stats = {"results": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}

    def process(self, label, text):
        """Return `text`, or a shorter exact fold of it against an earlier result."""
        started = time.perf_counter()
        result = self._process(label, text)
        self.stats["results"] += 1
        self.stats["folded"] += result is not text
        self.stats["chars_in"] += len(text)
        self.stats["chars_out"] += len(result)
        self.stats["seconds"] += time.perf_counter() - started
        return result

    def _process(self, label, text):
        lines = _plain(text)
        if len(text) < self.min_chars or len(lines) > self.max_lines or text.startswith("ERROR"):
            return text
        signature = self.hasher.signature(shingles("\n".join(lines), mask_numbers=True))
        best, best_base = text, None
        for base_label, similarity in self.index.query(signature)[:3]:
            if similarity < self.threshold:
                break
            base = self.seen[base_label]
            folded = fold(label, lines, base_label, base)
            if len(folded) < len(best) and expand(folded, base) == lines:
                best, best_base = folded, base_label
        if len(best) <= (1 - self.min_saving) * len(text):
            self.last_base = best_base                    # which full result the fold refers to
            return best
        while label in self.seen:                         # same call, different content: keep both
            label += "'"
        self.seen[label] = lines
        self.index.add(label, signature)
        return text


def wrap_tools(tools, cache):
    """Copies of the harness tools whose results pass through the cache.

    Handed to `Harness(extra_tools=...)`, where a tool with the same name replaces
    the built-in one, so the harness itself stays untouched.
    """
    def folding(tool):
        def run(**args):
            result = str(tool.run(**args))
            what = str(args.get(FOLDED_TOOLS[tool.name], ""))
            label = what if tool.name == "read_file" else "%s(%s)" % (tool.name, what[:80])
            return cache.process(label, result)
        return run

    return [dataclasses.replace(tool, run=folding(tool)) for tool in tools if tool.name in FOLDED_TOOLS]
