"""Task-level reuse: answer an incoming task from a verified earlier one, or decline.

MinHash finds earlier tasks whose text looks like the incoming one. Looking alike
is not the same as being the same task, so a candidate is reused only when it also
passes the validation rule that the dataset's own INSTRUCTIONS.md publishes:

  1. Search.     LSH over the MinHash signature of the task text returns candidates.
  2. Validate.   The structured fields named under "Validation" in INSTRUCTIONS.md
                 must be equal after normalisation. This is what rejects a hard
                 negative that shares 90 % of its text with a verified task.
  3. Similarity. Where the instructions call those fields "necessary, not
                 sufficient" (tickets, bugs), the story in the free text decides, so
                 the exact Jaccard similarity of the shingle sets must reach the
                 threshold. Where the fields are the whole identity of a request
                 (docs, citations, every corpus dataset), a validated match is
                 reused even at low similarity, which recovers paraphrases that
                 share few shingles with their source.
  4. Agreement.  If accepted candidates disagree on the answer, decline.

Everything here reads env/ only: history.jsonl, db.json and the task itself.
"""

import json
import os
import re
from dataclasses import dataclass

from minhash import LSHIndex, MinHasher, estimate, jaccard, shingles

THRESHOLD = 0.6     # Jaccard used when a caller asks for one threshold on every dataset (ablations)

# Status stems for the docs dataset, in the scan order its README gives.
STATUS_STEMS = [("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
                ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
                ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
                ("draft", ("draft", "for comment"))]
IDENTIFIER = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# normalisers (the rules INSTRUCTIONS.md states for each field)
# ---------------------------------------------------------------------------
def words(value):
    """Lower-case alphanumeric words joined by single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def code(value):
    """E-1042, e1042 and E 1042 are one code."""
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def frame(value):
    """lattice/net/http.py::fetch and lattice.net.http.fetch are one frame."""
    value = re.sub(r"\.py::", ".", str(value).strip().lower())
    return re.sub(r":\d+$", "", value.replace("/", ".").replace("::", "."))


def series(version):
    """v3.1.2 and 3.1.4 are both series 3.1."""
    match = re.search(r"(\d+)\.(\d+)", str(version))
    return match.group(1) + "." + match.group(2) if match else words(version)


def doi(value):
    value = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(value or "").strip().lower())
    return re.sub(r"^doi:\s*", "", value).rstrip(". ")


def author(name):
    """'Priya Raman', 'Raman, P.' and 'P Raman' are all ('raman', 'p')."""
    name = str(name).strip()
    if "," in name:
        surname, given = [part.strip() for part in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return words(surname), words(given)[:1]


def status_class(text):
    text = words(text)
    return next((name for name, stems in STATUS_STEMS if any(stem in text for stem in stems)), "none")


# ---------------------------------------------------------------------------
# one schema per record shape: which text to shingle, which fields to validate,
# where a history record keeps its verified answer, and whether the fields decide
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Schema:
    name: str
    text: callable            # record -> the free text MinHash compares
    key: callable             # (record, venue aliases) -> normalised validation fields, or None
    answer: callable          # history record -> its verified answer
    threshold: float = None   # exact Jaccard required besides the fields; None when
                              # INSTRUCTIONS.md says equal fields already mean the same item


def _docs_key(record, aliases):
    found = IDENTIFIER.search(record.get("title", ""))
    if not found:
        return None
    return found.group(0).upper(), status_class(record.get("title", "") + " " + record.get("body", ""))


def _citation_key(record, aliases):
    cited = record["citation"]
    venue = words(cited.get("venue", ""))
    return (doi(cited.get("doi", "")), words(cited.get("title", "")),
            tuple(author(a) for a in cited.get("authors", [])), aliases.get(venue, venue), str(cited.get("year")))


SCHEMAS = [
    Schema("tickets",
           text=lambda r: r["subject"] + "\n" + r["body"],
           key=lambda r, a: (words(r["product"]), code(r["error_code"]), words(r["platform"])),
           answer=lambda h: {"resolution_id": h["resolution_id"]},
           threshold=0.65),
    Schema("bugs",
           text=lambda r: r["title"] + "\n" + r["body"] + "\n" + r["stacktrace"],
           key=lambda r, a: (str(r["exception"]).split(".")[-1].lower(), frame(r["top_frame"]), series(r["version"])),
           answer=lambda h: {"component": h["component"], "root_cause": h["root_cause"]},
           threshold=0.50),
    Schema("citations",
           text=lambda r: r["raw"],
           key=_citation_key,
           answer=lambda h: dict(h["verdict"])),
    Schema("corpus",   # hosts, configs, code, threads, revisions, logs
           text=lambda r: r["subject"] + "\n" + r["body"],
           key=lambda r, a: (code(r["scenario"]), words(r["kind"]), code(r.get("target"))),
           answer=lambda h: dict(h["answer"])),
    Schema("docs",
           text=lambda r: r["title"] + "\n" + r["body"],
           key=_docs_key,
           answer=lambda h: {"category": h["category"], "duplicate_of": h["hid"]}),
]
_MARKER = {"tickets": "error_code", "bugs": "top_frame", "citations": "citation", "corpus": "scenario", "docs": "title"}


def schema_for(record):
    """The schema whose marker field the record carries (checked in SCHEMAS order), or None."""
    return next((s for s in SCHEMAS if _MARKER[s.name] in record), None)


# ---------------------------------------------------------------------------
# the policy
# ---------------------------------------------------------------------------
@dataclass
class Entry:
    key: tuple
    shingles: set
    answer: dict


@dataclass
class Decision:
    answer: dict = None       # the verified answer to reuse, or None to run the agent
    source: str = None        # id of the record it came from
    similarity: float = 0.0   # similarity of the best candidate that passed validation
    reason: str = "no candidate"

    @property
    def reuse(self):
        return self.answer is not None


class ReusePolicy:
    """Index of verified tasks plus the decision rule described at the top of this file.

    The keyword arguments exist for the ablations in the report: `threshold` forces
    one value on every dataset, `validate=False` is similarity alone,
    `trust_key=False` demands a threshold even where the fields decide, and
    `exact=False` decides on the MinHash estimate instead of the exact Jaccard.
    """

    def __init__(self, env_dir=None, threshold=None, validate=True, trust_key=True, exact=True,
                 seed=0, bands=64, rows=2):
        self.threshold, self.validate, self.trust_key, self.exact = threshold, validate, trust_key, exact
        self.hasher = MinHasher(seed=seed)
        self.index = LSHIndex(bands=bands, rows=rows)
        self.entries, self.by_key, self.aliases = {}, {}, {}
        if env_dir:
            self._load(env_dir)

    def _load(self, env_dir):
        database = os.path.join(env_dir, "db.json")
        if os.path.exists(database):                      # citations: venue names and abbreviations
            with open(database, encoding="utf-8") as handle:
                for venue in json.load(handle).get("venues", []):
                    for name in [venue["name"]] + venue["abbrev"]:
                        self.aliases[words(name)] = words(venue["abbrev"][0])
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    schema = schema_for(record)
                    if schema:
                        self.add(record, schema.answer(record), record["hid"])

    def add(self, record, answer, source_id):
        """Index a task and its answer. Call this only for answers the verifier accepted."""
        schema = schema_for(record)
        if schema is None:
            return
        grams = shingles(schema.text(record))
        key = schema.key(record, self.aliases)
        self.entries[source_id] = Entry(key, grams, dict(answer))
        self.index.add(source_id, self.hasher.signature(grams))
        self.by_key.setdefault(key, []).append(source_id)

    def lookup(self, task):
        """Decide whether a verified answer can stand in for running the agent on `task`."""
        schema = schema_for(task)
        if schema is None:
            return Decision(reason="unknown schema")
        grams = shingles(schema.text(task))
        signature = self.hasher.signature(grams)
        key = schema.key(task, self.aliases)
        trusted = self.validate and self.trust_key and schema.threshold is None and key is not None
        threshold = self.threshold if self.threshold is not None else (schema.threshold or THRESHOLD)
        candidates = self.index.candidates(signature)
        if trusted:      # same validated identity, however differently it is worded
            candidates += [c for c in self.by_key.get(key, ()) if c not in candidates]
        if not candidates:
            return Decision()

        accepted, best_valid, saw_valid = [], 0.0, False
        for cid in candidates:
            entry = self.entries[cid]
            if self.validate and (key is None or entry.key != key):
                continue
            saw_valid = True
            similarity = (jaccard(grams, entry.shingles) if self.exact
                          else estimate(signature, self.index.signatures[cid]))
            best_valid = max(best_valid, similarity)
            if trusted or similarity >= threshold:
                accepted.append((similarity, cid))
        if not accepted:
            return Decision(similarity=best_valid,
                            reason="below threshold" if saw_valid else "failed validation")
        answers = {json.dumps(self.entries[cid].answer, sort_keys=True) for _, cid in accepted}
        if self.validate and len(answers) > 1:
            return Decision(similarity=best_valid, reason="candidates disagree")
        similarity, cid = max(accepted)
        return Decision(dict(self.entries[cid].answer), cid, similarity, "reused")
