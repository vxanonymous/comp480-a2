"""MinHash signatures and LSH search over three-word shingles.

A text becomes a set of three-word shingles. A signature keeps, for each of 128
hash functions, the smallest hash value any shingle takes. Two sets agree on one
component with probability equal to their Jaccard similarity, so the share of
equal components estimates it. LSH cuts a signature into bands and files each
band in a hash table, which turns "find similar items" into a few dictionary
lookups instead of a scan over everything indexed.

Only the standard library is used. hashlib supplies one stable 64-bit hash per
shingle; the 128 hash functions, the signature, the estimator and the banding
are implemented here.
"""

import hashlib
import random
import re

NUM_HASHES = 128
SHINGLE_WORDS = 3
PRIME = (1 << 61) - 1          # Mersenne prime, modulus of the universal hash family
EMPTY = PRIME                  # larger than any hash value: the component of an empty set

_WORD = re.compile(r"[a-z0-9]+")
_HEX_WITH_DIGIT = re.compile(r"^(?=[0-9a-f]*\d)[0-9a-f]+$")
_DIGITS = re.compile(r"\d+")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric words. With mask_numbers, every number becomes "0".

    Task identity keeps digits (E-1042 is not E-1043). Content matching masks them,
    so that two files that differ only in counters, timestamps or request ids still
    count as the same text; the exact diff that follows shows those numbers anyway.
    """
    words = _WORD.findall(str(text).lower())
    if mask_numbers:
        words = ["0" if _HEX_WITH_DIGIT.match(w) else _DIGITS.sub("0", w) for w in words]
    return words


def shingles(text, k=SHINGLE_WORDS, mask_numbers=False):
    """The set of k-word shingles of a text (the whole text if it is shorter than k)."""
    words = tokens(text, mask_numbers)
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _hash64(shingle):
    """One stable 64-bit hash per shingle. Python's hash() is salted per process."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


class MinHasher:
    """128 hash functions h_i(x) = (a_i * x + b_i) mod p, fixed by a seed."""

    def __init__(self, num_hashes=NUM_HASHES, seed=0):
        rng = random.Random(seed)
        self.num_hashes = num_hashes
        self.coefficients = [(rng.randrange(1, PRIME), rng.randrange(PRIME)) for _ in range(num_hashes)]

    def signature(self, shingle_set):
        """Component i is the minimum of h_i over the set."""
        values = [_hash64(s) % PRIME for s in shingle_set]
        if not values:
            return (EMPTY,) * self.num_hashes
        return tuple(min((a * x + b) % PRIME for x in values) for a, b in self.coefficients)


def estimate(sig_a, sig_b):
    """Estimated Jaccard similarity: the share of components on which two signatures agree."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSHIndex:
    """Banded LSH over MinHash signatures.

    A signature of bands * rows components is cut into `bands` slices. Two items
    become candidates when at least one slice is identical, which happens with
    probability 1 - (1 - s^rows)^bands for Jaccard similarity s. More rows per
    band makes the index stricter; more bands makes it more forgiving.
    """

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.tables = [{} for _ in range(bands)]
        self.signatures = {}

    def _slices(self, signature):
        if len(signature) < self.bands * self.rows:
            raise ValueError("signature has %d components, need %d" % (len(signature), self.bands * self.rows))
        return [signature[i * self.rows:(i + 1) * self.rows] for i in range(self.bands)]

    def add(self, key, signature):
        """Index one item. An empty set is stored but never returned as a candidate."""
        self.signatures[key] = signature
        if signature[0] == EMPTY:
            return
        for table, piece in zip(self.tables, self._slices(signature)):
            table.setdefault(piece, []).append(key)

    def candidates(self, signature):
        """Keys that share at least one band with the signature, in insertion order."""
        found = {}
        if signature[0] == EMPTY:
            return []
        for table, piece in zip(self.tables, self._slices(signature)):
            for key in table.get(piece, ()):
                found[key] = True
        return list(found)

    def query(self, signature):
        """Candidates with their estimated similarity, most similar first."""
        scored = [(key, estimate(signature, self.signatures[key])) for key in self.candidates(signature)]
        return sorted(scored, key=lambda pair: -pair[1])

    def candidate_probability(self, similarity):
        """The S-curve: chance that an item of this similarity is retrieved."""
        return 1 - (1 - similarity ** self.rows) ** self.bands
