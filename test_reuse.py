"""Unit tests for minhash.py, policy.py and content.py. No dataset and no API needed.

    python -m unittest test_reuse -v
"""

import random
import unittest

import content
from minhash import LSHIndex, MinHasher, estimate, jaccard, shingles
from policy import ReusePolicy, schema_for


def ticket(tid, body, code="E-1100", platform="android", product="SyncVault"):
    return {"tid": tid, "product": product, "error_code": code, "platform": platform,
            "subject": "%s: token rejected" % code, "body": body}


STORY = ("Hello support team. We run SyncVault 4.2.7 on Android 15. Whenever I log in since last week the app "
         "shows authentication token rejected. It only happens on the office network; on my phone hotspot it works. "
         "IT installed a new web proxy for all staff this month. Before writing in I tried rebooting the router. ")
OTHER = ("Hello support team. We run SyncVault 4.2.7 on Android 15. Whenever I log in since last week the app "
         "shows authentication token rejected. The clock on the tablet was reset after the battery died and it now "
         "shows last year. Setting the time by hand fixes it. Before writing in I tried rebooting the router. ")


class MinHashTest(unittest.TestCase):
    def test_shingles_are_three_words(self):
        self.assertEqual(shingles("The quick brown fox"), {"the quick brown", "quick brown fox"})
        self.assertEqual(shingles("E-1042 failed", mask_numbers=True), {"e 0 failed"})

    def test_signature_has_128_components_and_is_deterministic(self):
        grams = shingles(STORY)
        first, second = MinHasher(seed=7).signature(grams), MinHasher(seed=7).signature(grams)
        self.assertEqual(len(first), 128)
        self.assertEqual(first, second)
        self.assertNotEqual(first, MinHasher(seed=8).signature(grams))

    def test_estimate_tracks_exact_jaccard(self):
        rng, hasher, errors = random.Random(1), MinHasher(), []
        universe = ["w%d a b" % i for i in range(400)]
        for _ in range(60):
            a = set(rng.sample(universe, 150))
            b = set(rng.sample(sorted(a), rng.randrange(10, 150))) | set(rng.sample(universe, 40))
            errors.append(abs(estimate(hasher.signature(a), hasher.signature(b)) - jaccard(a, b)))
        self.assertLess(sum(errors) / len(errors), 0.05)       # standard error is at most 0.044 for 128 hashes
        self.assertLess(max(errors), 0.16)

    def test_lsh_finds_near_duplicates_and_skips_unrelated_text(self):
        hasher, index = MinHasher(), LSHIndex(bands=32, rows=4)
        index.add("story", hasher.signature(shingles(STORY)))
        index.add("unrelated", hasher.signature(shingles("completely different words about gardening " * 12)))
        found = index.query(hasher.signature(shingles(STORY + "One extra sentence at the end.")))
        self.assertEqual([key for key, _ in found], ["story"])
        self.assertGreater(found[0][1], 0.7)
        self.assertEqual(index.candidates(hasher.signature(set())), [])
        self.assertLess(index.candidate_probability(0.2), index.candidate_probability(0.8))


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = ReusePolicy()
        self.policy.add(ticket("H-000001", STORY), {"resolution_id": "R-07"}, "H-000001")

    def test_duplicate_is_reused(self):
        decision = self.policy.lookup(ticket("T-1", STORY.replace("Hello", "Hi")))
        self.assertTrue(decision.reuse)
        self.assertEqual((decision.answer, decision.source), ({"resolution_id": "R-07"}, "H-000001"))

    def test_same_text_on_another_platform_is_not_reused(self):
        decision = self.policy.lookup(ticket("T-2", STORY, platform="linux"))
        self.assertFalse(decision.reuse)
        self.assertEqual(decision.reason, "failed validation")

    def test_same_fields_with_another_story_is_not_reused(self):
        decision = self.policy.lookup(ticket("T-3", OTHER))
        self.assertFalse(decision.reuse)
        self.assertEqual(decision.reason, "below threshold")
        self.assertTrue(self._similarity_only().lookup(ticket("T-3", OTHER)).reuse)   # similarity alone would

    def _similarity_only(self):
        naive = ReusePolicy(threshold=0.3, validate=False)
        naive.add(ticket("H-000001", STORY), {"resolution_id": "R-07"}, "H-000001")
        return naive

    def test_disagreeing_candidates_are_declined(self):
        self.policy.add(ticket("H-000002", STORY), {"resolution_id": "R-12"}, "H-000002")
        self.assertEqual(self.policy.lookup(ticket("T-4", STORY)).reason, "candidates disagree")

    def test_corpus_request_is_identified_by_its_fields(self):
        asked = {"scenario": "FLT-1646", "kind": "param_drift", "target": None, "subject": "FLT-1646: kernel parameter",
                 "body": "Find the host whose kernel parameters differ from the others and name the parameter."}
        policy = ReusePolicy()
        policy.add(dict(asked, hid="H-1"), {"host": "api-02", "parameter": "vm.swappiness"}, "H-1")
        reworded = dict(asked, scenario="flt1646", body="One machine deviates in its sysctl profile. Which one, and on what key?")
        self.assertTrue(policy.lookup(reworded).reuse)                      # paraphrase, same request
        self.assertFalse(policy.lookup(dict(asked, scenario="FLT-1798")).reuse)   # same words, other scenario
        self.assertEqual(schema_for(asked).name, "corpus")


class ContentTest(unittest.TestCase):
    def setUp(self):
        base = ["[system]", "hostname = web-01", "uptime_days = 12", "[packages]"]
        base += ["pkg%d = 1.%d.0" % (i, i) for i in range(40)] + ["[mounts]", "/data ext4 used_pct=40", "/srv/cache ext4 used_pct=10"]
        other = [line.replace("web-01", "web-02").replace("uptime_days = 12", "uptime_days = 97") for line in base]
        other[10] = "pkg5 = 9.9.9-drift"
        other.remove("/srv/cache ext4 used_pct=10")
        self.base, self.other = base, other

    @staticmethod
    def numbered(lines):
        return "\n".join("%d\t%s" % (n, line) for n, line in enumerate(lines, 1))

    def test_near_duplicate_is_folded_and_expands_to_the_original(self):
        cache = content.ContentCache()
        first = self.numbered(self.base)
        self.assertIs(cache.process("a.txt", first), first)                  # nothing to refer to yet
        folded = cache.process("b.txt", self.numbered(self.other))
        self.assertTrue(folded.startswith(content.MARK))
        self.assertLess(len(folded), 0.7 * len(self.numbered(self.other)))
        self.assertEqual(content.expand(folded, self.base), self.other)
        for critical in ("hostname = web-02", "uptime_days = 97", "pkg5 = 9.9.9-drift", "/srv/cache ext4 used_pct=10"):
            self.assertIn(critical, folded)                                  # every differing line, verbatim

    def test_unrelated_or_small_results_come_back_unchanged(self):
        cache = content.ContentCache()
        cache.process("a.txt", self.numbered(self.base))
        prose = "An entirely different document about release planning. " * 20
        self.assertIs(cache.process("notes.md", prose), prose)
        self.assertIs(cache.process("tiny", "ok"), "ok")

    def test_fold_that_saves_too_little_is_declined(self):
        cache = content.ContentCache()
        log = ["2026-01-27T18:27:%02dZ web-01 INFO request %d served in %dms" % (i % 60, i, 10 + i) for i in range(60)]
        other = [line.replace("web-01", "web-02") for line in log]            # similar, yet every line differs
        cache.process("web-01.log", "\n".join(log))
        text = "\n".join(other)
        self.assertIs(cache.process("web-02.log", text), text)
        self.assertEqual(cache.stats["folded"], 0)

    def test_folds_refer_only_to_results_shown_in_full(self):
        cache = content.ContentCache()
        cache.process("a.txt", self.numbered(self.base))
        cache.process("b.txt", self.numbered(self.other))
        self.assertEqual(list(cache.seen), ["a.txt"])
        again = cache.process("a.txt", self.numbered(self.base))
        self.assertIn("unchanged", again)


if __name__ == "__main__":
    unittest.main()
