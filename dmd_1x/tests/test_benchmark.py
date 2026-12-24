"""Synthetic tests plus read-only checks of the December inventory."""

import unittest
from collections import Counter

import numpy as np
from scipy.ndimage import find_objects

import mitonet_infenence as net
from dmd_1x.pipeline.dataset import CONFIGS, inventory, pilot
from dmd_1x.pipeline.fusion import combine
from dmd_1x.tests.comparisons.benchmark import addition_index, events


def props(a):
    return {
        i: {"bbox": (x.start, y.start, x.stop, y.stop)}
        for i, sl in enumerate(find_objects(a), 1)
        if sl
        for y, x in [sl]
    }


class Benchmark(unittest.TestCase):
    def test_strata(self):
        rows, _ = inventory()
        chosen = pilot(rows)
        self.assertEqual(chosen, pilot(reversed(rows)))
        ids = {r["id"] for r in chosen}
        self.assertEqual(len(ids), 48)
        counts = Counter((r["rat"], r["muscle"], r["compartment"]) for r in chosen)
        self.assertEqual(len(counts), 24)
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual(set(CONFIGS.values()), {(4,), (1, 4), (2, 4), (4, 8), (1, 2, 4, 8)})

    def test_lineage_and_shared_fusion(self):
        rng = np.random.default_rng(42)
        for rep in range(6):
            maps = {f: np.zeros((96, 96), np.uint16) for f in (1, 2, 4, 8)}
            for mask in maps.values():
                for label in range(rep * 2):
                    x, y = rng.integers(10, 80, 2)
                    mask[y : y + 18, x : x + 14] = label + 1
            for factors in CONFIGS.values():
                actual, links, _ = combine(maps, factors)
                expected = net.fuse_label_maps(
                    [maps[f] for f in factors], **net.resolve_fusion_params({})
                )
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(set(links), set(np.unique(actual)) - {0})
                for k, v in links.items():
                    self.assertIn(v["source"], v["votes"])
                    self.assertTrue(np.all(maps[v["source"]][actual == k] == v["source_id"]))

    def test_events(self):
        a, b = np.zeros((2, 100, 100), np.uint16)
        a[5:15, 10:40] = 1
        b[5:15, 10:21] = 2
        b[5:15, 22:40] = 3
        a[35:40, 12:18] = 4
        b[50:65, 5:14] = 6
        a[70:80, 10:20] = 8
        b[70:80, 10:20] = 9
        a[80:90, 50:60] = 10
        b[80:90, 53:63] = 11
        e = events(a, b, props(a), props(b))
        self.assertEqual(
            sorted(x["kind"] for x in e), ["added", "agreement", "changed", "lost", "split"]
        )
        self.assertIn("merge", [x["kind"] for x in events(b, a, props(b), props(a))])
        self.assertEqual(events(a * 0, b * 0, {}, {}), [])
        for side, mask in [("base", a), ("test", b)]:
            self.assertCountEqual([k for x in e for k in x[side]], list(props(mask)))

    def test_addition_index(self):
        seq = [
            {"kind": "added", "support": s, "config": "4-1-2-8", "test": [i]}
            for i, s in enumerate([[1], [2, 8], [8], [4, 8]], 1)
        ]
        result = addition_index({"f": seq + [{"kind": "split"}]})
        self.assertEqual(
            result["4-1-2-8"], {"1": [["f", 1]], "8": [["f", 3]], "multi": [["f", 2], ["f", 4]]}
        )
        with self.assertRaises(ValueError):
            addition_index({"f": [dict(seq[0], config="4-2")]})


if __name__ == "__main__":
    unittest.main()
