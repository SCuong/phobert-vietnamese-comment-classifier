import random
import unittest

import pandas as pd

from src.partition_audit import near_duplicate_counts, preassigned_partitions


class PartitionAuditTests(unittest.TestCase):
    def test_near_duplicate_counts_match_brute_force(self):
        rng = random.Random(11)
        samples = ["".join(rng.choices("abcd", k=42)) for _ in range(24)]
        parts = (samples[:12], [s + "a" for s in samples], samples[12:])
        names = ("train", "validation", "test")
        expected = {}
        for left in range(3):
            for right in range(left + 1, 3):
                count = 0
                for a in parts[left]:
                    for b in parts[right]:
                        grams_a = {a[i:i+4] for i in range(len(a) - 3)}
                        grams_b = {b[i:i+4] for i in range(len(b) - 3)}
                        count += 100 * len(grams_a & grams_b) >= 85 * len(grams_a | grams_b)
                if count:
                    expected[f"{names[left]}/{names[right]}"] = count
        self.assertEqual(near_duplicate_counts(parts), expected)

    def test_partitions_reject_groups_and_detect_lexical_overlap(self):
        rows = pd.DataFrame({
            "split": ["train", "validation", "test"],
            "label": [0, 0, 0],
            "text": ["a neutral long comment for this example", "a neutral long comment for this example!", "another"],
            "group": ["a", "a", "c"],
        })
        with self.assertRaisesRegex(ValueError, "source group"):
            preassigned_partitions(rows, [0], lambda part: part["text"])
        rows["group"] = ["a", "b", "c"]
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            preassigned_partitions(rows, [0], lambda part: part["text"])
        rows.loc[1, "text"] = "entirely distinct validation phrase"
        parts = preassigned_partitions(rows, [0], lambda part: part["text"])
        self.assertEqual([len(part) for part in parts], [1, 1, 1])
