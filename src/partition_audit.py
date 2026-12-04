"""Preflight checks for preassigned partitions of an authorized corpus."""

from collections import Counter, defaultdict
from math import ceil
import re

PARTITIONS = ("train", "validation", "test")


def near_duplicate_counts(partitions):
    """Count cross-partition pairs at character 4-gram Jaccard >= 0.85."""
    rows = []
    for name, texts in zip(PARTITIONS, partitions, strict=True):
        for text in texts:
            cleaned = " ".join(re.findall(r"\w+", text.casefold())) or text
            grams = {cleaned[i:i + 4] for i in range(max(1, len(cleaned) - 3))}
            rows.append((name, grams))

    frequency = Counter(gram for _, grams in rows for gram in grams)
    by_prefix = defaultdict(list)
    counts = Counter()
    for index, (name, grams) in enumerate(rows):
        prefix_length = len(grams) - ceil(0.85 * len(grams)) + 1
        prefix = sorted(grams, key=lambda gram: (frequency[gram], gram))[:prefix_length]
        candidates = {other for gram in prefix for other in by_prefix[gram]}
        for other in candidates:
            other_name, other_grams = rows[other]
            if name == other_name:
                continue
            if 100 * len(grams & other_grams) >= 85 * len(grams | other_grams):
                counts[f"{other_name}/{name}"] += 1
        for gram in prefix:
            by_prefix[gram].append(index)
    return dict(counts)


def preassigned_partitions(frame, labels, normalized_text):
    if set(frame["split"]) != set(PARTITIONS):
        raise ValueError("The split column must contain train, validation and test only.")
    if "group" in frame:
        group_ids = frame["group"].astype("string").str.strip()
        if group_ids.isna().any() or group_ids.eq("").any():
            raise ValueError("Every row must have a group when a group column is present.")
        if frame.groupby(group_ids)["split"].nunique().gt(1).any():
            raise ValueError("A source group crosses experimental partitions.")

    parts = tuple(frame.loc[frame["split"].eq(name)].copy() for name in PARTITIONS)
    if any(set(part["label"]) != set(labels) for part in parts):
        raise ValueError("All expected labels must occur in every partition.")

    counts = near_duplicate_counts(normalized_text(part) for part in parts)
    if counts:
        raise ValueError(f"Exact or near-duplicate text crosses experimental partitions: {counts}")
    return parts
