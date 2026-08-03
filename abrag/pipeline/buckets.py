from abrag.utils.text import normalize_answer, normalize_text


def should_merge_by_inclusion(a: str, b: str) -> bool:
    """Return True when normalized answers are equal or one includes the other."""
    normalized_a = normalize_text(a)
    normalized_b = normalize_text(b)

    if not normalized_a or not normalized_b:
        return False
    if normalized_a == normalized_b:
        return True
    if min(len(normalized_a), len(normalized_b)) < 4:
        return False

    return normalized_a in normalized_b or normalized_b in normalized_a


class UnionFind:
    """Union-Find for merging answer bucket indices."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        elif self.rank[root_a] > self.rank[root_b]:
            self.parent[root_b] = root_a
        else:
            self.parent[root_b] = root_a
            self.rank[root_a] += 1


def _deduplicate_preserving_order(values):
    seen = set()
    output = []
    for value in values:
        text = (value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def merge_answer_buckets_by_inclusion(buckets):
    """
    Merge answer buckets using normalized string inclusion.

    Inclusion is decided from normalized strings, while the canonical answer is
    selected from the original model-produced surface forms. This matches the
    paper's rule of using the longest original answer in a merged bucket.
    """
    if not buckets:
        return []

    normalized_answers = [
        bucket.get("normalized_answer", "") or "" for bucket in buckets
    ]

    union_find = UnionFind(len(buckets))
    for left in range(len(buckets)):
        for right in range(left + 1, len(buckets)):
            if should_merge_by_inclusion(
                normalized_answers[left],
                normalized_answers[right],
            ):
                union_find.union(left, right)

    groups = {}
    for index in range(len(buckets)):
        groups.setdefault(union_find.find(index), []).append(index)

    merged = []
    for indices in groups.values():
        normalized_variants = []
        raw_variants = []
        member_indices = set()

        for bucket_index in indices:
            bucket = buckets[bucket_index]

            normalized = bucket.get("normalized_answer", "") or ""
            if normalized:
                normalized_variants.append(normalized)

            raw_variants.extend(bucket.get("raw_answers", []) or [])

            for member_index in bucket.get("member_indices", []) or []:
                member_indices.add(int(member_index))

        normalized_variants = _deduplicate_preserving_order(
            normalized_variants
        )
        raw_variants = _deduplicate_preserving_order(raw_variants)

        if raw_variants:
            # `max` retains the first encountered item when lengths tie.
            canonical = max(raw_variants, key=lambda text: len(text.strip()))
        elif normalized_variants:
            canonical = max(
                normalized_variants,
                key=lambda text: len(text.strip()),
            )
        else:
            canonical = ""

        canonical_normalized = normalize_answer(canonical)
        if not canonical_normalized and normalized_variants:
            canonical_normalized = normalized_variants[0]

        merged.append(
            {
                "canonical_answer": canonical,
                "answer_variants": raw_variants,
                "normalized_variants": normalized_variants,
                "normalized_answer": canonical_normalized,
                "raw_answers": raw_variants,
                "member_indices": sorted(member_indices),
                "size": len(member_indices),
            }
        )

    return sorted(
        merged,
        key=lambda bucket: int(bucket.get("size", 0)),
        reverse=True,
    )
