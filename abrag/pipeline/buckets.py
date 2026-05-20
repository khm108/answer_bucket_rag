from answer_bucket_rag_full.abrag.utils.text import normalize_text


def should_merge_by_inclusion(a: str, b: str) -> bool:
    """Return True when normalized answers are equal or one includes the other."""
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) < 4:
        return False
    return na in nb or nb in na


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
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def merge_answer_buckets_by_inclusion(buckets):
    """Merge answer buckets using normalized string inclusion."""
    if not buckets:
        return []

    answers = [b.get("normalized_answer", "") or "" for b in buckets]
    uf = UnionFind(len(buckets))

    for i in range(len(buckets)):
        for j in range(i + 1, len(buckets)):
            if should_merge_by_inclusion(answers[i], answers[j]):
                uf.union(i, j)

    groups = {}
    for i in range(len(buckets)):
        groups.setdefault(uf.find(i), []).append(i)

    merged = []
    for idxs in groups.values():
        variants = []
        member_set = set()
        for k in idxs:
            v = buckets[k].get("normalized_answer", "") or ""
            if v:
                variants.append(v)
            for mi in buckets[k].get("member_indices", []) or []:
                member_set.add(int(mi))

        canonical = sorted(variants, key=lambda x: (-len(x), x.lower()))[0] if variants else ""
        merged.append(
            {
                "canonical_answer": canonical,
                "answer_variants": sorted(set(variants), key=lambda x: (len(x), x.lower())),
                "normalized_answer": canonical,
                "member_indices": sorted(member_set),
                "size": len(member_set),
            }
        )

    return sorted(merged, key=lambda b: int(b.get("size", 0)), reverse=True)
