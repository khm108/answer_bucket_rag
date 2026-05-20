from answer_bucket_rag_full.abrag.utils.text import normalize_text


def em_and_contains(pred: str, gold_list: list[str]):
    """Compute exact match and contains against normalized gold answers."""
    if not gold_list:
        return {"em": 0.0, "contains": 0.0}

    n_pred = normalize_text(pred)
    if not n_pred:
        return {"em": 0.0, "contains": 0.0}

    em = 0.0
    contains = 0.0
    for g in gold_list:
        n_gold = normalize_text(g)
        if not n_gold:
            continue
        if n_pred == n_gold:
            em = 1.0
        if n_gold in n_pred:
            contains = 1.0
    return {"em": em, "contains": contains}
