"""Per-term and per-field score explanations for Recipe-based searches.

Kept outside the files hashed by ``engine_id()`` so adding diagnostics never
invalidates existing overnight checkpoints.
"""

import math

from .ranking import Index, Recipe, _check_query, tokens


def explain_search(index: Index, query: str, recipe: Recipe, k: int = 10) -> list[dict]:
    """Return top-``k`` results with per-term and per-field contributions summing to ``score``."""
    _check_query(query)
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive whole number, got {k!r}")
    if not isinstance(recipe, Recipe):
        raise ValueError("explain mode requires a parametric Recipe (not a custom callable)")

    matched_terms = [t for t in dict.fromkeys(tokens(query)) if t in index.postings]
    if not matched_terms:
        return []

    n = len(index.ids)
    count = len(matched_terms)
    per_doc: dict[int, list[dict]] = {}
    for term in matched_terms:
        indices, body_arr, title_arr = index.postings[term]
        idf = math.log((n + 1) / (len(indices) + 0.5))
        idf_w = idf ** recipe.rarity
        for idx_raw, b_raw, t_raw in zip(indices, body_arr, title_arr):
            idx = int(idx_raw)
            body_tf = float(b_raw)
            title_tf = float(t_raw)
            tf = body_tf + recipe.title * title_tf
            norm = recipe.k1 * (1 - recipe.b + recipe.b * float(index.length[idx]))
            term_score = idf_w * (recipe.k1 + 1) * tf / (tf + norm) if tf > 0 else 0.0
            body_share = (term_score * (body_tf / tf)) if tf > 0 else 0.0
            title_share = (term_score * ((recipe.title * title_tf) / tf)) if tf > 0 else 0.0
            per_doc.setdefault(idx, []).append(
                {
                    "term": term,
                    "score": term_score,
                    "body": body_share,
                    "title": title_share,
                }
            )

    results = []
    for idx, items in per_doc.items():
        if recipe.coverage:
            factor = (len(items) / count) ** recipe.coverage
            items = [
                {
                    "term": item["term"],
                    "score": item["score"] * factor,
                    "body": item["body"] * factor,
                    "title": item["title"] * factor,
                }
                for item in items
            ]
        total = sum(item["score"] for item in items)
        if total > 0:
            results.append((idx, total, items))

    # Match Index.top stable ordering: descending score, ties in corpus order.
    results.sort(key=lambda entry: (-entry[1], entry[0]))
    return [
        {
            "id": index.ids[idx],
            "score": total,
            "terms": items,
        }
        for idx, total, items in results[:k]
    ]
