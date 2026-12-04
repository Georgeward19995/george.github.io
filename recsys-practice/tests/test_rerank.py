import pandas as pd

from recsys.rerank.rules import apply_rules
from recsys.rerank.scatter import scatter_by_category


def test_apply_rules_filters_purchased_blacklist_and_low_score():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "item_id": [10, 11, 12, 13],
            "score": [0.9, 0.5, 0.8, 0.1],
            "category_id": [1, 1, 2, 2],
        }
    )
    out = apply_rules(
        df,
        bought_items={1: {10}},
        blacklist={12},
        min_score=0.2,
    )
    assert list(out["item_id"]) == [11]


def test_scatter_avoids_adjacent_same_category():
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "item_id": [1, 2, 3, 4],
            "category_id": [1, 1, 2, 2],
            "reason": ["mmr"] * 4,
            "final_rank": [1, 2, 3, 4],
        }
    )
    out = scatter_by_category(df, window=1)
    cats = out["category_id"].tolist()
    assert all(a != b for a, b in zip(cats, cats[1:]))
