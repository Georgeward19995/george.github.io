import pandas as pd

from recsys.data.schema import CANDIDATE_COLUMNS
from recsys.recall.base import RecallStrategy
from recsys.recall.fuse import fuse_candidates


def test_make_frame_schema():
    frame = RecallStrategy.make_frame([1, 1], [10, 11], [0.9, 0.5], "hot")
    assert list(frame.columns) == CANDIDATE_COLUMNS
    assert frame.iloc[0]["rank_in_source"] == 1


def test_rrf_fusion_sums_branch_ranks():
    a = pd.DataFrame(
        {"user_id": [1, 1], "item_id": [10, 11], "score": [2.0, 1.0], "source": ["itemcf"] * 2}
    )
    b = pd.DataFrame(
        {"user_id": [1, 1], "item_id": [11, 12], "score": [5.0, 1.0], "source": ["hot"] * 2}
    )
    fused = fuse_candidates(
        {"itemcf": a, "hot": b},
        method="rrf",
        weights={"itemcf": 1.0, "hot": 1.0},
        rrf_k=60,
        final_top_k=10,
    )
    assert len(fused) == 3
    assert set(fused["item_id"]) == {10, 11, 12}
    item11 = fused[fused["item_id"] == 11].iloc[0]
    assert item11["sources"] == "hot|itemcf"
