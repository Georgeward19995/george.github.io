import pandas as pd

from recsys.evaluation.metrics import auc, gauc, ndcg_at_k, recall_at_k


def test_recall_and_ndcg():
    pred = [1, 2, 3]
    truth = {1, 4}
    assert recall_at_k(pred, truth, 3) == 0.5
    expected = 1.0 / (1.0 + 1.0 / 1.584962500721156)
    assert abs(ndcg_at_k(pred, truth, 3) - expected) < 1e-6


def test_auc_and_gauc():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "label": [0, 1, 0, 1],
            "score": [0.1, 0.9, 0.2, 0.8],
        }
    )
    assert gauc(df) == 1.0
