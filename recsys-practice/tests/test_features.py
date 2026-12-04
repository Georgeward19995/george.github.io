import pandas as pd

from recsys.data.features import NUMERIC_FEATURES, attach_features, build_vocab
from recsys.data.schema import BEHAVIOR, CATEGORY_ID, DATE, ITEM_ID, USER_ID


def _history():
    ts = int(pd.Timestamp("2017-11-26").timestamp())
    return pd.DataFrame(
        [
            (1, 10, 2, "pv", ts, "2017-11-26"),
            (1, 11, 2, "buy", ts, "2017-11-26"),
            (2, 10, 3, "pv", ts, "2017-11-26"),
        ],
        columns=[USER_ID, ITEM_ID, CATEGORY_ID, BEHAVIOR, "timestamp", DATE],
    )


def test_attach_features_point_in_time():
    samples = pd.DataFrame(
        [(1, 12, "2017-11-27"), (2, 99, "2017-11-27")],
        columns=[USER_ID, ITEM_ID, DATE],
    )
    out = attach_features(samples, _history())
    assert len(out) == 2
    for col in NUMERIC_FEATURES:
        assert col in out.columns
        assert not out[col].isna().any()
    assert out.loc[0, "user_all_cnt"] == 2


def test_build_vocab_reserves_zero():
    vocab = build_vocab(_history())
    assert vocab["user"][1] == 1
    assert vocab["item"][11] == 2
    assert 0 not in vocab["item"].values()
