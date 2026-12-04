import pandas as pd

from recsys.data.preprocess import clean_chunk, split_dates
from recsys.data.schema import RAW_COLUMNS


CFG = {
    "data": {
        "train_start_date": "2017-11-25",
        "train_end_date": "2017-12-01",
        "valid_date": "2017-12-02",
        "test_date": "2017-12-03",
        "behavior_weights": {"pv": 1.0, "fav": 2.0, "cart": 3.0, "buy": 5.0},
    }
}


def test_clean_chunk_filters_invalid_rows():
    ts = int(pd.Timestamp("2017-11-26").timestamp())
    rows = [
        (1, 10, 2, "pv", ts),
        (2, 11, 2, "bad", ts),
        (3, 12, 2, "buy", -1),
        (4, 13, 0, "pv", ts),
        (1, 10, 2, "pv", ts),
    ]
    out = clean_chunk(pd.DataFrame(rows, columns=RAW_COLUMNS), CFG)
    assert len(out) == 1
    assert out.iloc[0]["user_id"] == 1
    assert out.iloc[0]["date"] == "2017-11-26"


def test_split_dates():
    dates = split_dates(CFG)
    assert len(dates["train"]) == 7
    assert dates["valid"] == ["2017-12-02"]
    assert dates["test"] == ["2017-12-03"]
