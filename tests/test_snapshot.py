import numpy as np
import pandas as pd
import pytest

from alpha_lab.data import snapshot
from alpha_lab.data.loaders import fred
from alpha_lab.data.loaders import yfinance as yfl

DAYS = pd.bdate_range("2020-01-01", "2020-01-14", name="Date")
FIELDS = ["Close", "High", "Low", "Open", "Volume"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "SNAPSHOT_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def yahoo(monkeypatch):
    """A stand-in for ``yf.download`` that records which tickers each call asked for."""
    calls = []

    def download(tickers, start=None, end=None, period=None, **kwargs):
        calls.append((list(tickers), period))
        cols = pd.MultiIndex.from_product([FIELDS, tickers], names=["Price", "Ticker"])
        # A price depends only on (field, ticker, day), however the request was batched.
        df = pd.DataFrame(
            {(f, t): 100.0 * len(t) + ord(t[0]) + FIELDS.index(f) + np.arange(len(DAYS)) / 7
             for f, t in cols},
            index=DAYS, columns=cols,
        )
        if "IEF" in tickers:                       # IEF lists three days later than the rest
            df.loc[DAYS[:3], pd.IndexSlice[:, "IEF"]] = np.nan
        if period is None:
            df = df.loc[(df.index >= pd.Timestamp(start))
                        & (df.index < pd.Timestamp(end or "2100-01-01"))]
        return df

    monkeypatch.setattr(yfl.yf, "download", download)
    return calls


def test_write_is_once_only_logged_and_read_back(root):
    df = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))

    assert snapshot.read("2026-12-25", "fred", "X") is None
    stored = snapshot.write("2026-12-25", "fred", "X", df)

    pd.testing.assert_frame_equal(stored, snapshot.read("2026-12-25", "fred", "X"))
    assert stored["x"].tolist() == [1.0, 2.0]
    with pytest.raises(FileExistsError):
        snapshot.write("2026-12-25", "fred", "X", df)
    with pytest.raises(ValueError, match="no data"):
        snapshot.write("2026-12-25", "fred", "EMPTY", df.iloc[:0])
    with pytest.raises(ValueError, match="plain folder name"):
        snapshot.read("../elsewhere", "fred", "X")

    log = snapshot.manifest("2026-12-25")
    assert log[["source", "key", "rows", "first"]].values.tolist() == [
        ["fred", "X", 2, "2024-01-02 00:00:00"]
    ]
    assert snapshot.manifest("never-used").empty


def test_load_prices_from_a_snapshot_fetches_each_ticker_once(root, yahoo):
    first = yfl.load_prices(["SPY", "IEF"], "2020-01-03", "2020-01-09", snapshot="s1")
    assert yahoo == [(["SPY", "IEF"], "max")]           # full history, not the window

    # A different window and one new ticker: only the new ticker is downloaded.
    wider = yfl.load_prices(["IEF", "GLD", "SPY"], "2020-01-01", None, snapshot="s1")
    assert yahoo[1:] == [(["GLD"], "max")]
    assert list(wider.columns) == ["GLD", "IEF", "SPY"]
    pd.testing.assert_frame_equal(wider.loc[first.index, ["IEF", "SPY"]], first, check_freq=False)

    # Everything is on disk now: no further downloads, identical frame.
    again = yfl.load_prices(["SPY", "IEF"], "2020-01-03", "2020-01-09", snapshot="s1")
    assert len(yahoo) == 2
    pd.testing.assert_frame_equal(again, first)
    assert sorted(snapshot.manifest("s1")["key"]) == ["GLD__adj", "IEF__adj", "SPY__adj"]


def test_snapshot_prices_match_a_live_download_of_the_same_window(root, yahoo):
    args = (["SPY", "IEF"], "2020-01-02", "2020-01-09")   # starts before IEF has data
    live = yfl.load_prices(*args)
    snapped = yfl.load_prices(*args, snapshot="s1")

    assert live.index.max() == pd.Timestamp("2020-01-08")  # ``end`` is exclusive
    assert live["IEF"].isna().sum() == 2
    pd.testing.assert_frame_equal(snapped, live, check_freq=False)

    one = yfl.load_prices("SPY", "2020-01-02", "2020-01-09", field="Open", snapshot="s1")
    pd.testing.assert_frame_equal(
        one, yfl.load_prices("SPY", "2020-01-02", "2020-01-09", field="Open"), check_freq=False
    )


def test_load_series_from_a_snapshot_fetches_each_code_once(root, monkeypatch):
    calls = []

    class Response:
        def __init__(self, code):
            self.text = f"observation_date,{code}\n2024-01-02,5.0\n2024-01-03,.\n2024-01-04,4.0\n"

        def raise_for_status(self):
            pass

    def get(url, params, **kwargs):
        calls.append(params["id"])
        return Response(params["id"])

    monkeypatch.setattr(fred.httpx, "get", get)

    first = fred.load_series("DTB3", start="2024-01-03", snapshot="s1")
    again = fred.load_series(["DTB3", "DGS10"], snapshot="s1")

    assert calls == ["DTB3", "DGS10"]                       # DTB3 was not fetched twice
    assert first["DTB3"].tolist()[1:] == [4.0] and np.isnan(first["DTB3"].iloc[0])
    assert again["DTB3"].dropna().tolist() == [5.0, 4.0]    # the stored series is the full one
    pd.testing.assert_frame_equal(fred.load_series("DTB3", snapshot="s1"), again[["DTB3"]])
    assert len(calls) == 2


def test_an_interrupted_write_leaves_no_series_behind(root, monkeypatch):
    df = pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2024-01-02"]))

    def dies_halfway(frame, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"PAR1 trunc")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(snapshot, "write_parquet", dies_halfway)
        with pytest.raises(KeyboardInterrupt):
            snapshot.write("s1", "fred", "X", df)
    assert snapshot.read("s1", "fred", "X") is None
    assert snapshot.write("s1", "fred", "X", df)["x"].tolist() == [1.0]


def test_names_cannot_escape_or_collide(root):
    with pytest.raises(ValueError, match="plain folder name"):
        snapshot.read("..", "fred", "X")
    df = pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2024-01-02"]))
    snapshot.write("s1", "fred", "A/B", df)
    assert snapshot.read("s1", "fred", "A_B") is None


def test_a_snapshot_does_not_keep_todays_unfinished_bar(root, monkeypatch):
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    raw = pd.DataFrame({"Close": [1.0, 2.0]}, index=[today - pd.Timedelta(days=1), today])
    monkeypatch.setattr(yfl.yf, "download", lambda *a, **k: raw)
    assert yfl.load_prices("BTC-USD", "2020-01-01", snapshot="s1")["BTC-USD"].tolist() == [1.0]


def test_a_ticker_without_data_raises_on_a_live_download(yahoo, monkeypatch):
    monkeypatch.setattr(yfl.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError, match="KRUZ"):
        yfl.load_prices("KRUZ", "2020-01-01")
