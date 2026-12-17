"""Exercise the entire sealed-year path on artificial data only."""

import numpy as np
import pandas as pd
import pytest

from kttrade import evaluation as ev
from kttrade.market import cutoff, sessions


@pytest.mark.parametrize("missing", [True, False])
def test_frozen_year(monkeypatch, tmp_path, missing):
    monkeypatch.setattr(ev, "revision", lambda: "fixture")
    days = sessions("2015-01-02", "2022-12-30")
    frames = []
    for symbol in ("TQQQ", "UPRO"):
        panel = pd.DataFrame(
            {
                "session": days[:-1],
                "target_session": days[1:],
                "ticker": symbol,
                "horizon": 1,
                "cutoff": [cutoff(d) for d in days[:-1]],
                "label_available_at": [cutoff(d) for d in days[1:]],
                "px_volatility": 0.02,
                "prior_close": 100.0,
                "raw_prior_close": 100.0,
                "target_open": 100.0,
                "target_close": 101.0,
                "gap": 0.0,
                "intraday": np.log(1.01),
                "target_distribution": 0.0,
                "target_split": 1.0,
            }
        )
        frames.append(panel)
    path = tmp_path / "artificial.csv"
    fixture = pd.concat(frames)
    fixture.iloc[: -1 if missing else None].to_csv(path, index=False)
    signature = ev.freeze(
        tmp_path,
        as_of="2023-01-02",
        candidate="rolling",
        group="price",
        source_evidence="synthetic test only",
        panel_sha256=ev.digest(path.read_bytes()),
    )
    if missing:
        with pytest.raises(ValueError, match="incomplete"):
            ev.evaluate(tmp_path, path, signature, verified=True)
    else:
        assert (
            ev.evaluate(tmp_path, path, signature, verified=True)["decision"] == "no-go"
        )
        assert (tmp_path / "ledger.csv").exists()
