import csv
import json
import sys
from html.parser import HTMLParser

import pytest

from kttrade import dashboard


def write(folder, name, rows):
    with (folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def run(tmp_path):
    key = {
        "ticker": "UPRO",
        "horizon": 1,
        "model": "rolling",
        "group": "price",
        "data_version": "</script><script>alert('xss')</script>",
    }
    write(
        tmp_path,
        "scorecard.csv",
        [
            {
                **key,
                "n": 1,
                "regime": "all",
                "pinball": 0.01,
                "mae_bps": 30,
                "open_mae": 0,
                "close_mae": 0,
                "open_coverage": 1,
                "close_coverage": 1,
                "feature_missing": 0,
            }
        ],
    )
    write(
        tmp_path,
        "predictions.csv",
        [
            {
                **key,
                "split": "validation",
                "cutoff": "2024-01-02T23:00Z",
                "target_session": "2024-01-03",
                "actual_gap": 0,
                "actual_intraday": 0,
                "prior_close": 100,
                "open_p10": 90,
                "open_p50": 100,
                "open_p90": 110,
                "close_p10": 85,
                "close_p50": 100,
                "close_p90": 115,
                "calibrated": False,
                "cost_bps": 10,
                "p_profit": 0.55,
            }
        ],
    )
    (tmp_path / "compare.csv").write_text("\n")
    return tmp_path


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        assert "src" not in dict(attrs)
        if tag == "script":
            self.inside = True
            self.blocks.append("")

    def handle_data(self, value):
        if self.inside:
            self.blocks[-1] += value

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside = False


def test_offline_private_cli(run, monkeypatch):
    output = run / "test.html"
    monkeypatch.setattr(sys, "argv", ["dashboard", str(run), str(output)])
    dashboard.main()
    html = output.read_text()
    assert "@@" not in html and "default-src 'none'" in html
    parser = Scripts()
    parser.feed(html)
    data, app = parser.blocks
    assert "innerHTML" not in app
    decoded = json.loads(data)
    assert decoded["version"].startswith("</script>")
    assert decoded["variants"][0]["points"][0]["close"] == [85, 100, 115, 100]
    assert (
        decoded["ledger"]
        == decoded["events"]
        == decoded["journal"]
        == decoded["comparisons"]
        == []
    )


def test_evidence_portfolio_and_forward_views(run):
    write(
        run,
        "announcements.csv",
        [
            {
                "event_id": "</script>",
                "category": "geopolitics",
                "region": "US",
                "tickers": "UPRO|TQQQ",
                "occurred_at": "2024-01-02T18:00Z",
                "available_at": "2024-01-02T18:30Z",
                "source_url": "https://example.org/news",
                "unused": "not in page",
            }
        ],
    )
    write(
        run,
        "ledger.csv",
        [
            {
                "rule": "forecast",
                "stress": i,
                "session": "2024-01-03",
                "equity": 100 - i,
            }
            for i in (1, 2)
        ],
    )
    journal = run / "separate"
    journal.mkdir()
    columns = "ticker session target_session model status locked_at open_p50 close_p50 actual_open actual_close open_error close_error open_covered close_covered"
    write(
        journal,
        "journal.csv",
        [{**dict.fromkeys(columns.split(), ""), "ticker": "UPRO", "status": "pending"}],
    )
    page = dashboard.render(run, journal)
    assert "not in page" not in page
    parser = Scripts()
    parser.feed(page)
    data = json.loads(parser.blocks[0])
    assert data["events"][0]["assets"] == ["UPRO", "TQQQ"]
    assert data["ledger"][1]["equity"] == 98
    assert data["journal"][0]["status"] == "pending"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("validation", "holdout"),
        ("UPRO", "OTHER"),
        ("2024-01-02T23:00Z", "2024-01-02T23:00"),
    ],
)
def test_invalid_inputs(run, old, new):
    path = run / "predictions.csv"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises((KeyError, ValueError)):
        dashboard.render(run)
