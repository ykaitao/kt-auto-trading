"""Record a protocol before requesting access to verified, held-out observations."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import models
from .strategy import DEFAULT_POLICY, Policy, backtest, performance


def digest(content):
    return hashlib.sha256(content).hexdigest()


def revision():
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock"):
        raise ValueError("commit the research code and lock first")
    return git("rev-parse", "HEAD")


def archive(path, value):
    raw = json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def freeze(
    directory,
    *,
    as_of,
    panel_sha256,
    source_evidence,
    candidate,
    group,
    policy=DEFAULT_POLICY,
):
    """Supply the panel digest from the independent source manifest, without reading labels."""
    if len(panel_sha256) != 64 or not source_evidence.strip():
        raise ValueError("need a verified data manifest")
    if candidate not in models.MODELS or group not in models.GROUPS:
        raise ValueError("unknown specification")
    if candidate in ("rolling", "unchanged", "arima") and group != "price":
        raise ValueError("invalid group")
    spec = {
        "as_of": as_of,
        "dates": models.bounds(as_of),
        "panel_sha256": panel_sha256,
        "source_evidence": source_evidence,
        "revision": revision(),
        "candidate": candidate,
        "group": group,
        "seed": 42,
        "horizon": 1,
        "policy": asdict(policy),
        "calibration": "paired prior fold errors per locked revision",
        "forecasts": ["rolling", "unchanged"],
        "benchmarks": ["cash", "hold", "intraday"],
        "decision": "both paired upper bounds below zero vs rolling, positive stress net, drawdown <= 10%, flat at end",
    }
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return archive(directory / "protocol.json", spec)


def simulate(panel, predictions, model, group, policy=DEFAULT_POLICY):
    keys = ["ticker", "session", "target_session", "horizon"]
    chosen = predictions[
        (predictions.model == model)
        & (predictions.group == group)
        & (predictions.horizon == 1)
    ]
    cols = ["target_open", "target_close", "target_split", "target_distribution"]
    rows = chosen.merge(panel[keys + cols], on=keys, validate="one_to_one", how="left")
    ledger = pd.concat(
        [backtest(rows, policy, stress=s) for s in (1, 2)], ignore_index=True
    )
    return ledger, performance(ledger)


def evaluate(directory, panel, protocol_sha256, *, verified=False):
    """Operational guard for one supervised run. Never call on a development proxy."""
    if verified is not True:
        raise PermissionError(
            "independent verification of the licensed panel is required"
        )
    folder = Path(directory)
    raw = (folder / "protocol.json").read_bytes()
    spec = json.loads(raw)
    if digest(raw) != protocol_sha256 or revision() != spec["revision"]:
        raise PermissionError("protocol or code changed")
    archive(
        folder / "access.json",
        {"at": datetime.now(UTC).isoformat(), "protocol": protocol_sha256},
    )
    content = Path(panel).read_bytes()
    if digest(content) != spec["panel_sha256"]:
        raise PermissionError("data changed")
    from io import BytesIO

    frame = pd.read_csv(BytesIO(content))
    policy = Policy(**spec["policy"])
    model, group = spec["candidate"], spec["group"]
    pred = models.holdout(
        frame,
        data_version=spec["panel_sha256"],
        as_of=spec["as_of"],
        models=tuple(dict.fromkeys([*spec["forecasts"], model])),
        groups=(group,),
        seed=spec["seed"],
        horizons=(1,),
        cost_bps=policy.cost * 20000,
        frozen=True,
    )
    archive(folder / "fits.json", pred.attrs.pop("manifest"))
    from .market import sessions

    first, end = spec["dates"]
    days = sessions(
        first, (pd.Timestamp(end) - pd.Timedelta(days=1)).date().isoformat()
    )
    expected = {(s, d) for s in ("TQQQ", "UPRO") for d in days}
    if set(zip(pred.ticker, pred.target_session)) != expected:
        raise ValueError("incomplete held-out panel")
    comparisons = models.compare(pred)
    ledger, stats = simulate(frame, pred, model, group, policy)
    for name, df in {
        "predictions": pred,
        "scores": models.scorecard(pred),
        "comparisons": comparisons,
        "ledger": ledger,
        "performance": stats,
    }.items():
        df.to_csv(folder / (name + ".csv"), index=False)
    pair = comparisons[
        (comparisons.model == model)
        & (comparisons.group == group)
        & (comparisons.reference_model == "rolling")
    ]
    trade = stats[stats.rule == "forecast"]
    passed = bool(
        len(pair) == 2
        and pair.high.lt(0).all()
        and trade.net.gt(0).all()
        and trade.drawdown.ge(-0.10).all()
        and trade.final_exposure.eq(0).all()
    )
    result = {
        "paper_candidate": passed,
        "live": False,
        "decision": "review for paper testing" if passed else "no-go",
    }
    archive(folder / "decision.json", result)
    return result
