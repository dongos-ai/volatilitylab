"""Post hoc influence diagnostic. Never modify the study cohorts or feed a diagnostic back into them."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.models.variance import VarianceFit

from . import PLAN, ROOT, STUDY, digest
from .features import FEATURES, HOUR, clock, design, targets
from .replication_sources import COHORTS, checked_pins, load
from .replication_sources import PUBLIC as REPLICATION
from .verify import match, require
from .walk import scores

SYMBOL = "AVAXUSDT"
FIT = pd.Timestamp("2025-10-12", tz="UTC")
EVENT = pd.Timestamp("2025-10-10 21:00", tz="UTC")  # inclusive start of the shock hour
BOUNDARY = EVENT + pd.Timedelta(minutes=25)
WEEK = 168 * HOUR
H = 6
MODELS = ("controls", "reversal")
TRADES = "AVAXUSDT-trades-2025-10-10.zip"
TRADE_SHA = "bc4a46447b2a2678b8616e984e3ae9670506be2159daca7825b22e360fcaf478"
SITE = STUDY / "influence" / "summary.json"


def sources() -> dict:
    return {
        **{
            p: digest(ROOT / p)
            for p in (
                "research/intraday/design.json",
                "research/intraday/replication/minutes.json",
                "research/intraday/replication/daily.csv.gz",
                "src/intraday/features.py",
                "src/intraday/walk.py",
                "src/intraday/replication_sources.py",
                "scripts/influence.py",
                "src/models/variance.py",
                "src/intraday/influence.py",
                "scripts/audit_intraday.py",
            )
        },
        TRADES: TRADE_SHA,
    }


def calendar(exposed_delta: float) -> dict:
    """Partition the signed sum, including its offsetting negative terms."""
    d = pd.read_csv(REPLICATION / "daily.csv.gz", float_precision="round_trip")
    s = d.query("cohort == 'assets' and horizon == 6 and included == 1").copy()
    require(
        not s.duplicated(["asset", "date"]).any()
        and set(s.asset) == set(COHORTS["assets"].assets)
        and s.groupby("date").size().eq(8).all(),
        "cohort denominator",
    )
    s["date"] = pd.to_datetime(s.date, utc=True)
    s["delta"] = s.controls - s.reversal
    s["week"] = s.date - pd.to_timedelta((s.date.dt.dayofweek + 1) % 7, unit="D")
    complete = s.groupby(["asset", "week"]).filter(lambda z: len(z) == 7)
    weeks = complete.groupby(["asset", "week"])[["controls", "delta"]].mean()
    selected = s.loc[
        (s.asset == SYMBOL) & (s.week == FIT), ["date", "controls", "reversal", "trailing"]
    ].copy()
    require(len(selected) == 7 and s.delta.sum() != 0, "calendar week or signed denominator")
    selected["date"] = selected.date.dt.strftime("%Y-%m-%d")
    week = selected.drop(columns="date").mean().to_dict()
    total = float(24 * s.delta.sum())
    return {
        "n": len(s) * 24,
        "signed_sum": total,
        "week": week,
        "daily": selected.to_dict("records"),
        "week_share_pct": 100 * 168 * (week["controls"] - week["reversal"]) / total,
        "exposed_share_pct": 100 * exposed_delta / total,
        "complete_market_weeks": len(weeks),
        "controls_rank": int(weeks.controls.rank(method="min", ascending=False).at[(SYMBOL, FIT)]),
        "signed_rank": int(weeks.delta.rank(method="min", ascending=False).at[(SYMBOL, FIT)]),
        "peer_max_loss": float(weeks.loc[(slice(None), FIT), "controls"].drop(index=SYMBOL, level=0).max()),
    }


def training(index: pd.DatetimeIndex, refit: pd.Timestamp) -> pd.DatetimeIndex:
    maturity = index + (H + 1) * HOUR
    return index[(maturity > refit - 4320 * HOUR) & (maturity <= refit)]


def overlaps(train: pd.DatetimeIndex, at: pd.Timestamp) -> pd.DatetimeIndex:
    """Origins with target [T+1,T+7) covering [at,at+1)."""
    starts = train + HOUR
    return train[(starts <= at) & (at < starts + H * HOUR)]


def estimate(x, y, train, emit, profile: Callable) -> tuple[np.ndarray, dict]:
    u, v = x.loc[train].to_numpy(), y.loc[train].to_numpy()
    require(np.isfinite(u).all() and np.isfinite(x.loc[emit]).all().all(), "missing forecast feature")
    fit = VarianceFit.train(u, v, PLAN["alpha"])
    pred = fit.variance(x.loc[emit].to_numpy())
    # Check against a separately profiled optimum and the original joint Hessian.
    a, b = profile(u, v)
    error = float(np.max(abs(np.log(pred) - (a + x.loc[emit].to_numpy() @ b))))
    require(error < 1e-7, "independent log variance")
    z = np.column_stack([np.ones(len(train)), (u - fit.center) / fit.scale])
    ratio = v / fit.variance(u)
    penalty = np.diag(np.r_[0, np.full(u.shape[1], PLAN["alpha"])])
    hessian = (z.T * ratio) @ z / len(train) + penalty
    j = x.columns.get_loc("log_168")
    return pred, {
        "n": len(train),
        "slope_168": float(fit.slopes[j] / fit.scale[j]),
        "center_168": float(fit.center[j]),
        "scale_168": float(fit.scale[j]),
        "condition": float(np.linalg.cond(hessian)),
        "gradient": fit.gradient_norm,
        "profile_error": error,
    }


def analyze(hourly: pd.DataFrame, profile: Callable) -> tuple[dict, dict]:
    """All three arms share their feature history, evaluation clock, outcome and penalty."""
    x, y = design(hourly), targets(hourly, H)
    require(x.index.equals(pd.date_range(x.index[0], x.index[-1], freq="h", tz="UTC")), "forecast calendar")
    train = training(x.index, FIT)
    event, placebo = (overlaps(train, t) for t in (EVENT, EVENT - WEEK))
    require(
        len(train) == 4320 and len(event) == len(placebo) == 6 and event.equals(placebo + WEEK),
        "event overlap",
    )
    emit = pd.date_range(FIT, periods=168, freq="h")
    exposed = emit < EVENT + HOUR + WEEK
    gap = x.log_168 - x.log_24
    exposed_n = int(exposed.sum())
    info = {
        "at": FIT.isoformat(),
        "train_n": len(train),
        "removed_n": len(event),
        "event_label_share_pct": float(100 * y.loc[event].sum() / y.loc[train].sum()),
        "train_gap_max": float(gap.loc[train].max()),
        "exposed_gap_min": float(gap.loc[emit[exposed]].min()),
        "exposed_gap_max": float(gap.loc[emit[exposed]].max()),
        "exposed_n": exposed_n,
        "recovered_n": len(emit) - exposed_n,
        "min_exposed_log_168": float(x.log_168.loc[emit[exposed]].min()),
        "max_exposed_log_168": float(x.log_168.loc[emit[exposed]].max()),
        "mean_exposed_log_168": float(x.log_168.loc[emit[exposed]].mean()),
    }
    rows = {}
    for model in MODELS:
        data = x[list(FEATURES[model])]
        rows[model] = {}
        for label, origins in (
            ("baseline", train),
            ("event_removed", train.difference(event)),
            ("placebo", train.difference(placebo)),
        ):
            pred, stats = estimate(data, y, origins, emit, profile)
            loss = scores(y.loc[emit].to_numpy(), pred)
            stats.update(
                loss=float(loss.mean()),
                exposed_loss=float(loss[exposed].mean()),
                recovered_loss=float(loss[~exposed].mean()),
                term_168=stats["slope_168"] * (info["mean_exposed_log_168"] - stats["center_168"]),
                expiry_multiplier=float(pred[exposed_n] / pred[exposed_n - 1]),
            )
            if label == "baseline":
                # The seven UTC dates begin one start earlier than this fit's forecast week.
                previous = training(x.index, FIT - WEEK)
                prior, old = estimate(data, y, previous, emit[:1] - HOUR, profile)
                published = np.r_[scores(y.at[FIT - HOUR], prior), loss[:-1]].reshape(7, 24).mean(axis=1)
                stats.update(
                    previous_slope_168=old["slope_168"],
                    calendar_daily=published.tolist(),
                    calendar_shift=float((scores(y.at[FIT - HOUR], prior)[0] - loss[-1]) / 168),
                )
            rows[model][label] = stats
    return info, rows


def trade_checks(trades: pd.DataFrame, bars: pd.DataFrame) -> dict:
    """Keep exchange order for tied microseconds. Audit the entire day before inspecting the boundary."""
    t = trades
    require(
        t.clock.dtype.kind == "i"
        and t.ident.dtype.kind == "i"
        and (np.diff(t.ident) == 1).all()
        and (np.diff(t.clock) >= 0).all(),
        "trade sequence",
    )
    require(
        t.buyer_maker.dtype == bool
        and np.isfinite(t[["price", "qty", "cash"]]).all().all()
        and (t.price > 0).all()
        and (t.qty > 0).all()
        and np.allclose(t.price * t.qty, t.cash, atol=1e-8, rtol=1e-12),
        "trade fields",
    )
    idx = pd.to_datetime(t.clock, unit="us", utc=True)
    mins = idx.dt.floor("min")
    by = t.groupby(mins)
    marks = by.price.ohlc()
    day = pd.date_range(EVENT.normalize(), periods=1440, freq="min")
    require(marks.index.equals(day), "trade day")
    k = bars.loc[day]
    require(np.array_equal(marks, k[list(marks)]) and np.array_equal(by.size(), k.trades), "minute bars")
    for name, series in (
        ("base", t.qty),
        ("quote", t.cash),
        ("buy_base", t.qty.where(~t.buyer_maker, 0)),
        ("buy", t.cash.where(~t.buyer_maker, 0)),
    ):
        require(np.allclose(series.groupby(mins).sum(), k[name], atol=1e-8, rtol=1e-12), name + " volume")

    # The largest timestamp cluster on this day ends the selected minute.
    i = int(idx.searchsorted(BOUNDARY))
    group = t.loc[t.clock == t.clock.iat[i - 1]]
    prev = BOUNDARY - pd.Timedelta(minutes=1)
    returns = np.log(k.close / k.close.shift())
    vwap = k.quote / k.base
    period = returns.loc[EVENT : EVENT + HOUR - pd.Timedelta(minutes=1)]
    v = float(period.pow(2).sum())
    pair = returns.loc[[prev, BOUNDARY]].to_numpy()
    return {
        "trades": len(t),
        "synced_minutes": len(k),
        "timestamp_trades": len(group),
        "day_max_cluster": int(t.groupby("clock").size().max()),
        "levels": int(group.price.nunique()),
        "notional": float(group.cash.sum()),
        "is_buy": bool((~group.buyer_maker).all()),
        "ascending": bool(group.price.is_monotonic_increasing),
        "gap_ms": float((t.clock.iat[i] - t.clock.iat[i - 1]) / 1000),
        "boundary_return_pct": float(100 * (t.price.iat[i] / t.price.iat[i - 1] - 1)),
        "bridge_drop_pct": float(100 * (pair @ pair - pair.sum() ** 2) / v),
        "vwap_variance_pct": float(100 * np.log(vwap / vwap.shift()).loc[period.index].pow(2).sum() / v),
        "event_trades": int(k.trades.loc[period.index].sum()),
        "event_min_trades": int(k.trades.loc[period.index].min()),
    }


def tape(folder: Path, bars: pd.DataFrame) -> dict:
    filename = folder / TRADES
    checksum = filename.with_suffix(".zip.CHECKSUM").read_text(encoding="ascii").split()
    require(checksum == [TRADE_SHA, TRADES] and digest(filename) == TRADE_SHA, "trade digest")
    with ZipFile(filename) as archive:
        csv = filename.with_suffix(".csv").name
        require(archive.namelist() == [csv] and archive.getinfo(csv).file_size < 128 << 20, "trade archive")
        with archive.open(csv) as stream:
            t = pd.read_csv(stream, header=None, float_precision="round_trip")
    t.columns = ["ident", "price", "qty", "cash", "clock", "buyer_maker", "best"]
    return trade_checks(t, bars)


def replay(cache: Path, trades: Path, profile: Callable) -> dict:
    pins = checked_pins(REPLICATION / "minutes.json")
    bars = load(COHORTS["assets"], SYMBOL, cache, pins)
    checked = tape(trades, bars)
    info, rows = analyze(clock(bars), profile)
    delta = info["exposed_n"] * (
        rows["controls"]["baseline"]["exposed_loss"] - rows["reversal"]["baseline"]["exposed_loss"]
    )
    return {
        "study": "avax-influence-v1",
        "post_hoc": True,
        "inputs": sources(),
        "fit": info,
        "models": rows,
        "tape": checked,
        "cohort": calendar(delta),
    }


def verify(p: dict) -> None:
    """Recompute calendar attribution and identities. Checking raw trades and refits requires replay."""
    require(p["study"] == "avax-influence-v1" and p["post_hoc"] is True, "study")
    match(p["inputs"], sources(), "influence inputs")
    f, rows, t = p["fit"], p["models"], p["tape"]
    require(
        f["at"] == FIT.isoformat()
        and f["train_n"] == 4320
        and f["removed_n"] == 6
        and f["exposed_n"] == 142
        and f["recovered_n"] == 26
        and 0 < f["event_label_share_pct"] < 100
        and f["train_gap_max"] < f["exposed_gap_min"] <= f["exposed_gap_max"]
        and f["min_exposed_log_168"] <= f["mean_exposed_log_168"] <= f["max_exposed_log_168"],
        "fit design",
    )
    delta = f["exposed_n"] * (
        rows["controls"]["baseline"]["exposed_loss"] - rows["reversal"]["baseline"]["exposed_loss"]
    )
    match(p["cohort"], calendar(delta), "attribution")
    require(set(rows) == set(MODELS), "models")
    for model, arms in rows.items():
        require(set(arms) == {"baseline", "event_removed", "placebo"}, "influence arms")
        for label, row in arms.items():
            require(
                row["n"] == (4320 if label == "baseline" else 4314)
                and row["scale_168"] > 0
                and 0 <= row["gradient"] < 1e-9
                and 1 <= row["condition"] < np.inf
                and row["expiry_multiplier"] > 0
                and 0 <= row["profile_error"] < 1e-7
                and min(row["exposed_loss"], row["recovered_loss"]) >= 0,
                f"{model} {label} fit",
            )
            match(
                row["term_168"], row["slope_168"] * (f["mean_exposed_log_168"] - row["center_168"]), "effect"
            )
            match(row["loss"], (142 * row["exposed_loss"] + 26 * row["recovered_loss"]) / 168, "arm loss")
        baseline = arms["baseline"]
        match(
            baseline["loss"] + baseline["calendar_shift"],
            p["cohort"]["week"][model],
            "calendar shift",
            replay=True,
        )
        match(
            arms["baseline"]["calendar_daily"], [d[model] for d in p["cohort"]["daily"]], "daily", replay=True
        )
    require(
        t["synced_minutes"] == 1440
        and t["trades"] >= t["event_trades"] >= t["timestamp_trades"] >= t["levels"] > 0
        and t["timestamp_trades"] == t["day_max_cluster"]
        and t["is_buy"]
        and t["ascending"]
        and t["gap_ms"] > 0
        and t["notional"] > 0
        and -100 < t["boundary_return_pct"] < 0
        and t["event_min_trades"] > 0
        and t["vwap_variance_pct"] > 0
        and 0 < t["bridge_drop_pct"] < 100,
        "trade totals",
    )
