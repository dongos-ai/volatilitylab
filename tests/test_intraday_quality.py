"""Synthetic UTC, decimal and eligibility fixtures plus independent mutations of public counts."""

import io
import zipfile
from copy import deepcopy
from decimal import Decimal

import pandas as pd
import pytest

from scripts import quality
from src.intraday import hourly_check as hourly
from src.intraday import quality_replay as replay
from src.intraday import reserve_clock as clocks
from src.intraday import transaction_check as transactions
from src.intraday.verify import read_json


def packed(name, rows):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as archive:
        archive.writestr(name[:-4] + ".csv", "\n".join(rows) + "\n")
    return b.getvalue()


@pytest.mark.parametrize("name", list(clocks.OVERRUNS))
def test_clock_sensitivity_requires_the_original_defect_and_drops_only_covered_starts(name):
    first, last, following = clocks.OVERRUNS[name]

    def archive(end, next_start=following):
        return packed(
            name,
            [
                f"{s},2,2,2,2,3,{end if s == first else s + 59999},6,1,3,6,0"
                for s in [first - 60000, first, next_start, next_start + 60000]
            ],
        )

    bars = clocks.exclude(clocks.affected(archive(last), name), name)
    assert len(bars) == (2 if following <= last else 3)
    assert pd.Timestamp(first, unit="ms", tz="UTC") not in bars.index
    assert (pd.Timestamp(following, unit="ms", tz="UTC") in bars.index) == (following > last)
    with pytest.raises(ValueError, match="strict clock"):
        clocks.affected(archive(first + 59999), name)
    for bad in (archive(last + 1), archive(last, following + 60000)):
        with pytest.raises(ValueError, match="changed overrun"):
            clocks.affected(bad, name)
    with pytest.raises(ValueError, match="end before"):
        clocks.affected(archive(first - 1), name)


@pytest.mark.parametrize("year,scale", [(2024, 1000), (2025, 1_000_000)])
def test_hour_reconciliation_uses_exact_sums_and_counts_a_short_minute_as_a_gap(tmp_path, year, scale):
    minute = tmp_path / f"ABC-1m-{year}-02.zip"
    hour = tmp_path / f"ABC-1h-{year}-02.zip"
    start = int(pd.Timestamp(f"{year}-02-01", tz="UTC").timestamp()) * scale

    def row(i):
        t = start + 60 * i * scale
        return f"{t},2,2,2,2,0.00000001,{t + 60 * scale - 1},0.00000002,1,0.00000001,0.00000002,0"

    complete = list(map(row, range(60)))
    minute.write_bytes(packed(minute.name, complete))
    good = f"{start},2,2,2,2,0.00000060,{start + 3600 * scale - 1},0.00000120,60,0.00000060,0.00000120,0"
    hour.write_bytes(packed(hour.name, [good]))
    result = hourly.month_check(minute, hour)
    assert result["agree"] == result["minute_complete"] == result["hour_complete"] == 1
    assert result["scheduled"] == (29 if year == 2024 else 28) * 24
    hour.write_bytes(packed(hour.name, [good.replace("0.00000060", "0.00000061", 1)]))
    assert hourly.month_check(minute, hour)["differences"] == [[0, ["base"]]]
    cut = complete[0].replace(str(start + 60 * scale - 1), str(start + 60 * scale - 2))
    minute.write_bytes(packed(minute.name, [cut, *complete[1:]]))
    assert hourly.month_check(minute, hour)["paired"] == 0
    minute.write_bytes(packed(minute.name, [complete[0], *complete]))
    with pytest.raises(ValueError, match="duplicate"):
        hourly.month_check(minute, hour)


def test_raw_trades_are_ordered_deterministically_and_buyer_maker_is_a_sale(tmp_path):
    tape = tmp_path / "ABC-trades-2021-12-24.zip"

    def write(key):
        tape.write_bytes(
            packed(tape.name, ["10,2,1,2,1,True,True", f"{key},3,2,6,1,False,True", "12,4,3,12,3,False,True"])
        )

    write(11)
    trades = list(transactions.transactions(tape, 0))
    assert transactions.values(trades) == (2, 4, 2, 4, 6, 20, 3, 5, 18)
    mid = transactions.values(trades[1:2])
    assert transactions.subset(mid, trades) == {"offset": 1, "tied_boundary": True}
    assert transactions.subset(mid, trades[1:2] * 2) is None
    eps = Decimal("0.00000001")
    assert transactions.differences((*mid[:-1], mid[-1] + eps), trades[1:2]) == ["buy_quote"]
    write(12)
    with pytest.raises(ValueError, match="trade order"):
        list(transactions.transactions(tape, 0))


def test_whole_hour_exclusion_deduplicates_evidence_and_keeps_the_next_minute():
    daily = {k: {"mismatches": []} for k in transactions.DAILY.values()}
    daily["TRXUSDT-trades-2021-12-24.zip"]["mismatches"] = [{"minute": 60}, {"minute": 120}]
    dropped = replay.exclusions(
        {"TRXUSDT-1m-2021-12.zip": {"differences": [[23 * 24 + 1, ["close"]]]}}, daily
    )
    idx = pd.date_range("2021-12-24", tz="UTC", periods=181, freq="min")
    kept = replay.omit(pd.DataFrame(index=idx), dropped["TRXUSDT"])
    assert kept.index.equals(idx[:60].append(idx[-1:]))


def test_comparison_reports_target_start_after_the_embargo_and_rejects_a_different_mask():
    idx = pd.date_range("2023-01-01", tz="UTC", periods=3, freq="h")
    a = pd.DataFrame({"x": [1.0, 1.0, None], "y": [2.0, 2.0, 2.0]}, index=idx)
    b = a.copy()
    b.loc[idx[1], "x"] = 1 + 1e-9
    b.loc[idx[0], "y"] = 2 + 1e-11
    stats = replay.changed(a, b, ["x", "y"])
    assert stats["first_start"] == stats["last_start"] == idx[2].isoformat()
    assert stats["origins"] == stats["values"] == 1
    b.loc[idx[2], "x"] = 1.0
    with pytest.raises(ValueError, match="changed sample"):
        replay.changed(a, b, ["x"])


def test_offline_arithmetic_fails_when_trade_or_session_counts_change():
    result = read_json(quality.RESULT)
    quality.check_days(result["days"])
    quality.check_feed(result["feed"])
    for field in ("reported", "controls"):
        days = deepcopy(result["days"])
        days["TRXUSDT-trades-2021-12-24.zip"][field] += 1
        with pytest.raises(ValueError):
            quality.check_days(days)
    for key, col in [
        ("diagnostics", "ids_missing"),
        ("receiver_interior", "shortfall"),
        ("exchange_last", "count_equal"),
        ("exchange_first", "all_equal"),
    ]:
        feed = deepcopy(result["feed"])
        feed[key][col] += 1
        with pytest.raises(ValueError):
            quality.check_feed(feed)


def test_duplicate_or_excluded_daily_replacements_fail():
    rows = read_json(quality.RESULT)["sensitivity"]["primary"]["days"]
    with pytest.raises(ValueError, match="duplicate"):
        replay.recompute([rows[0], rows[0]])
    for date in ("2022-12-31", "2025-12-31"):
        with pytest.raises(ValueError, match="unknown"):
            replay.recompute([[date, *rows[0][1:]]])


def test_offline_recomputation_needs_no_provider_or_new_estimates(monkeypatch):
    monkeypatch.setattr(quality, "build", lambda *a, **kw: pytest.fail("attempted raw replay"))
    r = quality.verify()
    assert len(r["months"]) == 239
    assert sum(r["totals"][k]["paired"] for k in quality.ASSETS) == 172311
    assert sum(r["totals"][k]["agree"] for k in quality.ASSETS) == 172288
    assert r["sensitivity"]["earlier"]["pooled"]["scored"] == 69893
    scored = r["sensitivity"]["primary"]["scored_changes"]
    assert sum(c["points"]["different"] for c in scored.values()) == 1690
    assert sum(c["model_quantiles"]["different"] for c in scored.values()) == 85097
    assert not any(c["unconditional"]["different"] for c in scored.values())
    for h, benchmarks in r["sensitivity"]["primary"]["scores"].items():
        assert r["sensitivity"]["main"]["ETHUSDT"][h]["point"]["origins"] == 169
        assert all(x["lo"] < 0 < x["hi"] and x["adjusted_p"] == 1 for x in benchmarks.values())
