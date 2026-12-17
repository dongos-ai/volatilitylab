"""Keep reader-facing claims tied to the public evidence, including signs and denominators."""

from __future__ import annotations

import json
import re

import pytest

from src.intraday import ROOT, STUDY


def evidence(folder: str) -> dict:
    return json.loads((STUDY / folder / "summary.json").read_text(encoding="utf-8"))


def signed(value, digits=4):
    return f"{value:+.{digits}f}".replace("-", "−")


def rows(file, heading):
    text = (STUDY / file).read_text(encoding="utf-8")
    table = text.split("| " + heading + " |", maxsplit=1)[1].split("\n\n", 1)[0]
    return [
        [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]
        for line in table.splitlines()[2:]
    ]


def test_four_planned_comparisons_and_transport():
    periods = evidence("evidence")["periods"]
    guide = (STUDY / "README.md").read_text(encoding="utf-8")
    expected = []
    transport = []
    n = 0
    for key, period in periods.items():
        assert f"{period['days']:,}" in guide
        for h, panel in period["panels"].items():
            n += panel["n"]
            assert f"{panel['n']:,}" in guide
            ref = panel["means"]
            for name in ("controls", "jump"):
                comparison = panel["contrasts"][name]
                delta = ref[name] - ref["reversal"]
                assert delta == pytest.approx(comparison["delta"], abs=1e-14)
                gain = signed(100 * delta / ref[name]) + "%"
                if key == "transport":
                    if name == "controls":
                        transport.append(gain)
                    continue
                interval = next(b for b in comparison["blocks"] if b["days"] == 14)
                expected.append(
                    [
                        h + (" hour" if h == "1" else " hours"),
                        name.title(),
                        f"{ref[name]:.6f}",
                        f"{ref['reversal']:.6f}",
                        gain,
                        signed(delta, 6),
                        f"[{signed(interval['lo'], 6)}, {signed(interval['hi'], 6)}]",
                        f"{comparison['adjusted_p']:.4f}",
                    ]
                )
    assert rows("README.md", "Horizon") == expected
    assert " and ".join(transport) in guide
    assert f"{n:,} matched cases per model" in guide


def test_influential_week_and_refits():
    data = evidence("influence")
    text = (STUDY / "README.md").read_text(encoding="utf-8")
    assert f"{data['cohort']['week_share_pct']:.2f}%" in text
    assert f"{data['fit']['event_label_share_pct']:.2f}%" in text
    controls = data["models"]["controls"]
    assert f"from {controls['baseline']['loss']:.3f} to {controls['event_removed']['loss']:.3f}" in text
    assert f"at {controls['placebo']['loss']:.3f}" in text


def test_venue_clock_comparison():
    grids = evidence("venue")["grids"]
    expected = []
    for spacing in ("1", "5", "15"):
        raw = grids[spacing]
        data = raw["last"]
        for key, exchange in (("B", "Binance"), ("Y", "Bybit")):
            series = raw["B"] if key == "B" else data["Y"]
            row = [spacing + " min", exchange, f"{series['event_rv']:.6f}"]
            if data["n_complete"]:
                panel = data["periods"]["full"]
                row.extend(
                    [
                        f"{data['event_shares'][key]:.2%}",
                        f"{data['fits'][key]['slope_168']:.4f}".replace("-", "−"),
                        f"{panel['losses'][key * 3]:.4f}",
                        f"{panel['trailing'][key]:.4f}",
                    ]
                )
            else:
                row.extend(["—"] * 4)
            expected.append(row)
    assert rows("venue.md", "Return spacing") == expected


def test_market_selection_keeps_denominators():
    stats = evidence("universe")
    contrasts = ("reversal_vs_controls", "rotated_vs_controls", "restricted_vs_controls", "restricted_vs_har")
    expected = []
    for key, name in (
        ("all", "All 12"),
        ("endpoint", "Ten at endpoint"),
        ("other", "BUSD and MATIC"),
        ("omit_event", "All 12 except 10–18 Oct 2025"),
    ):
        panel = stats[key]
        expected.append(
            [
                name,
                *(f"{panel[k]:,}" for k in ("dates", "rows", "cases")),
                *(signed(panel["contrasts"][k]["pct"]) + "%" for k in contrasts),
            ]
        )
    assert rows("universe.md", "Sample") == expected


def test_post_hoc_pairing_gains_and_sign_contributions():
    periods = evidence("pairing")["periods"]
    fits, groups, panels = [], [], []
    for period, label in (("primary", "2023–25"), ("transport", "Jan–Nov 2026")):
        for h in ("1", "6"):
            row = periods[period][h]
            panels.append(row)
            fits.append(
                [
                    label,
                    h + "h",
                    *(
                        signed(row[key]) + "%"
                        for key in ("product_vs_controls", "product_vs_reversal", "split_vs_product")
                    ),
                ]
            )
            pieces = [label.removeprefix("Jan–Nov ") + " " + h + "h"]
            for group in (row["negative"], row["nonnegative"]):
                pieces.extend(
                    [f"{group['n']:,}", signed(group["gain"]) + "%", signed(group["contribution_pp"]) + " pp"]
                )
            groups.append(pieces)
    assert rows("pairing.md", "Period") == fits
    assert rows("pairing.md", "Period and horizon") == groups
    markets = [
        [a.removesuffix("USDT"), *(signed(p["markets"][a]["split_vs_product"]) + "%" for p in panels)]
        for a in panels[0]["markets"]
    ]
    assert rows("pairing.md", "Market") == markets
    for change, name in zip(
        rows("pairing.md", "Change"), ["insert_first", "insert_last", "fixed_covariance"], strict=True
    ):
        assert change[1:] == [signed(p[name]) + "%" for p in panels]


def test_warning_switches_and_calendar_sensitivity():
    report = evidence("warning")
    panels = (
        ("all", "all"),
        ("without_week", "omit week"),
        ("without_avax", "omit AVAX"),
        ("before", "before"),
        ("later", "later"),
    )
    changes, baselines = [], []
    for key, label in panels:
        period = report["periods"][key]
        baselines.append(
            [
                label[0].upper() + label[1:],
                f"{period['n']:,}",
                *(f"{period[k]:.6f}" for k in ("controls", "har", "trailing")),
            ]
        )
    for rule in ("gap", "levels"):
        for key, label in panels:
            r = report["periods"][key][rule]
            changes.append(
                [
                    f"{rule.title()}, {label}",
                    *(f"{r[k]:,}" for k in ("alerts", "runs", "wins")),
                    *(f"{r[k]:,.2f}" for k in ("saved", "cost")),
                    f"{r['switched']:.6f}",
                    signed(r["gain_pct"]) + "%",
                ]
            )
    markets = [
        [asset.removesuffix("USDT")]
        + [
            signed(report[sample][asset][rule]["gain_pct"]) + "%"
            for sample in ("markets", "markets_without_week")
            for rule in ("gap", "levels")
        ]
        for asset in sorted(report["markets"])
    ]
    assert rows("warning.md", "Rule and sample") == changes
    assert rows("warning.md", "Sample") == baselines
    assert rows("warning.md", "Market") == markets


def test_exact_moment_table_and_empty_draw_probabilities():
    from scripts import bootstrap_moments as exact

    records = list(exact.results())
    packet = json.loads((STUDY / "bootstrap.json").read_bytes())
    assert len(records) == 100
    assert exact.web_summary(records) == packet
    assert {(r["period"], r["block"]) for r in records if r["probability_zero_count"]} == {
        ("primary", 3),
        ("primary", 7),
    }
    for r in records:
        if r["block"] in (3, 7) and r["period"] == "primary":
            assert f"{r['probability_zero_count']:.2e}" == {3: "3.64e-718", 7: "4.69e-383"}[r["block"]]
    worst = max(records, key=lambda r: abs(r["relative_error"]))
    assert (worst["period"], worst["horizon"], worst["block"], worst["comparator"]) == (
        "transport",
        6,
        56,
        "har",
    )
    note = (STUDY / "bootstrap.md").read_text(encoding="utf-8")
    assert f"{abs(worst['relative_error']):.4%}" in note
    planned = [
        r
        for r in records
        if r["period"] == "primary" and r["block"] == 14 and r["comparator"] in ("controls", "jump")
    ]
    assert rows("bootstrap.md", "Horizon") == [
        [
            f"{r['horizon']}h",
            r["comparator"].title(),
            f"{r['sd']:.9f}",
            f"{r['simulated_sd']:.9f}",
            f"{r['independent_sd']:.9f}",
            f"{r['independent_over_paired']:.2f}×",
        ]
        for r in sorted(planned, key=lambda r: (r["horizon"], r["comparator"]))
    ]
    for r in planned:
        if r["comparator"] == "controls":
            if r["horizon"] == 1:
                assert f"{r['mean']:.9f}" in note and f"{r['observed']:.9f}" in note
            else:
                assert f"{r['correlation']:.8f}" in note


def test_observation_schedules_use_all_four_samples():
    from scripts.observation_schedule import read, results

    contrasts, rms = [], []
    for period, horizons in read()["periods"].items():
        for h, row in horizons.items():
            key = ["2023–25" if period == "primary" else "2026", h]
            metrics = results(row)
            estimates = metrics["means"]
            assert estimates.min() < 0 < estimates.max()
            if period == "primary" and h == "6":
                assert estimates.argmin() == 0
            if period == "primary" and h == "1":
                assert estimates[0] > 0 > estimates[1]
            contrasts.append(
                [
                    *key,
                    *(
                        signed(v, 7)
                        for v in (row["mean"], estimates[0], estimates[1], estimates.min(), estimates.max())
                    ),
                    f"{sum(estimates > 0)}/24",
                ]
            )
            errors = [metrics[k] for k in ("fixed", "independent", "balanced")]
            assert min(errors) > abs(row["mean"])
            rms.append([*key, *(f"{error:.7f}" for error in errors)])
    assert rows("schedule.md", "Period") == contrasts
    assert rows("schedule.md", "Period | Horizon") == rms


def test_public_pilot_tables_follow_the_receipts_and_the_six_start_times():
    from datetime import datetime, timedelta
    from statistics import fmean

    receipt = json.loads((STUDY / "pilot.json").read_bytes())
    events = [json.loads(p.read_bytes()) for p in sorted((STUDY / "forward").glob("*.json"))]
    note = (STUDY / "pilot-results.md").read_text(encoding="utf-8")
    assert len(events) == len(receipt["records"]) == 18
    assert (
        receipt["head"]
        == events[-1]["hash"]
        == "6a42d7f5575ba3532bc3ee3df523c3a4142adaffe12d1f7b0a4d14322fbde972"
    )
    assert receipt["head"] in note
    records = {e["hash"]: r for e, r in zip(events, receipt["records"], strict=True)}
    scores = {(e["body"]["issue"], e["body"]["horizon"]): e for e in events if e["type"] == "score"}
    issues = [e for e in events if e["type"] == "issue"]
    starts = [datetime.fromisoformat(e["body"]["start"]) for e in issues]
    assert [t.hour for t in starts] == [6, 7, 12, 13, 18, 19]
    assert len({s + timedelta(hours=h) for s in starts for h in range(6)}) == 19
    base = "https://github.com/dongos-ai/volatilitylab"

    def timestamp(e):
        r = records[e["hash"]]
        published = datetime.fromisoformat(r["created"])
        suffix = " +1" if published.date() > starts[0].date() else ""
        return f"[{published:%H:%M:%S}{suffix}]({base}/actions/runs/{r['run']})"

    timeline = []
    for t, e in zip(starts, issues, strict=True):
        r = records[e["hash"]]
        slack = int((t - datetime.fromisoformat(r["created"])).total_seconds()) - 1
        url = f"{base}/blob/{r['commit']}/research/intraday/forward/{e['seq']:06d}.json"
        timeline.append(
            [
                f"[{t:%H:%M}]({url})",
                (t - timedelta(hours=1)).strftime("%H:%M"),
                timestamp(e),
                f"{slack // 60}m {slack % 60:02d}s",
                *(timestamp(scores[e["hash"], h]) for h in (1, 6)),
            ]
        )
    assert rows("pilot-results.md", "Target start") == timeline

    models = ("trailing", "har", "jump", "controls", "rotated", "reversal")
    descriptive = []
    for h in (1, 6):
        sample = [row["qlike"] for e in issues for row in scores[e["hash"], h]["body"]["results"]]
        assert len(sample) == 24
        descriptive.append([f"{h}h", "24", *[f"{fmean(row[m] for row in sample):.6f}" for m in models]])
    assert rows("pilot-results.md", "Horizon") == descriptive
    assert [line[1] for line in rows("pilot-results.md", "Quantity")] == ["288", "2,016", "48", "288"]

    from collections import Counter

    coverage = Counter(t + timedelta(hours=k) for t in starts for k in range(6))
    assert Counter(coverage.values()) == {1: 2, 2: 17}
    assert {f["fit"] for e in issues for f in e["body"]["forecasts"]} == {"2026-12-13T00:00:00+00:00"}
    assert "Seventeen of the 19 target hours" in note
    parts = []
    for group in ([6, 12, 18], [7, 13, 19], [6, 7, 12, 13, 18, 19]):
        selected = [e for e, start in zip(issues, starts, strict=True) if start.hour in group]
        label = ", ".join(f"{h:02d}:00" for h in group) if len(group) == 3 else "All six"
        gaps = []
        for h in (1, 6):
            values = [row["qlike"] for e in selected for row in scores[e["hash"], h]["body"]["results"]]
            gaps.append(fmean(v["controls"] for v in values) - fmean(v["reversal"] for v in values))
        parts.append([label, str(4 * len(group)), *[signed(g, 8) for g in gaps]])
    assert rows("pilot-results.md", "Starts in UTC") == parts
    assert all(parts[0][k][0] != parts[1][k][0] for k in (2, 3))


@pytest.mark.parametrize("file", sorted(STUDY.glob("*.md")), ids=lambda p: p.name)
def test_local_links_in_study_notes(file):
    for link in re.findall(r"\]\(([^()]+)\)", file.read_text(encoding="utf-8")):
        if link.startswith(("https://", "http://")):
            continue
        path, _, section = link.partition("#")
        target = (file.parent / path).resolve() if path else file
        assert target.exists() and target.is_relative_to(ROOT), link
        if section:
            headings = re.findall(r"^#+ (.*)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE)
            assert section in [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings], link


def test_warning_limit_table_preserves_the_unresolved_comparison_and_the_two_denominators():
    summary = evidence("reserve")
    assert summary["earlier_status"] == "unresolved"
    assert summary["beats_both_in_both_periods"] is None
    assert "planned 2022 test is unresolved" in (STUDY / "reserve.md").read_text(encoding="utf-8")
    methods = ("controls", "har", "switch", "up", "reserve", "late")
    labels = ["2023–Nov 2026", "12–18 Oct 2025", "All other dates", "2022 sensitivity"]
    table = rows("reserve.md", "Target starts")
    assert len(table) == len(labels)
    for label, period, cells in zip(labels, ("original", "week", "outside", "earlier"), table, strict=True):
        r = summary["pooled"][period]
        assert cells == [
            label,
            f"{r['scored']:,}",
            *(f"{r['means'][k]:.6f}" for k in methods),
            signed(r["gain_pct"]["reserve"]) + "%",
        ]
    details = []
    for period, title in (("original", "2023–26"), ("earlier", "2022 sensitivity")):
        for k, row in sorted(summary["periods"][period].items()):
            details.append(
                [
                    title,
                    k.removesuffix("USDT"),
                    *[str(row[x]) for x in ("alerts", "full", "partial")],
                    *[f"{row['loss'][x]:,.3f}" for x in ("controls", "har", "reserve")],
                    f"{row['peak']:.4f}",
                ]
            )
    assert rows("reserve.md", "Sample") == details


def test_bar_and_feed_checks_match_the_retrospective_tables():
    report = json.loads((STUDY / "quality" / "results.json").read_bytes())
    primary = evidence("evidence")["periods"]["primary"]["panels"]
    after = report["sensitivity"]["primary"]["scores"]
    expected = []
    for h in ("1", "6"):
        for name in ("controls", "jump"):
            v = after[h][name]
            expected.append(
                [
                    h + "h",
                    name.title(),
                    signed(primary[h]["contrasts"][name]["pct"], 6) + "%",
                    signed(v["pct"], 6) + "%",
                    f"{v['adjusted_p']:.4f}",
                ]
            )
    assert rows("quality.md", "Horizon") == expected
    compared = rows("quality.md", "Interior minutes, 00:01 through 23:58 UTC")
    for row, key in zip(compared, ("count_equal", "close_equal", "ohlc_equal", "all_equal"), strict=True):
        assert row[1:] == [
            f"{report['feed'][clock + '_interior'][key]:,}" for clock in ("exchange", "receiver")
        ]
    evidence_text = (STUDY / "quality.md").read_text(encoding="utf-8")
    for field in ("points", "model_quantiles"):
        tally = report["sensitivity"]["primary"]["scored_changes"]
        n = sum(x[field]["total"] for x in tally.values())
        changes = sum(x[field]["different"] for x in tally.values())
        assert f"{changes:,} of {n:,}" in evidence_text
