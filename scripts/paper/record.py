"""The empirical release must not silently present planned observations as forecasts."""

import json
from datetime import datetime
from hashlib import sha256

from .layout import BOLD, DIM, INK, MONO, SOURCE, STUDY, TEAL, L, R, data


def trials(draft):
    receipts = data("pilot.json")
    items = []
    previous = "0" * 64
    issues = {}
    outcomes = {}
    for path, entry in zip(sorted((STUDY / "forward").glob("*.json")), receipts["records"], strict=True):
        event = json.loads(path.read_bytes())
        hashed = event.pop("hash")
        raw = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        assert sha256(raw.encode()).hexdigest() == entry["hash"] == hashed
        assert previous == event["prev"] and entry["seq"] == event["seq"]
        previous = hashed
        row = event["body"]
        if event["type"] == "issue":
            hour = row["start"][11:16]
            published = datetime.fromisoformat(entry["created"])
            slack = (datetime.fromisoformat(row["start"]) - published).total_seconds() - 1
            assert row["start"] == f"2026-12-16T{hour}:00+00:00"
            assert slack >= 0 and hour not in issues
            issues[hour] = (
                hashed,
                row["cutoff"][11:16],
                event["recorded"][11:19],
                entry["created"][11:19],
                int(slack),
            )
        else:
            assert event["type"] == "score" and row["horizon"] in (1, 6)
            assert len(row["results"]) == 4
            key = row["issue"], row["horizon"]
            assert key not in outcomes
            outcomes[key] = row["results"]
    assert previous == receipts["head"]
    for hour in ("06:00", "07:00", "12:00", "13:00", "18:00", "19:00"):
        if hour not in issues:
            if not draft:
                raise ValueError("unpublished forecast")
            items.append([hour, "-", "-", "-", "-", "-"])
            continue
        hashed, cutoff, issued, sent, seconds = issues[hour]
        settled = sum(4 for h in (1, 6) if (hashed, h) in outcomes)
        if settled != 8 and not draft:
            raise ValueError("pending outcomes")
        items.append([hour, cutoff, issued, sent, f"{seconds // 60}m {seconds % 60:02d}s", str(settled)])
    if not draft and (len(issues) != 6 or len(outcomes) != 12):
        raise ValueError("pilot must have six issues and twelve outcomes")
    descriptive = []
    models = ("trailing", "har", "jump", "controls", "rotated", "reversal")
    for h in (1, 6):
        scores = [r["qlike"] for (_, k), results in outcomes.items() if k == h for r in results]
        descriptive.append(
            [
                f"{h}h  /  {len(scores)}",
                *[f"{sum(row[m] for row in scores) / len(scores):.4f}" if scores else "-" for m in models],
            ]
        )
    return items, previous, descriptive


def pilot(b, draft):
    rows, head, descriptive = trials(draft)
    b.pdf.setKeywords(("VolatilityLab draft " if draft else "VolatilityLab record ") + head)
    b.begin(
        "Prospective record" if not draft else "Interim record",
        "What went on record before the outcome?",
        "Six start times test whether a forecast can be published and scored under a real clock. "
        "The windows cover 19 distinct hours. They cannot establish persistent forecast skill.",
        section="record",
    )
    b.para(
        "On 16 December 2026 we used the original four markets, both horizons and all six models. "
        "Each case includes a variance forecast and seven volatility quantiles per model. The schedule "
        "went public at 05:23:19, after the first issue and before its target began. The forecasting code "
        "was already frozen. All times below are UTC."
    )
    b.caption("Table 12    Publication before each target start on 16 December 2026")
    b.table(
        ["Start", "Cutoff", "Recorded", "GitHub", "Lead at least", "Scored"],
        rows,
        [0.13, 0.14, 0.19, 0.18, 0.215, 0.145],
        height=19,
    )
    b.note(
        "Recorded is the ledger time, shown to whole seconds. GitHub is the workflow creation time at "
        "the commit containing the issue. A one-second allowance gives a conservative publication lead. "
        "Scored counts market-horizon cases. Each batch contains eight."
    )
    b.caption("Mean QLIKE across scored cases only")
    b.table(
        ["Hours / n", "Trailing", "HAR", "Jump", "Controls", "Rotated", "Reversal"],
        descriptive,
        [0.145, 0.1425, 0.1425, 0.1425, 0.1425, 0.1425, 0.1425],
        height=18.5,
    )
    b.note(
        "Descriptive only. Seventeen hours appear twice. Moving the starts from 06, 12 and 18 UTC to 07, "
        "13 and 19 UTC reverses the ranking of Controls and Reversal at both horizons."
        if not draft else "These interim losses have no significance tests or selection rule."
    )
    b.heading("Separate clocks for publication and settlement")
    b.para(
        "Each issue reconstructs the last 270 days and one earlier minute close. Public spot data stop at "
        "the cutoff. The forecast window starts one hour later. An outcome can be appended only after "
        "the entire horizon and a further minute. The final six-hour target ends at 01:00 UTC on 17 December. [1]"
    )
    b.para(
        "A SHA-256 digest binds each record to its predecessor. Issue fingerprints cover timestamps and "
        "the normalised close, quote volume and taker-buy fields. Outcome fingerprints cover the ordered "
        "closes. The compressed historical archives have separate byte-level hashes. Provider revisions "
        "can prevent a later replay."
    )
    b.aside(
        "Git author dates are user-controlled. GitHub signed all six forecast trees before their targets. "
        "The verifier checks public workflow times and file contents. Both time sources rely on GitHub. "
        "Keep the final digest to detect a missing or altered tail."
    )
    b.caption("Ledger checkpoint" + ("   /   Interim" if draft else "   /   All six batches settled"))
    b.text(L, b.y + 10, head, 9.7, INK, MONO)
    b.y += 23
    b.link("Pilot design", "pilot.md")
    b.link("Publication receipts", "pilot.json", L + 90)
    b.link("Settlement times", "pilot-results.md", L + 222)
    b.link("Hour selection", "schedule.md", L + 326)
    b.text(
        R,
        b.y + 10,
        "Online verifier",
        9.7,
        TEAL,
        BOLD,
        "right",
        url=SOURCE + "/blob/main/scripts/check_pilot.py",
    )
    b.end()


def reference(b):
    b.begin(
        "Reproducibility",
        "What a second implementation checks",
        "A second solver reproduces all four primary decisions on the same data. "
        "External replication remains open.",
        section="methods",
    )
    b.para(
        "The estimator solves the penalised log-link problem jointly. A separate program decodes all "
        "236 minute ZIPs, reconstructs the target clock and eliminates the intercept analytically. At fixed "
        "slopes b the intercept is log mean(y exp(-z'b)). The reduced Hessian is the weighted covariance "
        "of z plus 0.01 times the identity. This matrix stays positive definite under collinearity."
    )
    b.para(
        "Across 8,560 fits and 286,152 market-horizon rows, the largest discrepancy in a daily mean "
        "loss was 0.00000000233. All 100 reported bootstrap p-values and four Holm values agreed. An "
        "independent inventory calculation reconciled all 368 hypothetical account paths."
    )
    b.heading("Which operations got faster?")
    p = data("evidence/native.json")
    run = data("study-timing.json")["summary"]
    b.table(
        ["Kernel, one worker", "Reference", "C++17", "Ratio"],
        [
            [label, f"{r['reference_ms']:.2f} ms", f"{r['native_ms']:.2f} ms", f"{r['speedup']:.2f}×"]
            for label, r in [
                ("Minute features", p["features"]["timings"][0]),
                ("Rolling quantiles", p["quantiles"]["timings"][0]),
            ]
        ],
        [0.36, 0.23, 0.22, 0.19],
        height=19,
    )
    b.note(
        "Apple M3 Pro. Medians of 24 repetitions per configuration on identical inputs, with one task per "
        "market. NumPy covers 10,339,200 minute slots. Pandas covers 143,076 hourly slots and seven "
        "quantiles. Timings include call overhead and exclude data access, model fitting and reporting."
    )
    b.para(
        "The native implementation shares an ordered tree across seven quantiles, updates rank cursors "
        "and expires observations on a ring by elapsed time. For these seven quantiles and a window of W "
        "hours, updates take O(log W) amortised time and O(W) space. Across eight pairs, median study time "
        f"fell from {run['reference_seconds']:.2f} to {run['native_seconds']:.2f} seconds "
        f"({run['percent_less_time']:.2f}% less), including archive reads, model fits and scoring."
    )
    b.aside(
        "<b>What remains open.</b> The main interaction failed its planned tests. The restriction "
        "addresses a particular extrapolation error. A useful next test would freeze both that rule and "
        "the simpler HAR baseline on another venue before collecting a longer sequence of outcomes. "
        "The present study cannot establish that an advantage would survive a change in market, date or costs."
    )
    b.heading("Data and methods")
    refs = [
        (
            "Binance",
            "Public spot archives, timestamps and file revisions",
            "https://github.com/binance/binance-public-data",
        ),
        (
            "Corsi (2009)",
            "A simple approximate long-memory model of realized volatility",
            "https://doi.org/10.1093/jjfinec/nbp001",
        ),
        (
            "Barndorff-Nielsen & Shephard (2004)",
            "Power and bipower variation with stochastic volatility and jumps",
            "https://doi.org/10.1093/jjfinec/nbh001",
        ),
        (
            "Patton (2011)",
            "Volatility forecast comparison using imperfect volatility proxies",
            "https://doi.org/10.1016/j.jeconom.2010.03.034",
        ),
        (
            "Politis & Romano (1991)",
            "A circular block-resampling procedure for stationary data",
            "https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data",
        ),
        (
            "Holm (1979)",
            "A simple sequentially rejective multiple test procedure",
            "https://www.jstor.org/stable/4615733",
        ),
        (
            "Tardis",
            "Historical trades, quote fields and local arrival timestamps",
            "https://docs.tardis.dev/downloadable-csv-files/data-types",
        ),
        (
            "Gneiting & Raftery (2007)",
            "Strictly proper scoring rules, prediction, and estimation",
            "https://doi.org/10.1198/016214506000001437",
        ),
        (
            "Barndorff-Nielsen et al. (2004)",
            "Regular and modified kernel-based estimators of integrated variance",
            "https://www.nuffield.ox.ac.uk/economics/Papers/2004/w28/RVkernel10.pdf",
        ),
        (
            "Bybit",
            "AVAXUSDT spot trades, daily and monthly archives",
            "https://public.bybit.com/spot/AVAXUSDT/",
        ),
        (
            "Shapley (1953)",
            "A value for n-person games",
            "https://doi.org/10.1515/9781400881970-018",
        ),
    ]
    for i, (label, title, url) in enumerate(refs, 1):
        line = f"[{i}]   {label}    /    {title}"
        b.text(L, b.y + 10, line, 9.4, TEAL, url=url)
        b.y += 16
    b.y += 9
    b.text(L, b.y + 10, "Data access and replay", 9.5, DIM, BOLD)
    b.text(
        L + 123,
        b.y + 10,
        "Public API",
        9.5,
        TEAL,
        url="https://developers.binance.com/en/docs/products/spot/faqs/market_data_only",
    )
    b.link("Second solver", "independent-audit.md", L + 197)
    b.link("Benchmark", "native.md", L + 296)
    b.link("Verification guide", "README.md", L + 389)
    b.end()
