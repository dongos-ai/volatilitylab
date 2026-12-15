"""Score every origin, then collapse industries before resampling time."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation.losses import qlike_losses
from src.evaluation.paired import block_comparisons, holm
from src.industry.source import Study


def aggregate(frame: pd.DataFrame, plan: Study) -> tuple[dict, pd.DataFrame]:
    """Return industry diagnostics and one equally weighted loss vector per date."""
    p = frame.sort_values(["date", "industry"], ignore_index=True)
    if (
        p.empty
        or p.weighting.nunique() != 1
        or p.horizon.nunique() != 1
        or set(p.industry) != set(plan.members)
        or p.duplicated(["date", "industry"]).any()
        or p[["date", "industry", "label_date"]].isna().any().any()
        or (p.label_date <= p.date).any()
    ):
        raise ValueError("expected one complete industry panel for a horizon and weighting")
    by_date = p.groupby("date")
    if not (by_date.size() == len(plan.members)).all() or (by_date.label_date.nunique() > 1).any():
        raise ValueError("members or target dates differ across industries")
    forecasts = p[list(plan.models)].to_numpy()
    actual = p.actual.to_numpy()[:, None]
    if (
        not np.isfinite(forecasts).all()
        or not np.isfinite(actual).all()
        or (forecasts <= 0).any()
        or (actual < 0).any()
    ):
        raise ValueError("invalid outcome or model forecast")

    q = qlike_losses(np.broadcast_to(actual, forecasts.shape), forecasts)
    losses = pd.DataFrame(q, columns=plan.models)
    industry = losses.groupby(p.industry).mean()
    by_year = losses.groupby([p.industry, p.date.dt.year]).mean()
    details = []
    for name in plan.members:
        details.append(
            {
                "name": name,
                "qlike": industry.loc[name].to_dict(),
                "yearly": [
                    {"year": int(year), **row.to_dict()} for year, row in by_year.loc[name].iterrows()
                ],
            }
        )
    pooled = losses.groupby(p.date).mean()
    metrics = {
        model: {
            "qlike": float(pooled[model].mean()),
            "mae_pp": float(100 * np.mean(np.abs(actual[:, 0] - forecasts[:, i]))),
            "variance_ratio": float(np.mean(actual**2) / np.mean(forecasts[:, i] ** 2)),
        }
        for i, model in enumerate(plan.models)
    }
    daily = by_date[["label_date", "weighting", "horizon"]].first().join(pooled).reset_index()
    stats = {
        "weighting": p.weighting.iloc[0],
        "horizon": int(p.horizon.iloc[0]),
        "observations": len(p),
        "metrics": metrics,
        "industry": details,
    }
    return stats, daily


def _date(ts: pd.Timestamp) -> str:
    return ts.date().isoformat()


def _block_extreme(dates: pd.Series, sums: pd.Series, block: int, best: bool) -> dict:
    end = int(sums.idxmax() if best else sums.idxmin())
    return {
        "start": _date(dates.iloc[end - block + 1]),
        "end": _date(dates.iloc[end]),
        "sum": float(sums.iloc[end]),
    }


def date_statistics(daily: pd.DataFrame, plan: Study) -> dict:
    """All inference can be replayed using only the return-free daily scores."""
    daily = daily.reset_index(drop=True)
    dates = daily.date
    h = int(daily.horizon.iloc[0])
    primary = plan.primary
    if (
        not dates.is_monotonic_increasing
        or not dates.is_unique
        or (daily.label_date <= dates).any()
        or daily.horizon.nunique() != 1
        or daily.weighting.nunique() != 1
        or not daily.label_date.is_monotonic_increasing
        or not daily.label_date.is_unique
        or not np.array_equal(daily.label_date.iloc[:-h].to_numpy(), dates.iloc[h:].to_numpy())
    ):
        raise ValueError("daily losses must share one ordered forecast calendar")
    differences = daily[list(primary.comparators)].sub(daily[primary.model], axis=0)
    tests = [
        block_comparisons(differences.to_numpy(), block, plan.bootstrap_draws, plan.seed)
        for block in (primary.block, *plan.sensitivity_blocks)
    ]
    contrasts = {}
    for i, name in enumerate(primary.comparators):
        d = differences[name]
        rolling = d.rolling(primary.block).sum()
        mean_loss = daily[name].mean()
        contrasts[name] = {
            "delta": float(d.mean()),
            "pct": float(100 * d.mean() / mean_loss) if mean_loss else None,
            "adjusted_p": None,
            "tests": [test[i] for test in tests],
            "offsets": [float(d.iloc[j::h].mean()) for j in range(h)],
            "worst_block": _block_extreme(dates, rolling, primary.block, False),
            "best_block": _block_extreme(dates, rolling, primary.block, True),
        }

    yearly = []
    for year, rows in daily.groupby(dates.dt.year):
        # Omit forecasts made in the year and windows straddling into it.
        # These are influence diagnostics, never used to refit the models.
        keep = (dates.dt.year != year) & (daily.label_date.dt.year != year)
        omit = differences.loc[keep].mean().to_dict() if keep.any() else {}
        yearly.append(
            {
                "year": int(year),
                "dates": len(rows),
                "omit": omit,
                "qlike": rows[list(plan.models)].mean().to_dict(),
            }
        )

    month_ends = daily.groupby(dates.dt.to_period("M")).tail(1)
    path = differences.cumsum().loc[month_ends.index].copy()
    path.insert(0, "date", month_ends.date.map(_date))
    return {
        "dates": len(daily),
        "start": _date(dates.iloc[0]),
        "end": _date(dates.iloc[-1]),
        "last_label": _date(daily.label_date.iloc[-1]),
        "contrasts": contrasts,
        "yearly": yearly,
        "path": path.to_dict("records"),
    }


def adjust_family(panels: Sequence[dict], plan: Study) -> None:
    """Only the named weighting, horizons, comparisons and block enter the family."""
    primary = plan.primary
    selected = [x for x in panels if x["weighting"] == primary.weighting]
    if sorted(x["horizon"] for x in selected) != sorted(plan.horizons):
        raise ValueError("incomplete primary family")
    cells = [panel["contrasts"][name] for panel in selected for name in primary.comparators]
    pvalues = [c["tests"][0]["p"] for c in cells]
    for cell, adjusted in zip(cells, holm(pvalues), strict=True):
        cell["adjusted_p"] = float(adjusted)


def score_study(ledger: pd.DataFrame, plan: Study, *, adjust: bool = True) -> tuple[dict, pd.DataFrame]:
    """Produce a compact evidence packet and a separate daily inference ledger."""
    panels = []
    dates = []
    for weighting in plan.weightings:
        for h in plan.horizons:
            frame = ledger.loc[(ledger.weighting == weighting) & (ledger.horizon == h)]
            panel, daily = aggregate(frame, plan)
            panel.update(date_statistics(daily, plan))
            panels.append(panel)
            dates.append(daily)
    if sum(p["observations"] for p in panels) != len(ledger):
        raise ValueError("unexpected horizon or weighting")
    if adjust:
        adjust_family(panels, plan)
    return {"study": plan.study, "protocol_sha256": plan.digest, "panels": panels}, pd.concat(
        dates, ignore_index=True
    )
