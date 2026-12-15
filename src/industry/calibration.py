"""Delayed rescaling on two disjoint histories, with an ex-post QLIKE decomposition."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.calibration import constant_scale, delayed_scales
from src.evaluation.losses import qlike
from src.industry.audit import (
    audit_member_rows,
    compare_replay,
    read_packet,
    verify_packet,
    write_packet,
)
from src.industry.scoring import score_study
from src.industry.source import PROTOCOL, Study, load_archive

DESIGN = PROTOCOL.parents[1] / "calibration" / "design.json"


@dataclass(frozen=True)
class Era:
    name: str
    start: str
    test_start: str
    end: str


@dataclass(frozen=True)
class CalibrationPlan:
    study: str
    base_protocol: str
    weighting: str
    models: tuple[str, ...]
    windows: tuple[int, ...]
    warmup: int
    eras: tuple[Era, ...]

    @classmethod
    def load(cls, base: Study) -> CalibrationPlan:
        data = json.loads(DESIGN.read_text(encoding="utf-8"))
        if data["base_protocol"] != base.digest:
            raise ValueError("calibration requires the original base protocol")
        for key in ("models", "windows"):
            data[key] = tuple(data[key])
        data["eras"] = tuple(Era(**item) for item in data["eras"])
        return cls(**data)

    @property
    def digest(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def scoring_plan(self, base: Study, era: Era) -> Study:
        if base.digest != self.base_protocol:
            raise ValueError("inconsistent base protocol")
        if self.warmup % base.refit or self.warmup < max(self.windows) + max(base.horizons) - 1:
            raise ValueError("warm-up must preserve the refit phase and cover all matured forecasts")
        columns = (*self.models, *(f"{name}_{w}" for name in self.models for w in self.windows))
        primary = replace(base.primary, model=f"har_ridge_{self.windows[0]}", comparators=("har_ridge",))
        return replace(
            base,
            study=f"{self.study}-{era.name}",
            models=columns,
            primary=primary,
            start=era.start,
            test_start=era.test_start,
            end=era.end,
            weightings=(self.weighting,),
        )


def _account(panel: dict) -> dict:
    """Compare both best constant corrections. Uses no information from the dynamic strategy."""
    gains = {}
    for model in ("har_ridge", "gjr"):
        c = np.array([row["hindsight_multiplier"][model] for row in panel["industry"]])
        if not np.isfinite(c).all() or (c <= 0).any():
            raise ValueError("invalid scale diagnostic")
        gains[model] = float(np.mean(c - 1 - np.log(c)))
        if gains[model] > panel["metrics"][model]["qlike"] + 1e-10:
            raise ValueError("impossible constant scale gain")
    raw = panel["metrics"]["har_ridge"]["qlike"] - panel["metrics"]["gjr"]["qlike"]
    removable = gains["har_ridge"] - gains["gjr"]
    return {
        "raw_gap": raw,
        "constant_gains": gains,
        "removable_gap": removable,
        "residual_gap": raw - removable,
    }


def calibrate(
    ledger: pd.DataFrame, base: Study, plan: CalibrationPlan, era: Era
) -> tuple[dict, pd.DataFrame]:
    """Score feasible corrections first. All hindsight computations are downstream of scoring."""
    spec = plan.scoring_plan(base, era)
    if ledger.empty or ("weighting" in ledger and not ledger.weighting.eq(plan.weighting).all()):
        raise ValueError("expected only the calibration weighting")
    data = []
    for _, group in ledger.groupby(["horizon", "industry"], dropna=False):
        path = group.sort_values("date").copy()
        origin, label = pd.DatetimeIndex(path.date), pd.DatetimeIndex(path.label_date)
        h = int(path.horizon.iloc[0])
        if h not in base.horizons or len(path) <= h or not label[:-h].equals(origin[h:]):
            raise ValueError("invalid label schedule in the calibration ledger")
        if origin.searchsorted(era.test_start) != plan.warmup:
            raise ValueError("wrong number of warm-up forecasts")
        for model in plan.models:
            for window in plan.windows:
                c = delayed_scales(origin, label, path.actual, path[model], window)
                path[f"{model}_{window}"] = path[model] * np.sqrt(c)
        data.append(path.iloc[plan.warmup :])
    scored = pd.concat(data, ignore_index=True).assign(weighting=plan.weighting)
    summary, daily = score_study(scored, spec, adjust=era.name == "earlier")
    summary["design_sha256"] = plan.digest
    for panel in summary["panels"]:
        for item in panel["industry"]:
            rows = scored[(scored.horizon == panel["horizon"]) & (scored.industry == item["name"])]
            factors = {}
            for model in plan.models:
                optimal = constant_scale(rows.actual, rows[model])
                factors[model] = optimal.multiplier
                direct = qlike(rows.actual, rows[model] * np.sqrt(optimal.multiplier))
                compare_replay(item["qlike"][model] - optimal.gain, direct, "scale identity")
            item["hindsight_multiplier"] = factors
        panel["scale"] = _account(panel)
    return summary, daily


def match_recent(daily: pd.DataFrame, base: Study, plan: CalibrationPlan, reference: Path) -> None:
    """The added warm-up must not change any raw loss in the original evaluation period."""
    _, original = read_packet(reference, base)
    original = original[original.weighting == plan.weighting].reset_index(drop=True)
    keys = ["date", "label_date", "weighting", "horizon"]
    if not daily[keys].reset_index(drop=True).equals(original[keys]):
        raise ValueError("recent calibration and original dates differ")
    for model in plan.models:
        if not np.allclose(daily[model], original[model], rtol=1e-5, atol=1e-6):
            raise ValueError(f"recent raw {model} loss differs from the original study")


def verify_era(folder: Path, base: Study, plan: CalibrationPlan, era: Era) -> dict:
    spec = plan.scoring_plan(base, era)
    summary = verify_packet(folder, spec, adjust=era.name == "earlier")
    if summary["design_sha256"] != plan.digest:
        raise ValueError("calibration design mismatch")
    for panel in summary["panels"]:
        compare_replay(_account(panel), panel["scale"], "scale accounting")
    return summary


def run_era(
    folder: Path,
    archive: Path,
    base: Study,
    plan: CalibrationPlan,
    era: Era,
    *,
    download: bool,
    jobs: int,
) -> dict:
    """Start from the archive with no shared histories, fitted objects or prior scores."""
    from src.industry.walk import forecast_panel

    spec = plan.scoring_plan(base, era)
    frame = load_archive(spec, archive, download=download)[plan.weighting]
    first = int(frame.index.searchsorted(era.test_start)) - plan.warmup
    if first < 0:
        raise ValueError("insufficient calibration history")
    fit_plan = replace(
        base,
        start=era.start,
        end=era.end,
        test_start=frame.index[first].date().isoformat(),
        weightings=(plan.weighting,),
    )
    ledger = forecast_panel(frame, fit_plan, jobs=jobs)
    audit_member_rows(frame, ledger.predictions, ledger.refits, fit_plan)
    summary, daily = calibrate(ledger.predictions, base, plan, era)
    if era.name == "recent":
        match_recent(daily, base, plan, PROTOCOL.parent / "evidence")
    folder.mkdir(parents=True, exist_ok=False)
    ledger.predictions.to_parquet(folder / "forecasts.parquet", index=False)
    ledger.refits.to_parquet(folder / "refits.parquet", index=False)
    write_packet(folder / "public", summary, daily)
    return verify_era(folder / "public", base, plan, era)
