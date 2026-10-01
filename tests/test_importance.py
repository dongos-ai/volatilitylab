"""Tests for src.evaluation.importance (block permutation importance on the holdout).

The walk-forward result is a duck-typed ``types.SimpleNamespace`` with the contract fields
(predictions, models, horizon, feature_names, holdout_start, latest, ...), so these tests do not
import src.models.walkforward or src.features.engineering.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.config import ImportanceConfig
from src.evaluation import importance as I
from src.evaluation.losses import qlike


# --------------------------------------------------------------------------------------
# Stand-in models
# --------------------------------------------------------------------------------------
class OnlyA:
    """vol = scale * 0.2 * exp(0.5 * A); ignores every other column. Records its inputs."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale
        self.calls: list[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.calls.append(X.copy())
        return self.scale * 0.2 * np.exp(0.5 * X["A"].to_numpy(dtype=float))


class HalfHalf:
    """Uses two perfectly correlated copies A and A2 equally: vol = 0.2 * exp(0.25*A + 0.25*A2)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return 0.2 * np.exp(0.25 * X["A"].to_numpy() + 0.25 * X["A2"].to_numpy())


class LogRidge:
    """Real fitted scikit-learn model: Ridge on ln(vol), forecast exp(.)."""

    def __init__(self) -> None:
        self.model = Ridge(alpha=1.0)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogRidge":
        self.model.fit(X, np.log(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(X))


# --------------------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------------------
def ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi**2) * rng.normal()
    return x


def make_setup(n_dev: int = 60, n_hold: int = 180, n_models: int = 3, seed: int = 0,
               scales: tuple[float, ...] = (1.0, 1.1, 0.9)) -> tuple[SimpleNamespace, pd.DataFrame, dict]:
    """Features A (signal, AR(1)), B, C (noise), rowid (unique id); dev rows have A in [-12, -10]
    so any leakage of dev values into the holdout permutation is detectable. Holdout rows are
    split into ``n_models`` consecutive walk-forward refit blocks, each with its own model."""
    rng = np.random.default_rng(seed)
    n = n_dev + n_hold
    idx = pd.bdate_range("2021-01-04", periods=n, name="date")
    a = ar1(n, 0.9, rng)
    a[:n_dev] = rng.uniform(-12, -10, n_dev)
    features = pd.DataFrame({"A": a, "B": rng.normal(size=n), "C": ar1(n, 0.5, rng),
                             "rowid": np.arange(n, dtype=float)}, index=idx)
    segment = np.array(["dev"] * n_dev + ["holdout"] * n_hold)
    refit_date = np.empty(n, dtype="datetime64[ns]")
    refit_date[:n_dev] = idx[0].to_datetime64()
    models: dict[pd.Timestamp, OnlyA] = {}
    owners: dict[int, np.ndarray] = {}
    for k, chunk in enumerate(np.array_split(np.arange(n_dev, n), n_models)):
        refit = idx[chunk[0]]
        refit_date[chunk] = refit.to_datetime64()
        models[refit] = OnlyA(scales[k % len(scales)])
        owners[k] = chunk
    pred_ml = np.empty(n)
    for k, (refit, model) in enumerate(models.items()):
        pos = owners[k]
        pred_ml[pos] = model.scale * 0.2 * np.exp(0.5 * a[pos])
        model.calls.clear()
    pred_ml[:n_dev] = 0.2
    # y close to the model's forecast (the model is informative through A)
    y = 0.2 * np.exp(0.5 * a) * np.exp(rng.normal(0, 0.05, n))
    predictions = pd.DataFrame({
        "y_true": y, "pred_ml": pred_ml, "pred_hist": 0.2, "pred_ewma": 0.2,
        "refit_date": pd.DatetimeIndex(refit_date), "segment": segment,
        "fold": np.where(segment == "holdout", "H", "D1"),
    }, index=idx)
    wf = SimpleNamespace(
        horizon=5, model_name="stand_in", params={}, feature_names=["A", "B", "C", "rowid"],
        predictions=predictions, models=models, holdout_start=idx[n_dev], oos_start=idx[0],
        latest=SimpleNamespace(coverage=0.8), tuning=None, warnings=[],
    )
    return wf, features, owners


GROUPS = {"signal": ["A"], "noise_b": ["B"], "noise_c": ["C"], "ids": ["rowid"]}


# --------------------------------------------------------------------------------------
# block_permutation_indices
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(("n", "L"), [(103, 10), (100, 10), (7, 3), (50, 1), (20, 7)])
def test_block_indices_are_a_permutation_of_contiguous_blocks(n: int, L: int) -> None:
    idx = I.block_permutation_indices(n, L, np.random.default_rng(42))
    assert idx.dtype == np.int64
    assert sorted(idx.tolist()) == list(range(n))
    # Walk the output: every block must start on a multiple of L and continue with
    # consecutive positions up to the block end (the last block may be shorter).
    pos, starts = 0, []
    while pos < n:
        s = int(idx[pos])
        assert s % L == 0
        length = min(L, n - s)
        assert idx[pos:pos + length].tolist() == list(range(s, s + length))
        starts.append(s)
        pos += length
    assert sorted(starts) == list(range(0, n, L))


def test_block_indices_deterministic_and_edge_cases() -> None:
    a = I.block_permutation_indices(200, 20, np.random.default_rng(7))
    b = I.block_permutation_indices(200, 20, np.random.default_rng(7))
    c = I.block_permutation_indices(200, 20, np.random.default_rng(8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.array_equal(I.block_permutation_indices(15, 20, np.random.default_rng(0)), np.arange(15))
    assert I.block_permutation_indices(0, 5, np.random.default_rng(0)).size == 0
    with pytest.raises(ValueError):
        I.block_permutation_indices(10, 0, np.random.default_rng(0))


# --------------------------------------------------------------------------------------
# block_permutation_importance
# --------------------------------------------------------------------------------------
def test_model_using_only_A_ranks_A_first_and_others_zero() -> None:
    wf, features, _ = make_setup()
    cfg = ImportanceConfig(n_repeats=8, block_length=10, random_seed=1)
    res = I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    t = res.table.set_index("feature")
    assert res.table.iloc[0]["feature"] == "A"
    assert t.loc["A", "rank"] == 1
    assert t.loc["A", "mean_increase"] > 0.05
    # B, C and rowid are never read by the model: permuting them cannot change any forecast
    for f in ("B", "C", "rowid"):
        assert t.loc[f, "mean_increase"] == 0.0
        assert t.loc[f, "std_increase"] == 0.0
    assert sorted(t["rank"].tolist()) == [1, 2, 3, 4]
    assert list(res.table.columns) == ["feature", "group", "baseline_qlike", "mean_increase",
                                       "std_increase", "rel_increase_pct", "rank"]
    # baseline = QLIKE of the stored (identical) walk-forward forecasts on the holdout rows
    hold = wf.predictions[wf.predictions["segment"] == "holdout"]
    assert t.loc["A", "baseline_qlike"] == pytest.approx(qlike(hold["y_true"], hold["pred_ml"]), rel=1e-12)
    assert t.loc["A", "rel_increase_pct"] == pytest.approx(
        100 * t.loc["A", "mean_increase"] / t.loc["A", "baseline_qlike"], rel=1e-12)
    assert res.metric == "QLIKE" and res.segment == "holdout"
    assert res.n_eval == len(hold) and res.n_models == 3
    assert res.start == hold.index[0].strftime("%Y-%m-%d") and res.end == hold.index[-1].strftime("%Y-%m-%d")
    assert res.n_repeats == 8 and res.block_length == 10
    assert res.warnings == []
    assert any("causal" in c for c in res.caveats)


def test_mean_increase_matches_manual_block_permutation() -> None:
    # Recompute the importance of A by hand with the same RNG draws.
    wf, features, owners = make_setup(n_models=3)
    cfg = ImportanceConfig(n_repeats=3, block_length=15, random_seed=11)
    res = I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    hold = wf.predictions[wf.predictions["segment"] == "holdout"]
    a = features.loc[hold.index, "A"].to_numpy()
    y = hold["y_true"].to_numpy()
    scale = np.empty(len(hold))
    for k, model in enumerate(wf.models.values()):
        scale[owners[k] - 60] = model.scale  # owner positions are offsets from the dev block
    base = qlike(y, scale * 0.2 * np.exp(0.5 * a))
    rng = np.random.default_rng(11)
    increases = []
    for _ in range(3):
        perm = I.block_permutation_indices(len(hold), 15, rng)
        increases.append(qlike(y, scale * 0.2 * np.exp(0.5 * a[perm])) - base)
    row = res.table.set_index("feature").loc["A"]
    assert row["mean_increase"] == pytest.approx(np.mean(increases), rel=1e-10)
    assert row["std_increase"] == pytest.approx(np.std(increases, ddof=1), rel=1e-10)


def test_each_row_is_predicted_by_its_own_walkforward_model() -> None:
    wf, features, owners = make_setup()
    cfg = ImportanceConfig(n_repeats=4, block_length=10, random_seed=3)
    I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    original = features.to_numpy()  # columns A, B, C, rowid (rowid = absolute position)
    for k, model in enumerate(wf.models.values()):
        own = original[owners[k]]
        assert model.calls, "every walk-forward model must be used"
        seen_exact: set[int] = set()
        for X in model.calls:
            # (rows passed) x (this model's own rows): number of columns that differ
            diffs = (X.to_numpy()[:, None, :] != own[None, :, :]).sum(axis=2)
            # every row sent to this model is one of ITS OWN rows with at most one column
            # (the permuted feature) replaced; rows owned by other models never reach it
            assert (diffs.min(axis=1) <= 1).all()
            exact = np.flatnonzero((diffs == 0).any(axis=0))
            seen_exact.update(owners[k][exact].tolist())
        # the un-permuted re-prediction covers every row the model owns
        assert seen_exact == set(owners[k].tolist())


def test_permuted_values_come_only_from_the_evaluation_segment() -> None:
    wf, features, _ = make_setup()
    cfg = ImportanceConfig(n_repeats=5, block_length=10, random_seed=5)
    I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    hold_a = set(features.loc[wf.predictions["segment"] == "holdout", "A"].tolist())
    for model in wf.models.values():
        for X in model.calls:
            assert set(X["A"].tolist()) <= hold_a  # dev A values lie in [-12, -10]: never used


def test_predictions_are_batched_per_model() -> None:
    wf, features, _ = make_setup(n_models=3)
    cfg = ImportanceConfig(n_repeats=10, block_length=10, random_seed=0)
    I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    # one un-permuted call + one batched call (all repeats x all feature/group sets) per model
    for model in wf.models.values():
        assert len(model.calls) == 2
        rows = len(model.calls[0])
        assert len(model.calls[1]) == 10 * (4 + 4) * rows  # repeats x (4 features + 4 groups) x rows


def test_wrong_model_assignment_is_detected() -> None:
    wf, features, _ = make_setup()
    keys = list(wf.models)
    swapped = dict(wf.models)
    swapped[keys[0]], swapped[keys[1]] = wf.models[keys[1]], wf.models[keys[0]]
    wf.models = swapped
    res = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=2, block_length=10), groups=GROUPS)
    assert any("differ from the stored" in w for w in res.warnings)


def test_missing_model_or_features_raise() -> None:
    wf, features, _ = make_setup()
    wf.models = dict(list(wf.models.items())[1:])
    with pytest.raises(ValueError, match="no fitted model"):
        I.block_permutation_importance(wf, features, ImportanceConfig(), groups=GROUPS)
    wf_none, features_none, _ = make_setup()
    wf_none.models = {k: None for k in wf_none.models}   # models not kept -> clear error, no guessing
    with pytest.raises(ValueError, match="no fitted model"):
        I.block_permutation_importance(wf_none, features_none, ImportanceConfig(), groups=GROUPS)
    wf2, features2, _ = make_setup()
    with pytest.raises(ValueError, match="lacks columns"):
        I.block_permutation_importance(wf2, features2.drop(columns="B"), ImportanceConfig(), groups=GROUPS)
    with pytest.raises(ValueError, match="evaluation date"):
        I.block_permutation_importance(wf2, features2.iloc[:-5], ImportanceConfig(), groups=GROUPS)


def test_fitted_sklearn_model_on_irrelevant_features() -> None:
    rng = np.random.default_rng(123)
    n_train, n_hold = 400, 300
    n = n_train + n_hold
    idx = pd.bdate_range("2018-01-01", periods=n, name="date")
    feats = pd.DataFrame({"A": ar1(n, 0.8, rng), "B": rng.normal(size=n), "C": ar1(n, 0.8, rng)}, index=idx)
    y = 0.2 * np.exp(0.4 * feats["A"].to_numpy() + rng.normal(0, 0.1, n))
    model = LogRidge().fit(feats.iloc[:n_train], y[:n_train])
    refit = idx[n_train]
    predictions = pd.DataFrame({
        "y_true": y, "pred_ml": model.predict(feats), "refit_date": refit,
        "segment": ["dev"] * n_train + ["holdout"] * n_hold,
    }, index=idx)
    wf = SimpleNamespace(horizon=20, feature_names=["A", "B", "C"], predictions=predictions,
                         models={refit: model}, holdout_start=refit, latest=None)
    res = I.block_permutation_importance(wf, feats, ImportanceConfig(n_repeats=10, block_length=20, random_seed=42),
                                         groups={"vol": ["A"], "other_stuff": ["B", "C"]})
    t = res.table.set_index("feature")
    assert t.loc["A", "rank"] == 1
    assert t.loc["A", "mean_increase"] > 0.02
    for f in ("B", "C"):
        assert abs(t.loc[f, "mean_increase"]) < 0.05 * t.loc["A", "mean_increase"]
    g = res.group_table.set_index("group")
    assert g.loc["vol", "rank"] == 1
    assert g.loc["other_stuff", "n_features"] == 2 and g.loc["other_stuff", "features"] == "B, C"


def test_group_importance_joint_permutation_and_correlated_features() -> None:
    wf, features, _ = make_setup(n_models=1, scales=(1.0,))
    features = features.assign(A2=features["A"])
    model = HalfHalf()
    hold = wf.predictions["segment"] == "holdout"
    wf.models = {k: model for k in wf.models}
    wf.predictions.loc[hold, "pred_ml"] = model.predict(features.loc[hold])
    wf.feature_names = ["A", "A2", "B"]
    cfg = ImportanceConfig(n_repeats=6, block_length=10, random_seed=9)
    res = I.block_permutation_importance(wf, features, cfg, groups={"vol": ["A", "A2"], "noise": ["B"]})
    t = res.table.set_index("feature")
    g = res.group_table.set_index("group")
    # Each copy alone carries only half the signal; permuting the group jointly destroys all of it.
    assert g.loc["vol", "mean_increase"] > t.loc["A", "mean_increase"] > 0
    assert g.loc["vol", "mean_increase"] > t.loc["A2", "mean_increase"] > 0
    # the copies enter symmetrically and see the same block orders -> identical importance
    assert t.loc["A", "mean_increase"] == pytest.approx(t.loc["A2", "mean_increase"], rel=1e-12)
    # a singleton group has exactly the importance of its feature (same permutation per repeat)
    assert g.loc["noise", "mean_increase"] == t.loc["B", "mean_increase"] == 0.0
    assert list(res.group_table.columns) == ["group", "n_features", "features", "baseline_qlike", "mean_increase",
                                             "std_increase", "rel_increase_pct", "rank"]


class Contrast:
    """vol = 0.2 * exp(0.5*A + 4*(A - A2)). With A2 == A in the data the contrast term is zero."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        a, a2 = X["A"].to_numpy(dtype=float), X["A2"].to_numpy(dtype=float)
        return 0.2 * np.exp(0.5 * a + 4.0 * (a - a2))


def test_group_members_are_permuted_jointly_with_one_block_order() -> None:
    # If the group {A, A2} is permuted with ONE block order per repeat, A - A2 stays 0 and the
    # permuted forecast is 0.2*exp(0.5*A[perm]). If each member got its own order (a bug), the
    # contrast term 4*(A[p1] - A2[p2]) would explode and the increase would be far larger.
    wf, features, _ = make_setup(n_models=1, scales=(1.0,))
    features = features.assign(A2=features["A"])
    model = Contrast()
    hold = wf.predictions["segment"] == "holdout"
    wf.models = {k: model for k in wf.models}
    wf.predictions.loc[hold, "pred_ml"] = model.predict(features.loc[hold])
    wf.feature_names = ["A", "A2", "B"]
    cfg = ImportanceConfig(n_repeats=4, block_length=12, random_seed=17)
    res = I.block_permutation_importance(wf, features, cfg, groups={"vol": ["A", "A2"], "noise": ["B"]})

    rows = wf.predictions.loc[hold]
    a = features.loc[rows.index, "A"].to_numpy()
    y = rows["y_true"].to_numpy()
    base = qlike(y, 0.2 * np.exp(0.5 * a))
    rng = np.random.default_rng(17)
    group_inc, a_inc, a2_inc = [], [], []
    for _ in range(4):
        p = I.block_permutation_indices(len(rows), 12, rng)
        group_inc.append(qlike(y, 0.2 * np.exp(0.5 * a[p])) - base)                       # A, A2 jointly
        a_inc.append(qlike(y, 0.2 * np.exp(0.5 * a[p] + 4.0 * (a[p] - a))) - base)          # A alone
        a2_inc.append(qlike(y, 0.2 * np.exp(0.5 * a + 4.0 * (a - a[p]))) - base)            # A2 alone
    g = res.group_table.set_index("group")
    t = res.table.set_index("feature")
    assert g.loc["vol", "mean_increase"] == pytest.approx(np.mean(group_inc), rel=1e-10)
    assert t.loc["A", "mean_increase"] == pytest.approx(np.mean(a_inc), rel=1e-10)
    assert t.loc["A2", "mean_increase"] == pytest.approx(np.mean(a2_inc), rel=1e-10)
    # Breaking the A/A2 relationship costs far more than shuffling the pair together.
    assert t.loc["A", "mean_increase"] > 5 * g.loc["vol", "mean_increase"] > 0


def test_caveats_follow_the_evaluated_segment() -> None:
    wf, features, _ = make_setup()
    res = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=2, block_length=10), groups=GROUPS)
    assert res.caveats == list(I.IMPORTANCE_CAVEATS)
    assert any("final holdout" in c for c in res.caveats)
    dev_caveats = I.importance_caveats("dev")
    assert len(dev_caveats) == len(I.IMPORTANCE_CAVEATS)
    assert not any("Computed on the final holdout" in c for c in dev_caveats)
    assert any("Computed on the dev rows, not on the final holdout" in c for c in dev_caveats)
    # The spread over repeats is only permutation noise, and the text must say so.
    assert any("not the sampling uncertainty" in c for c in I.IMPORTANCE_CAVEATS)


def test_singleton_group_equals_feature_importance() -> None:
    wf, features, _ = make_setup()
    res = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=5, block_length=10), groups=GROUPS)
    t = res.table.set_index("feature")
    g = res.group_table.set_index("group")
    assert g.loc["signal", "mean_increase"] == t.loc["A", "mean_increase"]
    assert g.loc["signal", "std_increase"] == t.loc["A", "std_increase"]


def test_feature_groups_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    wf, features, _ = make_setup()
    cfg = ImportanceConfig(n_repeats=2, block_length=10)
    # FEATURE_GROUPS not importable -> every feature is its own group
    monkeypatch.setattr(I, "_load_feature_groups", lambda: None)
    res = I.block_permutation_importance(wf, features, cfg)
    assert (res.table["group"] == res.table["feature"]).all()
    assert sorted(res.group_table["group"]) == ["A", "B", "C", "rowid"]
    # groups available -> unknown features go to "other"
    monkeypatch.setattr(I, "_load_feature_groups", lambda: {"volatility": ["A", "rv_20"], "returns": ["B"]})
    res2 = I.block_permutation_importance(wf, features, cfg)
    groups = dict(zip(res2.table["feature"], res2.table["group"], strict=True))
    assert groups == {"A": "volatility", "B": "returns", "C": "other", "rowid": "other"}
    other = res2.group_table.set_index("group").loc["other"]
    assert other["n_features"] == 2 and other["features"] == "C, rowid"


def test_load_feature_groups_returns_none_when_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "src.features.engineering", None)  # makes the import raise
    assert I._load_feature_groups() is None


def test_determinism_and_seed_dependence() -> None:
    wf, features, _ = make_setup()
    cfg = ImportanceConfig(n_repeats=6, block_length=10, random_seed=42)
    r1 = I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    r2 = I.block_permutation_importance(wf, features, cfg, groups=GROUPS)
    pd.testing.assert_frame_equal(r1.table, r2.table)
    pd.testing.assert_frame_equal(r1.group_table, r2.group_table)
    r3 = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=6, block_length=10, random_seed=43),
                                        groups=GROUPS)
    a1 = r1.table.set_index("feature").loc["A", "mean_increase"]
    a3 = r3.table.set_index("feature").loc["A", "mean_increase"]
    assert a1 != a3


def test_degenerate_configurations_warn() -> None:
    wf, features, _ = make_setup(n_hold=30)
    # block length >= n_eval -> identity permutation -> zero importance, explicit warning
    res = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=3, block_length=50), groups=GROUPS)
    assert (res.table["mean_increase"] == 0.0).all()
    assert any("identity" in w for w in res.warnings)
    # one repeat -> std unavailable (NaN), explicit warning; few blocks -> noisy warning
    res1 = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=1, block_length=10), groups=GROUPS)
    assert res1.table["std_increase"].isna().all()
    assert any("one permutation repeat" in w for w in res1.warnings)
    assert any("noisy" in w for w in res1.warnings)
    with pytest.raises(ValueError):
        I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=0), groups=GROUPS)


def test_other_segment_and_caveats_text() -> None:
    wf, features, _ = make_setup(n_dev=80)
    dev_models = {wf.predictions.index[0]: OnlyA(1.0)}
    dev = wf.predictions["segment"] == "dev"
    wf.predictions.loc[dev, "pred_ml"] = dev_models[wf.predictions.index[0]].predict(features.loc[dev])
    dev_models[wf.predictions.index[0]].calls.clear()
    wf.models = {**wf.models, **dev_models}
    res = I.block_permutation_importance(wf, features, ImportanceConfig(n_repeats=2, block_length=10),
                                         segment="dev", groups=GROUPS)
    assert res.segment == "dev" and res.n_eval == 80 and res.n_models == 1
    assert res.caveats == I.importance_caveats("dev")
    assert not any("Computed on the final holdout" in c for c in res.caveats)
    text = I.IMPORTANCE_CAVEATS_MARKDOWN.lower()
    for phrase in ("block", "correlated", "not causal", "single forecast", "holdout", "tune"):
        assert phrase in text
