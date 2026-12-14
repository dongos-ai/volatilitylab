"""Tests for causal walk-forward Gaussian-mixture regime detection (src/regimes).

Regime-feature frames are built here directly (never via src.features.engineering) with the
columns log_rv_20, mom_20, mom_60, efficiency_60, drawdown_252.

Notation used in comments: m = min_train_size, r = refit_every, usable positions p = 0..N-1.
Walk-forward fits end at T_j = m - 1 + j*r and score rows T_j+1 .. T_j+r, so row p >= m is
scored by the fit ending at m - 1 + r*floor((p - m)/r).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_info, threadpool_limits

from src.config import RegimeConfig
from src.data.errors import InsufficientHistoryError, ResearchError
from src.regimes.gmm import (
    GMM_MAX_ITER,
    PROFILE_COLUMNS,
    PROFILE_LABEL_COLUMNS,
    REGIME_FEATURE_COLUMNS,
    RegimeFitError,
    RegimeResult,
    average_durations,
    compute_profiles,
    current_consistency_note,
    match_components,
    run_lengths,
    run_regime_detection,
    transition_counts,
    transition_matrix,
    walkforward_fit_positions,
)
from src.regimes.labeling import (
    EMPTY_STATE_LABEL,
    MIN_SEPARATION_SD,
    REGIME_DISCLAIMER,
    RETROSPECTIVE_LABEL,
    TREND_WORDS,
    VOL_LEVELS,
    LabelThresholds,
    StateKeyDict,
    classify_drawdown,
    classify_efficiency,
    classify_trend,
    classify_vol_level,
    compute_label_thresholds,
    describe_state,
    disambiguate_labels,
    format_state,
    label_states,
    percentile_cut_points,
    percentile_rank,
    trend_word,
)

COLS = ["log_rv_20", "mom_20", "mom_60", "efficiency_60", "drawdown_252"]


# --------------------------------------------------------------------------------------
# Data builders
# --------------------------------------------------------------------------------------
def switching_close(n: int, seed: int) -> pd.Series:
    """Price path whose daily vol/drift switch among three persistent states."""
    rng = np.random.default_rng(seed)
    vols = (0.007, 0.012, 0.025)
    drifts = (0.0006, 0.0, -0.0012)
    state = 0
    r = np.empty(n)
    for i in range(n):
        if rng.random() < 0.01:
            state = int(rng.integers(0, 3))
        r[i] = drifts[state] + vols[state] * rng.standard_normal()
    idx = pd.bdate_range("2012-01-02", periods=n, name="date")
    return pd.Series(100.0 * np.exp(np.cumsum(r)), index=idx)


def regime_features_from_close(close: pd.Series) -> pd.DataFrame:
    """Trailing regime features computed independently of src.features (row t uses <= t)."""
    r = np.log(close / close.shift(1))
    rv20 = np.sqrt((r**2).rolling(20, min_periods=20).sum() * 252 / 20)
    return pd.DataFrame(
        {
            "log_rv_20": np.log(rv20),
            "mom_20": np.log(close / close.shift(20)),
            "mom_60": np.log(close / close.shift(60)),
            "efficiency_60": r.rolling(60, min_periods=60).sum().abs()
            / r.abs().rolling(60, min_periods=60).sum(),
            "drawdown_252": close / close.rolling(252, min_periods=252).max() - 1.0,
        }
    )


def realistic_usable(n_prices: int = 1150, seed: int = 11) -> pd.DataFrame:
    """Complete (NaN-free) realistic regime-feature rows."""
    return regime_features_from_close(switching_close(n_prices, seed)).dropna()


def block_states(n: int, n_states: int, rng: np.random.Generator, lengths: dict[int, tuple[int, int]],
                 cycle: bool = False) -> np.ndarray:
    """Persistent state path made of blocks; the first n_states blocks visit every state once."""
    out = np.empty(n, dtype=np.int64)
    pos, s, b = 0, 0, 0
    while pos < n:
        lo, hi = lengths[s]
        length = int(rng.integers(lo, hi + 1))
        out[pos : pos + length] = s
        pos += length
        b += 1
        if cycle or b < n_states:
            s = (s + 1) % n_states
        else:
            s = int(rng.choice([x for x in range(n_states) if x != s]))
    return out


def cluster_frame(truth: np.ndarray, centers: np.ndarray, noise: np.ndarray, seed: int,
                  start: str = "2010-01-04") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = centers[truth] + rng.standard_normal((truth.size, centers.shape[1])) * noise
    idx = pd.bdate_range(start, periods=truth.size, name="date")
    return pd.DataFrame(values, index=idx, columns=COLS)


# Four well-separated clusters, listed deliberately NOT in volatility order.
#                    log_rv_20      mom_20  mom_60  eff_60  dd_252
FOUR_CENTERS = np.array([
    [math.log(0.55), -0.08, -0.15, 0.25, -0.35],   # truth 0: stress   -> expected S4
    [math.log(0.08), 0.02, 0.05, 0.35, -0.02],     # truth 1: calm     -> expected S1
    [math.log(0.30), 0.05, 0.08, 0.20, -0.20],     # truth 2: rebound  -> expected S3
    [math.log(0.16), 0.00, 0.00, 0.10, -0.06],     # truth 3: mid      -> expected S2
])
FOUR_EXPECTED_ID = {0: 4, 1: 1, 2: 3, 3: 2}   # ordering by mean log_rv_20 ascending
FOUR_NOISE = np.array([0.05, 0.005, 0.01, 0.02, 0.01])


@pytest.fixture(scope="module")
def realistic_result() -> tuple[pd.DataFrame, RegimeConfig, RegimeResult]:
    usable = realistic_usable()
    cfg = RegimeConfig(n_states=3, min_train_size=300, refit_every=50, n_init=2, min_transition_obs=100)
    return usable, cfg, run_regime_detection(usable, cfg)


@pytest.fixture(scope="module")
def four_cluster_result() -> tuple[pd.DataFrame, np.ndarray, RegimeConfig, RegimeResult]:
    rng = np.random.default_rng(5)
    truth = block_states(1200, 4, rng, {s: (15, 40) for s in range(4)})
    frame = cluster_frame(truth, FOUR_CENTERS, FOUR_NOISE, seed=6)
    cfg = RegimeConfig(n_states=4, min_train_size=300, refit_every=100, n_init=2, min_transition_obs=50)
    assert set(truth[:300]) == {0, 1, 2, 3}, "test setup: every cluster must appear in the first fit"
    return frame, truth, cfg, run_regime_detection(frame, cfg)


# --------------------------------------------------------------------------------------
# Posterior structure
# --------------------------------------------------------------------------------------
def test_posteriors_are_probabilities_that_sum_to_one(realistic_result):
    _, cfg, res = realistic_result
    p = res.probabilities
    assert list(p.columns) == ["S1", "S2", "S3"]
    assert p.index.name == "date"
    assert p.notna().all().all()
    assert (p.to_numpy() >= 0).all() and (p.to_numpy() <= 1).all()
    np.testing.assert_allclose(p.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)
    assert res.n_states == cfg.n_states
    assert res.feature_names == COLS


def test_assignments_equal_argmax_of_posteriors(realistic_result):
    _, _, res = realistic_result
    expected = np.argmax(res.probabilities.to_numpy(), axis=1) + 1
    assert res.assignments.name == "state"
    assert res.assignments.index.equals(res.probabilities.index)
    np.testing.assert_array_equal(res.assignments.to_numpy(), expected)
    assert set(np.unique(res.assignments)) <= {1, 2, 3}


# --------------------------------------------------------------------------------------
# Timing: out-of-sample and no look-ahead
# --------------------------------------------------------------------------------------
def test_first_oos_row_is_after_first_training_end_with_warmup_rows():
    usable = realistic_usable(900, seed=2)
    warm = pd.DataFrame(np.nan, index=pd.bdate_range(end=usable.index[0] - pd.Timedelta(days=1),
                                                     periods=30, name="date"), columns=COLS)
    frame = pd.concat([warm, usable])
    m, r = 250, 40
    cfg = RegimeConfig(n_states=3, min_train_size=m, refit_every=r, n_init=1)
    res = run_regime_detection(frame, cfg)
    n = len(usable)

    first_fit = res.refits.iloc[0]
    # First fit trains on usable rows 0..m-1 (the 30 warm-up NaN rows are dropped first).
    assert first_fit["refit_date"] == usable.index[m - 1]
    assert first_fit["train_end"] == usable.index[m - 1]
    assert first_fit["n_train"] == m
    assert first_fit["train_start"] == usable.index[0]
    # First causal row is usable position m: strictly after the first training end.
    assert res.probabilities.index[0] == usable.index[m]
    assert res.oos_start == usable.index[m]
    assert res.probabilities.index[0] > first_fit["refit_date"]
    assert len(res.probabilities) == n - m
    assert res.probabilities.index.equals(usable.index[m:])

    # Every row is scored by the fit ending at m-1 + r*floor((p-m)/r) (strictly earlier).
    positions = np.arange(m, n)
    expected_fit_pos = m - 1 + r * ((positions - m) // r)
    assert res.fit_dates is not None
    assert pd.DatetimeIndex(res.fit_dates.to_numpy()).equals(usable.index[expected_fit_pos])
    assert (res.fit_dates.to_numpy() < res.probabilities.index.to_numpy()).all()

    wf = res.refits[res.refits["kind"] == "walk_forward"]
    # T_j = m-1 + j*r for T_j < n-1  -> hand count: range(249, n-1, 40)
    assert list(wf["refit_date"]) == list(usable.index[list(range(m - 1, n - 1, r))])
    assert list(wf["n_train"]) == [t + 1 for t in range(m - 1, n - 1, r)]
    assert walkforward_fit_positions(n, m, r) == list(range(m - 1, n - 1, r))
    # Prediction blocks tile [m, n-1] without gaps/overlaps.
    assert int(wf["n_predict"].sum()) == n - m


@pytest.mark.parametrize("cut_kind", ["mid_block", "refit_position"])
def test_no_future_perturbing_later_rows_leaves_earlier_posteriors_bit_identical(realistic_result, cut_kind):
    usable, cfg, base = realistic_result
    m, r = cfg.min_train_size, cfg.refit_every
    c = m + 2 * r + 17 if cut_kind == "mid_block" else m - 1 + 3 * r
    rng = np.random.default_rng(99)
    perturbed = usable.copy()
    noise = rng.standard_normal((len(usable) - c - 1, len(COLS))) * np.array([1.0, 0.2, 0.3, 0.3, 0.2])
    perturbed.iloc[c + 1 :, :] = perturbed.iloc[c + 1 :, :].to_numpy() + noise
    res = run_regime_detection(perturbed, cfg)

    cut_date = usable.index[c]
    before_base = base.probabilities.loc[:cut_date]
    before_pert = res.probabilities.loc[:cut_date]
    assert len(before_base) == c - m + 1
    # Bit-identical, not merely close.
    assert np.array_equal(before_base.to_numpy(), before_pert.to_numpy())
    assert before_base.index.equals(before_pert.index)
    assert base.assignments.loc[:cut_date].equals(res.assignments.loc[:cut_date])
    # Every fit whose training ends at or before the cut is unchanged too: its state descriptions
    # (derived from ITS training rows only), its match distance and its relabel flag.
    cols = ["refit_date", "n_train", "max_match_distance", "relabel_warning", "state_labels"]
    early_base = base.refits.loc[base.refits["train_end"] <= cut_date, cols].reset_index(drop=True)
    early_pert = res.refits.loc[res.refits["train_end"] <= cut_date, cols].reset_index(drop=True)
    # Hand count: fits end at m-1+j*r <= c  ->  j = 0..floor((c-m+1)/r).
    assert len(early_base) == (c - m + 1) // r + 1
    pd.testing.assert_frame_equal(early_base, early_pert, check_exact=True)
    # Sanity: the perturbation did change later posteriors (otherwise the test proves nothing).
    after = base.probabilities.index > cut_date
    assert not np.array_equal(base.probabilities.to_numpy()[after], res.probabilities.to_numpy()[after])


@pytest.mark.parametrize("period, prefix", [(50, 1), (50, 17), (500_000, 129)])
def test_appending_rows_preserves_partial_block_exactly(period, prefix):
    frame = realistic_usable(n_prices=950)
    cfg = RegimeConfig(n_states=3, min_train_size=300, refit_every=period, n_init=1)
    end = cfg.min_train_size + prefix
    partial = run_regime_detection(frame.iloc[:end], cfg)
    extended = run_regime_detection(frame, cfg)
    assert len(partial.probabilities) == prefix
    pd.testing.assert_frame_equal(partial.probabilities, extended.probabilities.iloc[:prefix], check_exact=True)


def test_scored_row_is_not_in_the_training_window_of_its_model(realistic_result):
    """Perturb only row p = T_2 + 1 (first row scored by the third fit). If that fit had trained on
    row p, every other row of its prediction block would change too."""
    usable, cfg, base = realistic_result
    m, r = cfg.min_train_size, cfg.refit_every
    t2 = m - 1 + 2 * r
    p = t2 + 1
    perturbed = usable.copy()
    perturbed.iloc[p, 0] = perturbed.iloc[p, 0] + 3.0          # log_rv_20 + 3 (vol x 20)
    perturbed.iloc[p, 4] = perturbed.iloc[p, 4] - 0.4          # deep drawdown
    res = run_regime_detection(perturbed, cfg)

    b, q = base.probabilities.to_numpy(), res.probabilities.to_numpy()
    k = p - m                                                   # row offset inside probabilities
    block_end = k + r                                           # rows p .. p+r-1 use the fit at T_2
    assert np.array_equal(b[:k], q[:k])
    assert not np.array_equal(b[k], q[k])
    assert np.array_equal(b[k + 1 : block_end], q[k + 1 : block_end])


def _has_extreme_signature(label: str) -> bool:
    return label.startswith("High-vol strong uptrend") and label.endswith("in drawdown")


def test_walk_forward_descriptions_use_training_rows_only(realistic_result):
    """Descriptions are categorical, so small perturbations rarely reveal a leak. Put ONE extreme row
    right after the training end T_2 (vol exp(50), mom_60 = +1000, drawdown = -1000): any state
    whose profile includes it reads "High-vol strong uptrend, ..., in drawdown". Hand check: the
    fit ending at T_3 has m + 3r = 450 training rows, so a state containing the row has mean
    mom_60 >= (1000 - 449*0.5)/450 > 1.7, i.e. > +25% a year after *252/60; mean drawdown
    <= -1000/450 < -0.15; mean vol >= exp(50)/450, above the 80th percentile of the rows (a single
    extreme row cannot move a percentile cut point that far)."""
    usable, cfg, base = realistic_result
    m, r = cfg.min_train_size, cfg.refit_every
    t2 = m - 1 + 2 * r
    perturbed = usable.copy()
    perturbed.iloc[t2 + 1] = [50.0, 0.0, 1000.0, 0.5, -1000.0]
    res = run_regime_detection(perturbed, cfg)
    wf_base = base.refits[base.refits["kind"] == "walk_forward"].reset_index(drop=True)
    wf_pert = res.refits[res.refits["kind"] == "walk_forward"].reset_index(drop=True)
    # Fits ending at T_0, T_1, T_2 never saw row T_2 + 1: identical descriptions (these depend on
    # each fit's own cut points and standard deviations, so any leak of later rows would show).
    assert list(wf_pert.loc[:2, "state_labels"]) == list(wf_base.loc[:2, "state_labels"])
    for raw in wf_pert.loc[:2, "state_labels"]:
        assert not any(_has_extreme_signature(v) for v in json.loads(raw).values())
    # Sanity: the fit ending at T_3 trains on that row, and its descriptions show it.
    assert wf_pert.loc[3, "n_train"] == 450
    assert any(_has_extreme_signature(v) for v in json.loads(wf_pert.loc[3, "state_labels"]).values())
    assert not any(_has_extreme_signature(v) for v in json.loads(wf_base.loc[3, "state_labels"]).values())


def test_truncated_history_reproduces_prefix_posteriors(realistic_result):
    usable, cfg, base = realistic_result
    c = cfg.min_train_size + 3 * cfg.refit_every + 7
    res = run_regime_detection(usable.iloc[: c + 1], cfg)
    cut_date = usable.index[c]
    np.testing.assert_allclose(res.probabilities.to_numpy(), base.probabilities.loc[:cut_date].to_numpy(),
                               rtol=0, atol=1e-12)
    assert res.assignments.equals(base.assignments.loc[:cut_date])


# --------------------------------------------------------------------------------------
# State identity across refits
# --------------------------------------------------------------------------------------
def test_well_separated_clusters_keep_stable_ids_across_refits(four_cluster_result):
    frame, truth, cfg, res = four_cluster_result
    m = cfg.min_train_size
    oos_truth = truth[m:]
    expected = np.array([FOUR_EXPECTED_ID[t] for t in oos_truth])
    # Ids are ordered by mean log_rv_20 at the first fit and carried through every refit.
    np.testing.assert_array_equal(res.assignments.to_numpy(), expected)
    wf = res.refits[res.refits["kind"] == "walk_forward"]
    assert len(wf) == len(range(m - 1, len(frame) - 1, cfg.refit_every)) == 9
    later = res.refits.iloc[1:]
    assert (later["max_match_distance"] < 0.5).all()
    assert not res.refits["relabel_warning"].any()
    assert math.isnan(res.refits.iloc[0]["max_match_distance"])
    # The final fit keeps the same identities too.
    final_truth = truth[-1]
    assert res.current["state_id"] == FOUR_EXPECTED_ID[final_truth]
    assert res.retrospective is not None
    np.testing.assert_array_equal(res.retrospective["state"].to_numpy(),
                                  np.array([FOUR_EXPECTED_ID[t] for t in truth]))


def _reference_regimes(frame: pd.DataFrame, cfg: RegimeConfig):
    """Independent re-implementation of contract §6 with numpy / sklearn / scipy directly.

    Written from the contract, not from src.regimes: z = (x - mean)/std with numpy's population
    std over training rows 0..T only; GaussianMixture on z; first fit ordered by mean log_rv_20
    (column 0); later fits matched to the previous fit's state means in original units, with
    distances divided by the CURRENT training std and optimal assignment. The final fit (T = N-1) is
    matched to the last walk-forward fit.
    Returns (causal posteriors for rows m..N-1, max match distance per fit, final-fit posteriors).
    """
    with threadpool_limits(limits=1):                  # speed only (tiny problems); not a semantic choice
        return _reference_regimes_impl(frame, cfg)


def _reference_regimes_impl(frame: pd.DataFrame, cfg: RegimeConfig):
    X = frame[COLS].to_numpy(dtype=float)
    n, k, m, r = len(X), cfg.n_states, cfg.min_train_size, cfg.refit_every
    probs = np.full((n, k), np.nan)
    max_dist: list[float] = []
    prev_means = None
    final = None
    for t in [*range(m - 1, n - 1, r), n - 1]:
        train = X[: t + 1]
        mu, sd = train.mean(axis=0), train.std(axis=0)
        gm = GaussianMixture(k, covariance_type=cfg.covariance_type, n_init=cfg.n_init, reg_covar=cfg.reg_covar,
                             max_iter=GMM_MAX_ITER, random_state=cfg.random_seed).fit((train - mu) / sd)
        means = gm.means_ * sd + mu
        if prev_means is None:
            order = np.argsort(means[:, 0])
            max_dist.append(float("nan"))
        else:
            cost = np.linalg.norm((prev_means[:, None, :] - means[None, :, :]) / sd, axis=2)
            rows, cols = linear_sum_assignment(cost)
            order = cols[np.argsort(rows)]
            max_dist.append(float(cost[np.arange(k), order].max()))
        prev_means = means[order]
        if t < n - 1:
            stop = min(t + r, n - 1)
            probs[t + 1 : stop + 1] = gm.predict_proba((X[t + 1 : stop + 1] - mu) / sd)[:, order]
        else:
            final = gm.predict_proba((X - mu) / sd)[:, order]
    return probs[m:], np.array(max_dist), final


def test_matches_an_independent_reference_implementation(realistic_result):
    """Catches, e.g., a scaler fitted beyond the training rows, matching scaled by the previous
    fit's std, matching to the first instead of the previous fit, a final fit not matched to the
    last walk-forward fit, or current/retrospective/profiles taken from the wrong fit."""
    usable, cfg, res = realistic_result
    ref_probs, ref_dist, ref_final = _reference_regimes(usable, cfg)
    np.testing.assert_allclose(res.probabilities.to_numpy(), ref_probs, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(res.assignments.to_numpy(), np.argmax(ref_probs, axis=1) + 1)
    assert math.isnan(res.refits["max_match_distance"].iloc[0])
    np.testing.assert_allclose(res.refits["max_match_distance"].to_numpy()[1:], ref_dist[1:], rtol=1e-7)
    # Final fit: current regime, retrospective and profiles.
    np.testing.assert_allclose(list(res.current["probabilities"].values()), ref_final[-1], rtol=0, atol=1e-7)
    assert res.current["state_id"] == int(np.argmax(ref_final[-1])) + 1
    assert res.retrospective is not None
    np.testing.assert_allclose(res.retrospective[["S1", "S2", "S3"]].to_numpy(), ref_final, rtol=0, atol=1e-7)
    ref_counts = np.bincount(np.argmax(ref_final, axis=1), minlength=cfg.n_states)
    np.testing.assert_array_equal(res.profiles["n_train_rows"].to_numpy(), ref_counts)


@pytest.mark.parametrize("covariance_type", ["diag", "tied", "spherical"])
def test_other_covariance_types_keep_ids_on_separated_clusters(four_cluster_result, covariance_type):
    frame, truth, cfg, _ = four_cluster_result
    res = run_regime_detection(frame, replace(cfg, covariance_type=covariance_type))
    np.testing.assert_allclose(res.probabilities.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)
    expected = np.array([FOUR_EXPECTED_ID[t] for t in truth[cfg.min_train_size:]])
    agreement = float(np.mean(res.assignments.to_numpy() == expected))
    assert agreement >= 0.99, f"{covariance_type}: only {agreement:.3f} agreement with the true clusters"
    assert not res.refits["relabel_warning"].any()


def test_match_components_recovers_a_permuted_component_order():
    prev = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ])
    perm = np.array([2, 0, 3, 1])           # new component j == previous state perm[j]
    new = prev[perm]
    order, dist = match_components(prev, new, np.ones(3))
    # Hand-derived inverse permutation: state 0 is new comp 1 (perm[1]=0), state 1 -> comp 3,
    # state 2 -> comp 0, state 3 -> comp 2.
    np.testing.assert_array_equal(order, [1, 3, 0, 2])
    np.testing.assert_allclose(dist, 0.0, atol=1e-15)


def test_match_components_scales_by_current_std():
    prev = np.array([[0.0, 0.0], [10.0, 10.0]])
    new = np.array([[10.3, 10.0], [0.3, 0.0]])  # swapped order, shifted +0.3 in feature 0
    order, dist = match_components(prev, new, np.array([0.5, 4.0]))
    np.testing.assert_array_equal(order, [1, 0])
    # distance = sqrt((0.3/0.5)^2 + (0/4)^2) = 0.6 for both states
    np.testing.assert_allclose(dist, [0.6, 0.6], rtol=1e-12)


def test_match_components_minimises_total_distance_not_greedy():
    # 1-D: previous states at 0 and 1; new components at 0.6 and -2.
    # Greedy (state 0 takes its nearest, 0.6) costs 0.6 + |1-(-2)| = 3.6.
    # Optimal: state 0 -> -2 (2.0), state 1 -> 0.6 (0.4) = 2.4.
    order, dist = match_components(np.array([[0.0], [1.0]]), np.array([[0.6], [-2.0]]), np.array([1.0]))
    np.testing.assert_array_equal(order, [1, 0])
    np.testing.assert_allclose(dist, [2.0, 0.4], rtol=1e-12)


def _jump_frame(jump: bool) -> pd.DataFrame:
    """Two clusters A (all features ~0) and B (~1). If jump, B moves to ~6 from row 400 on."""
    rng = np.random.default_rng(21)
    n = 800
    truth = block_states(n, 2, rng, {0: (10, 30), 1: (10, 30)}, cycle=True)
    centers_old = np.array([[0.0] * 5, [1.0] * 5])
    values = centers_old[truth] + rng.standard_normal((n, 5)) * 0.1
    if jump:
        late_b = (np.arange(n) >= 400) & (truth == 1)
        values[late_b] += 5.0
    return pd.DataFrame(values, index=pd.bdate_range("2011-01-03", periods=n, name="date"), columns=COLS)


def test_relabel_warning_when_a_cluster_moves_far():
    cfg = RegimeConfig(n_states=2, min_train_size=400, refit_every=100, n_init=2)
    res = run_regime_detection(_jump_frame(jump=True), cfg)
    wf = res.refits[res.refits["kind"] == "walk_forward"].reset_index(drop=True)
    # Fits end at rows 399, 499, 599, 699. The first fit that sees the moved cluster is the one
    # ending at row 499; later fits match against a previous fit that already saw the move.
    assert list(wf["relabel_warning"]) == [False, True, False, False]
    assert wf.loc[1, "max_match_distance"] > cfg.relabel_distance_warning
    # Hand estimate for the fit through row 499 (per feature; noise sd 0.1 is negligible):
    # rows 0..499 hold ~250 A rows at 0, ~200 old B rows at 1 and ~50 moved B rows at 6.
    # Training mean = (200*1 + 50*6)/500 = 1.0; variance = (250*1 + 200*0 + 50*25)/500 = 3,
    # so the CURRENT training std = sqrt(3) = 1.73. The two components separate {A + old B}
    # (mean 200/450 = 0.44) from {moved B} (mean 6). Previous state B (at 1) is matched to the
    # moved component: distance = sqrt(5) * (6 - 1) / 1.73 = 6.5. Previous state A (at 0) is
    # matched to 0.44: sqrt(5) * 0.44 / 1.73 = 0.57. The swapped matching would cost
    # sqrt(5)*6/1.73 + sqrt(5)*0.56/1.73 = 7.75 + 0.72 = 8.47 > 6.5 + 0.57 = 7.07.
    assert 5.0 < wf.loc[1, "max_match_distance"] < 8.0
    # One consolidated warning (not one per refit) naming the flagged date and the count.
    flagged = [w for w in res.warnings if "moved more than" in w]
    assert len(flagged) == 1
    assert wf.loc[1, "refit_date"].date().isoformat() in flagged[0]
    assert f"at 1 of {len(res.refits)} fits" in flagged[0]
    # Later (unflagged) refit dates are not named.
    assert wf.loc[2, "refit_date"].date().isoformat() not in flagged[0]


def test_no_relabel_warning_without_a_move_and_threshold_controls_it():
    frame = _jump_frame(jump=False)
    cfg = RegimeConfig(n_states=2, min_train_size=400, refit_every=100, n_init=2)
    res = run_regime_detection(frame, cfg)
    assert not res.refits["relabel_warning"].any()
    assert not any("moved more than" in w for w in res.warnings)
    # A tiny threshold flags every matched refit (sampling noise alone moves means a little).
    tiny = run_regime_detection(frame, RegimeConfig(n_states=2, min_train_size=400, refit_every=100,
                                                    n_init=2, relabel_distance_warning=1e-9))
    assert list(tiny.refits["relabel_warning"]) == [False] + [True] * (len(tiny.refits) - 1)
    flagged = [w for w in tiny.warnings if "moved more than" in w]
    n_fits = len(tiny.refits)                     # 4 walk-forward fits + the final fit = 5
    assert n_fits == 5
    assert len(flagged) == 1 and f"at {n_fits - 1} of {n_fits} fits" in flagged[0]


# --------------------------------------------------------------------------------------
# Profiles and labels
# --------------------------------------------------------------------------------------
THREE_CENTERS = np.array([
    #  log_rv_20       mom_20  mom_60  eff_60  dd_252
    [math.log(0.10), 0.02, 0.05, 0.40, -0.02],   # calm
    [math.log(0.20), 0.00, 0.00, 0.10, -0.05],   # mid
    [math.log(0.50), -0.10, -0.12, 0.30, -0.30],  # stress
])


@pytest.fixture(scope="module")
def three_cluster_result():
    rng = np.random.default_rng(8)
    # Cycle calm -> mid -> high with mean lengths 40/20/40 (shares ~40%/20%/40%).
    truth = block_states(1000, 3, rng, {0: (35, 45), 1: (15, 25), 2: (35, 45)}, cycle=True)
    frame = cluster_frame(truth, THREE_CENTERS, np.array([0.05, 0.005, 0.005, 0.02, 0.01]), seed=9)
    cfg = RegimeConfig(n_states=3, min_train_size=300, refit_every=100, n_init=2)
    return frame, truth, cfg, run_regime_detection(frame, cfg)


# Four clusters whose labels are fixed by the rules with wide margins. Shares (block lengths)
# ~30/30/20/20%, so sorted by vol the clusters occupy row percentiles 0-30, 30-60, 60-80, 80-100
# and a cluster mean sits near the middle of its range: ~15 (< 20: Very low), ~45 (40-60:
# Moderate), ~70 (60-80: Elevated), ~90 (> 80: High). Efficiency sorted: B 0.04 (0-30), C 0.20,
# D 0.30, A 0.45 (70-100), so e25 lies inside B (B mean ~15th pct: choppy) and e75 inside A (A
# mean ~85th pct: persistent trend). mom_60 *4.2: A +29.4% (> 25%: strong uptrend), B 0%
# (sideways), C -12.6% (downtrend), D -42% (strong downtrend). Drawdown: A -1% (> -3%: near
# highs), B -6%, C -12% (no qualifier), D -30% (< -15%: in drawdown).
LABEL_CENTERS = np.array([
    #  log_rv_20       mom_20  mom_60  eff_60  dd_252
    [math.log(0.07), 0.03, 0.07, 0.45, -0.01],     # A
    [math.log(0.12), 0.00, 0.00, 0.04, -0.06],     # B
    [math.log(0.20), -0.01, -0.03, 0.20, -0.12],   # C
    [math.log(0.40), -0.05, -0.10, 0.30, -0.30],   # D
])
LABEL_NOISE = np.array([0.03, 0.005, 0.005, 0.01, 0.005])
LABEL_EXPECTED = {
    1: "Very low-vol strong uptrend, persistent trend, near highs",
    2: "Moderate-vol sideways, choppy",
    3: "Elevated-vol downtrend",
    4: "High-vol strong downtrend, in drawdown",
}


@pytest.fixture(scope="module")
def label_cluster_result():
    rng = np.random.default_rng(30)
    truth = block_states(1000, 4, rng, {0: (25, 35), 1: (25, 35), 2: (15, 25), 3: (15, 25)}, cycle=True)
    frame = cluster_frame(truth, LABEL_CENTERS, LABEL_NOISE, seed=31)
    cfg = RegimeConfig(n_states=4, min_train_size=300, refit_every=100, n_init=2)
    return frame, truth, cfg, run_regime_detection(frame, cfg)


def test_labels_follow_cluster_characteristics(label_cluster_result):
    frame, truth, _, res = label_cluster_result
    assert dict(res.labels) == LABEL_EXPECTED
    prof = res.profiles
    # The words shown next to each label are the ones the label was built from.
    assert list(prof["vol_level"]) == ["Very low-vol", "Moderate-vol", "Elevated-vol", "High-vol"]
    assert list(prof["trend"]) == ["strong uptrend", "sideways", "downtrend", "strong downtrend"]
    assert list(prof["efficiency_level"]) == ["persistent trend", "choppy", "", ""]
    assert list(prof["drawdown_level"]) == ["near highs", "", "", "in drawdown"]
    assert list(prof["in_drawdown"]) == [False, False, False, True]
    assert list(prof["near_highs"]) == [True, False, False, False]
    assert list(prof["comparison"]) == ["", "", "", ""]          # distinct without comparatives
    assert list(prof["base_label"]) == list(prof["label"])
    assert res.display_labels()[4] == "S4 · High-vol strong downtrend, in drawdown"
    # Percentile ranks agree with the hand reasoning above (cluster means near mid-range).
    assert prof.loc[1, "vol_pctile"] < 20 < prof.loc[2, "vol_pctile"]
    assert 40 < prof.loc[2, "vol_pctile"] < 60 < prof.loc[3, "vol_pctile"] < 80 < prof.loc[4, "vol_pctile"]
    assert prof.loc[2, "efficiency_pctile"] < 25 and prof.loc[1, "efficiency_pctile"] > 75


def test_states_sharing_a_description_are_told_apart_by_the_largest_standardised_difference():
    """Two clusters (C1, C2) identical except drawdown (-5% vs -12%, neither crosses a qualifier
    threshold) share the description "Moderate-vol uptrend" (vol 20% interleaved at row percentiles
    20-80; mom_60 0.03*4.2 = +12.6%). Drawdown differs by 0.07 / sd(rows) ~ 0.07 / 0.10 = 0.69
    training sds; every other characteristic differs only by noise (< 0.05 sd). So the
    comparative must be about drawdown, and not the id suffix."""
    centers = np.array([
        [math.log(0.07), 0.03, 0.07, 0.45, -0.01],
        [math.log(0.20), 0.01, 0.03, 0.20, -0.05],     # C1
        [math.log(0.20), 0.01, 0.03, 0.20, -0.12],     # C2
        [math.log(0.40), -0.05, -0.10, 0.10, -0.30],
    ])
    rng = np.random.default_rng(40)
    truth = block_states(1000, 4, rng, {0: (15, 25), 1: (25, 35), 2: (25, 35), 3: (15, 25)}, cycle=True)
    frame = cluster_frame(truth, centers, LABEL_NOISE, seed=41)
    res = run_regime_detection(frame, RegimeConfig(n_states=4, min_train_size=300, refit_every=100, n_init=2))
    prof = res.profiles
    # Identify C1 and C2 by their profiles, not by id (their vol ordering is a coin flip).
    pair = [int(s) for s in prof.index if prof.loc[s, "base_label"] == "Moderate-vol uptrend"]
    assert len(pair) == 2
    shallow, deep = sorted(pair, key=lambda s: -prof.loc[s, "drawdown_252"])
    assert res.labels[shallow] == f"Moderate-vol uptrend, shallower drawdown than S{deep}"
    assert res.labels[deep] == f"Moderate-vol uptrend, deeper drawdown than S{shallow}"
    assert prof.loc[shallow, "comparison"] == f"shallower drawdown than S{deep}"
    assert f"S{deep}" in prof.loc[shallow, "rationale"] and "drawdown" in prof.loc[shallow, "rationale"]
    sd = res.label_thresholds["characteristic_sd"]["drawdown_252"]
    gap = (prof.loc[shallow, "drawdown_252"] - prof.loc[deep, "drawdown_252"]) / sd
    assert 0.5 < gap < 0.9
    assert len(set(res.labels.values())) == 4
    assert not any(lab.endswith(")") for lab in res.labels.values())    # no id-suffix fallback


def test_compute_profiles_hand_example():
    # Rows: vol 0.1, 0.3, 0.2, 0.4 ; states 1, 2, 1, 2 ; state 3 empty.
    train = pd.DataFrame({
        "log_rv_20": np.log([0.1, 0.3, 0.2, 0.4]),
        "mom_20": [0.01, -0.02, 0.03, -0.04],
        "mom_60": [0.03, -0.05, 0.01, -0.03],
        "efficiency_60": [0.1, 0.5, 0.2, 0.6],
        "drawdown_252": [-0.01, -0.10, -0.03, -0.30],
    }, index=pd.bdate_range("2020-01-01", periods=4, name="date"))
    prof, thr = compute_profiles(train, np.array([1, 2, 1, 2]), 3)
    # Vol cut points, sorted vols [0.1,0.2,0.3,0.4], positions 3p = 0.6, 1.2, 1.8, 2.4:
    # 0.16, 0.22, 0.28, 0.34.
    np.testing.assert_allclose(thr["vol_cut_points"], [0.16, 0.22, 0.28, 0.34], rtol=1e-12)
    # Efficiency, sorted [0.1,0.2,0.5,0.6], positions 0.75 and 2.25: 0.175 and 0.525.
    np.testing.assert_allclose(thr["efficiency_cut_points"], [0.175, 0.525], rtol=1e-12)
    # Population sd of the row vols: sqrt(mean((v - 0.25)^2)) = sqrt(0.0125).
    assert thr["characteristic_sd"]["ann_vol"] == pytest.approx(math.sqrt(0.0125), rel=1e-12)
    assert thr["n_train_rows"] == 4 and thr["train_start"] == "2020-01-01" and thr["train_end"] == "2020-01-06"
    # State 1: ann_vol 0.15 < 0.16 -> Very low-vol; mom_60 0.02*4.2 = 0.084 > 0.08 -> uptrend
    # (a 252/20 factor would give 0.252 -> "strong uptrend"); efficiency 0.15 < 0.175 -> choppy;
    # drawdown -0.02 > -0.03 -> near highs.
    assert prof.loc[1, "ann_vol"] == pytest.approx(0.15)
    assert prof.loc[1, "mom_60_ann"] == pytest.approx(0.084)
    assert prof.loc[1, "label"] == "Very low-vol uptrend, choppy, near highs"
    # Percentile ranks (inverse of numpy's linear quantile): 0.15 -> 1/6, efficiency 0.15 -> 1/6.
    assert prof.loc[1, "vol_pctile"] == pytest.approx(100 / 6)
    assert prof.loc[1, "efficiency_pctile"] == pytest.approx(100 / 6)
    # State 2: ann_vol 0.35 > 0.34 -> High-vol; mom_60 -0.04*4.2 = -0.168 -> downtrend; efficiency
    # 0.55 > 0.525 -> persistent trend; drawdown -0.20 < -0.15 -> in drawdown.
    assert prof.loc[2, "label"] == "High-vol downtrend, persistent trend, in drawdown"
    assert prof.loc[2, "vol_pctile"] == pytest.approx(500 / 6)
    assert bool(prof.loc[2, "in_drawdown"]) and not bool(prof.loc[2, "near_highs"])
    assert prof.loc[1, "weight"] == pytest.approx(0.5) and prof.loc[2, "weight"] == pytest.approx(0.5)
    # State 3 has no rows: NaN statistics, zero weight, explicit label, no invented words.
    assert prof.loc[3, "n_train_rows"] == 0 and prof.loc[3, "weight"] == 0.0
    assert math.isnan(prof.loc[3, "ann_vol"]) and math.isnan(prof.loc[3, "vol_pctile"])
    assert prof.loc[3, "label"] == EMPTY_STATE_LABEL
    assert prof.loc[3, "vol_level"] == "" and prof.loc[3, "trend"] == ""
    assert list(prof.columns) == [*PROFILE_COLUMNS, *PROFILE_LABEL_COLUMNS]
    json.dumps(thr)                                              # JSON-serialisable


def _thresholds(sd: dict[str, float] | None = None) -> LabelThresholds:
    return LabelThresholds(vol_cut_points=(0.10, 0.15, 0.20, 0.30), efficiency_cut_points=(0.05, 0.25),
                           characteristic_sd=sd or {}, n_train_rows=100)


def test_describe_state_hand_examples():
    t = _thresholds()
    # 0.07*4.2 = 0.294 > 0.25 ; 0.08 < 0.10 ; efficiency 0.30 > 0.25 ; drawdown -1% > -3%
    assert describe_state(0.08, 0.07, -0.01, 0.30, t) == "Very low-vol strong uptrend, persistent trend, near highs"
    # 0.02*4.2 = 0.084 > 0.08 -> uptrend ; 0.019*4.2 = 0.0798 -> sideways
    assert describe_state(0.12, 0.02, -0.05, 0.10, t) == "Low-vol uptrend"
    assert describe_state(0.12, 0.019, -0.05, 0.10, t) == "Low-vol sideways"
    # high efficiency without a direction is not called a "persistent trend"
    assert describe_state(0.17, 0.0, -0.05, 0.30, t) == "Moderate-vol sideways, directional swings"
    assert describe_state(0.25, -0.03, -0.10, 0.03, t) == "Elevated-vol downtrend, choppy"
    # -0.07*4.2 = -0.294 < -0.25 ; drawdown -20% < -15%
    assert describe_state(0.35, -0.07, -0.20, 0.10, t) == "High-vol strong downtrend, in drawdown"
    # positive momentum while still deep below the high: both facts are shown
    assert describe_state(0.35, 0.05, -0.20, 0.10, t) == "High-vol uptrend, in drawdown"
    # exactly -15% is not "below -15%", exactly -3% is not "above -3%"
    assert describe_state(0.17, 0.0, -0.15, 0.10, t) == "Moderate-vol sideways"
    assert describe_state(0.17, 0.0, -0.03, 0.10, t) == "Moderate-vol sideways"
    for bad in (float("nan"), float("inf")):
        assert describe_state(bad, 0.0, 0.0, 0.1, t) == EMPTY_STATE_LABEL
        assert describe_state(0.1, 0.0, 0.0, bad, t) == EMPTY_STATE_LABEL


def test_vol_level_bins_trend_and_qualifier_boundaries():
    rows = np.arange(0.0, 101.0)                    # quantiles are exact: c20..c80 = 20, 40, 60, 80
    cuts = percentile_cut_points(rows, (20, 40, 60, 80))
    assert cuts == (20.0, 40.0, 60.0, 80.0)
    expected = [(19.99, "Very low-vol"), (20.0, "Low-vol"), (39.99, "Low-vol"), (40.0, "Moderate-vol"),
                (60.0, "Moderate-vol"), (60.01, "Elevated-vol"), (80.0, "Elevated-vol"), (80.01, "High-vol")]
    for value, word in expected:
        assert classify_vol_level(value, cuts) == word, value
    assert VOL_LEVELS == ("Very low-vol", "Low-vol", "Moderate-vol", "Elevated-vol", "High-vol")
    assert percentile_rank(45.5, rows) == pytest.approx(45.5)
    assert percentile_rank(-1.0, rows) == 0.0 and percentile_rank(101.0, rows) == 100.0
    # Trend words on the annualised value: strict thresholds at 8% and 25%.
    assert [trend_word(a) for a in (0.2501, 0.25, 0.0801, 0.08, 0.0, -0.08, -0.0801, -0.25, -0.2501)] == [
        "strong uptrend", "uptrend", "uptrend", "sideways", "sideways", "sideways", "downtrend", "downtrend",
        "strong downtrend"]
    assert TREND_WORDS == ("strong downtrend", "downtrend", "sideways", "uptrend", "strong uptrend")
    # classify_trend annualises the 60-session momentum with 252/60 = 4.2 (not 252/20).
    assert classify_trend(0.019) == "sideways" and classify_trend(0.02) == "uptrend"
    assert classify_trend(0.059) == "uptrend" and classify_trend(0.06) == "strong uptrend"
    assert classify_trend(-0.06) == "strong downtrend" and classify_trend(-0.02) == "downtrend"
    assert classify_drawdown(-0.1501) == "in drawdown" and classify_drawdown(-0.15) == ""
    assert classify_drawdown(-0.0299) == "near highs" and classify_drawdown(-0.03) == ""
    assert classify_efficiency(0.2501, (0.05, 0.25), "uptrend") == "persistent trend"
    assert classify_efficiency(0.2501, (0.05, 0.25), "sideways") == "directional swings"
    assert classify_efficiency(0.25, (0.05, 0.25), "uptrend") == ""
    assert classify_efficiency(0.0499, (0.05, 0.25), "uptrend") == "choppy"
    assert classify_efficiency(0.05, (0.05, 0.25), "uptrend") == ""


def _stats(ann_vol=0.17, mom_60=0.03, drawdown_252=-0.05, efficiency_60=0.15, mom_20=0.0) -> dict[str, float]:
    return {"ann_vol": ann_vol, "mom_60": mom_60, "drawdown_252": drawdown_252,
            "efficiency_60": efficiency_60, "mom_20": mom_20}


def test_comparative_uses_standardised_not_raw_differences():
    # Both states: Moderate-vol (0.16, 0.20 in [0.15, 0.20]) uptrend (0.030*4.2 = 12.6%, 0.045*4.2 =
    # 18.9%). Raw differences: vol 0.04 > mom_60 0.015; standardised: vol 0.04/0.10 = 0.4 sd,
    # mom_60 0.015/0.01 = 1.5 sd -> momentum separates them.
    stats = {1: _stats(ann_vol=0.16, mom_60=0.030), 2: _stats(ann_vol=0.20, mom_60=0.045)}
    sd = {"ann_vol": 0.10, "mom_60": 0.01, "drawdown_252": 0.10, "efficiency_60": 0.10, "mom_20": 0.02}
    out = label_states(stats, _thresholds(sd))
    assert out[1].base_label == out[2].base_label == "Moderate-vol uptrend"
    assert out[2].label == "Moderate-vol uptrend, higher momentum than S1"
    assert out[1].label == "Moderate-vol uptrend, lower momentum than S2"
    assert out[2].comparisons[0].std_gap == pytest.approx(1.5)
    assert not out[1].id_suffix and not out[2].id_suffix
    # With a small vol sd, vol becomes the largest standardised difference (0.04/0.01 = 4 sd).
    out = label_states(stats, _thresholds({**sd, "ann_vol": 0.01}))
    assert out[2].label == "Moderate-vol uptrend, higher vol than S1"
    assert out[1].label == "Moderate-vol uptrend, lower vol than S2"


def test_practically_identical_states_fall_back_to_the_id_and_the_threshold_is_inclusive():
    sd = dict.fromkeys(("ann_vol", "mom_60", "drawdown_252", "efficiency_60", "mom_20"), 1.0)
    # Only mom_20 differs: by exactly MIN_SEPARATION_SD (0.25 sd) -> still phrased comparatively.
    assert MIN_SEPARATION_SD == 0.25
    out = label_states({1: _stats(mom_20=0.0), 2: _stats(mom_20=0.25)}, _thresholds(sd))
    assert out[2].label == "Moderate-vol uptrend, higher recent momentum than S1"
    assert out[1].label == "Moderate-vol uptrend, lower recent momentum than S2"
    # Just below the threshold: practically identical -> id suffix, which format_state drops.
    out = label_states({1: _stats(mom_20=0.0), 2: _stats(mom_20=0.2499)}, _thresholds(sd))
    assert out[1].label == "Moderate-vol uptrend (S1)" and out[2].label == "Moderate-vol uptrend (S2)"
    assert out[1].id_suffix and out[2].id_suffix
    assert format_state(1, out[1].label) == "S1 · Moderate-vol uptrend"
    assert "only the state id" in out[1].rationale
    # A characteristic with zero or unknown sd cannot separate states.
    out = label_states({1: _stats(ann_vol=0.16), 2: _stats(ann_vol=0.19)},
                       _thresholds({"ann_vol": 0.0, "mom_60": float("nan")}))
    assert out[1].id_suffix and out[2].id_suffix


def test_three_states_with_one_description_are_split_recursively():
    sd = {"ann_vol": 1.0, "mom_60": 0.01, "drawdown_252": 0.10, "efficiency_60": 1.0, "mom_20": 1.0}
    # mom_60 z = 3.0, 3.1, 4.5: largest gap (1.4) separates S3 from {S1, S2}; within {S1, S2}
    # momentum differs by only 0.1 sd but drawdown by 0.05/0.10 = 0.5 sd.
    stats = {1: _stats(mom_60=0.030, drawdown_252=-0.05), 2: _stats(mom_60=0.031, drawdown_252=-0.10),
             3: _stats(mom_60=0.045, drawdown_252=-0.05)}
    out = label_states(stats, _thresholds(sd))
    assert out[3].label == "Moderate-vol uptrend, higher momentum than S1 and S2"
    assert out[1].label == "Moderate-vol uptrend, lower momentum than S3, shallower drawdown than S2"
    assert out[2].label == "Moderate-vol uptrend, lower momentum than S3, deeper drawdown than S1"
    # Equal gaps on one characteristic: split at the lower gap first, same-direction phrases merge.
    stats = {s: _stats(mom_20=float(s - 1)) for s in (1, 2, 3)}
    out = label_states(stats, _thresholds(dict.fromkeys(sd, 1.0)))
    assert out[1].label == "Moderate-vol uptrend, lower recent momentum than S2 and S3"
    assert out[2].label == "Moderate-vol uptrend, higher recent momentum than S1, lower recent momentum than S3"
    assert out[3].label == "Moderate-vol uptrend, higher recent momentum than S1 and S2"


def test_label_states_is_deterministic_and_order_independent():
    sd = {"ann_vol": 0.05, "mom_60": 0.02, "drawdown_252": 0.08, "efficiency_60": 0.05, "mom_20": 0.03}
    stats = {1: _stats(), 2: _stats(drawdown_252=-0.09), 3: _stats(ann_vol=0.40, mom_60=-0.08),
             4: dict.fromkeys(("ann_vol", "mom_60", "drawdown_252", "efficiency_60", "mom_20"), float("nan"))}
    forward = label_states(stats, _thresholds(sd))
    backward = label_states(dict(reversed(list(stats.items()))), _thresholds(sd))
    def summary(out):
        return {s: (d.label, d.base_label, d.comparison, d.id_suffix, d.rationale) for s, d in out.items()}

    assert summary(forward) == summary(backward)
    assert summary(forward) == summary(label_states(stats, _thresholds(sd)))
    assert list(forward) == [1, 2, 3, 4]
    assert forward[1].label == "Moderate-vol uptrend, shallower drawdown than S2"
    assert forward[4].label == EMPTY_STATE_LABEL
    assert len({d.label for d in forward.values()}) == 4


def test_real_data_regression_aapl_like_profiles_get_distinct_informative_labels():
    """Numbers from a real AAPL fit (2,448 training sessions) where the former tercile rule gave
    "Mid-vol uptrend" to three of four states (told apart only by "(S1)", "(S2)", "(S3)").
    Cut points and standard deviations are that fit's, rounded to 4 decimals, as are the profile
    means: vol cut points 17.15/21.99/26.13/33.09%, efficiency 0.0663/0.2425."""
    t = LabelThresholds(vol_cut_points=(0.1715, 0.2199, 0.2613, 0.3309), efficiency_cut_points=(0.0663, 0.2425),
                        characteristic_sd={"ann_vol": 0.1265, "mom_60": 0.1313, "drawdown_252": 0.0776,
                                           "efficiency_60": 0.1306, "mom_20": 0.0777}, n_train_rows=2448)
    stats = {
        1: _stats(ann_vol=0.2215, mom_60=0.0935, drawdown_252=-0.0400, efficiency_60=0.1461, mom_20=0.0291),
        2: _stats(ann_vol=0.2790, mom_60=0.0502, drawdown_252=-0.1473, efficiency_60=0.1410, mom_20=-0.0021),
        3: _stats(ann_vol=0.2242, mom_60=0.2246, drawdown_252=-0.0224, efficiency_60=0.3732, mom_20=0.0889),
        4: _stats(ann_vol=0.3643, mom_60=-0.0920, drawdown_252=-0.1660, efficiency_60=0.0880, mom_20=-0.0274),
    }
    out = label_states(stats, t)
    assert {s: d.label for s, d in out.items()} == {
        1: "Moderate-vol strong uptrend",                             # 22.15% in [21.99, 26.13]; +39% a year
        2: "Elevated-vol uptrend",                                    # 27.9% in (26.13, 33.09]; +21% a year
        3: "Moderate-vol strong uptrend, persistent trend, near highs",  # eff 0.373 > 0.2425; dd -2.2%
        4: "High-vol strong downtrend, in drawdown",                  # 36.4% > 33.09%; -38.6%; dd -16.6%
    }
    assert not any(d.id_suffix for d in out.values())


def test_label_thresholds_are_exposed_and_come_from_the_final_fit_training_rows(label_cluster_result):
    frame, _, _, res = label_cluster_result
    thr = res.label_thresholds
    vol_rows = np.exp(frame["log_rv_20"].to_numpy())
    np.testing.assert_allclose(thr["vol_cut_points"], np.quantile(vol_rows, [0.2, 0.4, 0.6, 0.8]), rtol=1e-12)
    np.testing.assert_allclose(thr["efficiency_cut_points"],
                               np.quantile(frame["efficiency_60"].to_numpy(), [0.25, 0.75]), rtol=1e-12)
    assert thr["characteristic_sd"]["ann_vol"] == pytest.approx(np.std(vol_rows), rel=1e-12)
    for col in ("mom_20", "mom_60", "efficiency_60", "drawdown_252"):
        assert thr["characteristic_sd"][col] == pytest.approx(np.std(frame[col].to_numpy()), rel=1e-12)
    assert thr["vol_percentile_edges"] == [20.0, 40.0, 60.0, 80.0]
    assert thr["efficiency_percentile_edges"] == [25.0, 75.0]
    assert thr["trend_threshold_annual"] == 0.08 and thr["strong_trend_threshold_annual"] == 0.25
    assert thr["drawdown_threshold"] == -0.15 and thr["near_high_threshold"] == -0.03
    assert thr["momentum_annualization"] == pytest.approx(4.2)
    assert thr["min_separation_sd"] == MIN_SEPARATION_SD
    assert thr["n_train_rows"] == len(frame) == res.current["n_train"]
    assert thr["train_start"] == frame.index[0].date().isoformat()
    assert thr["train_end"] == frame.index[-1].date().isoformat()
    # The rules are spelled out with this fit's numbers (e.g. the 80th-percentile vol cut point).
    assert len(thr["rules"]) == 5 and f"{100 * thr['vol_cut_points'][3]:.1f}%" in thr["rules"][0]
    json.loads(json.dumps(thr))
    # Each profile row is consistent with the exposed thresholds.
    prof = res.profiles
    for sid in prof.index:
        row = prof.loc[sid]
        assert row["vol_level"] == classify_vol_level(row["ann_vol"], thr["vol_cut_points"])
        assert row["trend"] == classify_trend(row["mom_60"])
        assert row["label"].startswith(row["base_label"])
        assert f"{100 * row['ann_vol']:.1f}%" in row["rationale"] and row["vol_level"] in row["rationale"]


def test_labels_keep_ids_are_unique_and_consistent_on_realistic_data(realistic_result):
    _, cfg, res = realistic_result
    prof = res.profiles
    assert sorted(res.labels) == list(range(1, cfg.n_states + 1))
    assert len(set(res.labels.values())) == cfg.n_states
    for sid in prof.index:
        row = prof.loc[sid]
        assert row["display"] == format_state(sid, row["label"]) and row["display"].startswith(f"S{sid} · ")
        assert res.display_labels()[sid] == row["display"]
        # Comparatives appear exactly when another state shares the base description.
        shared = int((prof["base_label"] == row["base_label"]).sum()) > 1
        assert (row["comparison"] != "" or row["label"].endswith(f"(S{sid})")) == shared
        # The percentile rank shown is consistent with the volatility word (no ties in real-valued data).
        lo, hi = dict(zip(VOL_LEVELS, [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]))[row["vol_level"]]
        assert lo <= row["vol_pctile"] <= hi
    # Every walk-forward fit's descriptions are unique too.
    for raw in res.refits["state_labels"]:
        labels = json.loads(raw)
        assert len(set(labels.values())) == len(labels) == cfg.n_states


def test_format_state_and_disambiguation():
    assert format_state(2, "Low-vol uptrend") == "S2 · Low-vol uptrend"
    assert format_state("S3", "High-vol strong downtrend, in drawdown") == "S3 · High-vol strong downtrend, in drawdown"
    labels = disambiguate_labels({1: "Moderate-vol sideways", 2: "Low-vol uptrend", 3: "Moderate-vol sideways"})
    assert labels == {1: "Moderate-vol sideways (S1)", 2: "Low-vol uptrend", 3: "Moderate-vol sideways (S3)"}
    assert len(set(labels.values())) == 3
    assert format_state(3, labels[3]) == "S3 · Moderate-vol sideways"
    # A comparative mentioning ANOTHER state keeps that id (only the own-id suffix is dropped).
    assert format_state(1, "Moderate-vol uptrend, higher momentum than S3") == \
        "S1 · Moderate-vol uptrend, higher momentum than S3"
    assert format_state(1, None) == "S1"


def test_compute_label_thresholds_uses_only_the_rows_it_is_given():
    usable = realistic_usable(700, seed=4)
    early = compute_label_thresholds(usable.iloc[:300])
    changed = usable.copy()
    changed.iloc[300:] = changed.iloc[300:].to_numpy() * 3.0
    assert compute_label_thresholds(changed.iloc[:300]) == early
    assert compute_label_thresholds(usable).vol_cut_points != early.vol_cut_points


def test_regime_disclaimer_says_posteriors_are_within_the_model():
    text = REGIME_DISCLAIMER.lower()
    assert "posterior" in text and "mixture" in text
    for phrase in ("not probabilities of profit", "direction", "persist"):
        assert phrase in text
    # Posteriors are relative weights that always sum to 1, so they must not be described as how
    # well a session fits a cluster, and near-0/1 values must not be read as reliability.
    assert "sum to 100%" in text and "relative" in text
    assert "not a calibrated measure" in text
    assert "how well" not in text
    import src.regimes.gmm as gmm_module
    # Re-exported from the gmm module for UI/report consumers; also attached to every result.
    assert gmm_module.REGIME_DISCLAIMER is REGIME_DISCLAIMER
    assert gmm_module.format_state is format_state


# --------------------------------------------------------------------------------------
# Current regime, retrospective, transitions, durations
# --------------------------------------------------------------------------------------
def test_current_regime_comes_from_final_fit_through_last_session(realistic_result):
    usable, _, res = realistic_result
    cur = res.current
    assert cur["date"] == usable.index[-1]
    assert cur["fit_train_end"] == usable.index[-1]
    probs = cur["probabilities"]
    assert list(probs) == ["S1", "S2", "S3"]
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-12)
    assert cur["state_id"] == int(np.argmax(list(probs.values()))) + 1
    assert cur["label"] == res.labels[cur["state_id"]]
    assert cur["probability"] == pytest.approx(probs[f"S{cur['state_id']}"])
    final = res.refits.iloc[-1]
    assert final["kind"] == "final" and final["n_train"] == len(usable)
    # Profiles/labels come from the final fit: its training rows are all usable rows.
    assert res.profiles["n_train_rows"].sum() == len(usable)
    assert res.labels == {int(s): lab for s, lab in res.profiles["label"].items()}


def test_current_regime_reflects_the_last_session_features():
    """The last session is given stress-cluster features while the previous rows are 'mid';
    the current regime must be the stress state (S4), i.e. it is read from the LAST row."""
    rng = np.random.default_rng(5)
    truth = block_states(1200, 4, rng, {s: (15, 40) for s in range(4)})
    truth[-10:] = 3                                   # mid cluster -> S2
    truth[-1] = 0                                     # stress cluster -> S4, only on the last row
    frame = cluster_frame(truth, FOUR_CENTERS, FOUR_NOISE, seed=6)
    res = run_regime_detection(frame, RegimeConfig(n_states=4, min_train_size=300, refit_every=100, n_init=2))
    assert res.current["date"] == frame.index[-1]
    assert res.current["state_id"] == 4
    assert res.current["walkforward_state_id"] == 4
    assert res.assignments.iloc[-2] == 2
    assert res.current["label"] == res.labels[4] == "High-vol strong downtrend, in drawdown"


def test_retrospective_is_present_and_flagged(realistic_result):
    usable, cfg, res = realistic_result
    retro = res.retrospective
    assert retro is not None
    assert retro.attrs.get("retrospective") is True
    assert "RETROSPECTIVE" in retro.attrs.get("label", "") and retro.attrs["label"] == RETROSPECTIVE_LABEL
    assert list(retro.columns) == ["S1", "S2", "S3", "state"]
    assert retro.index.equals(usable.index)            # in-sample: covers the training rows too
    np.testing.assert_allclose(retro[["S1", "S2", "S3"]].sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(retro["state"], np.argmax(retro[["S1", "S2", "S3"]].to_numpy(), axis=1) + 1)
    # The final row IS the current (final-fit) posterior: exact equality, not approximate.
    assert retro.iloc[-1][["S1", "S2", "S3"]].tolist() == list(res.current["probabilities"].values())
    off = run_regime_detection(usable, replace(cfg, include_retrospective=False))
    assert off.retrospective is None
    # Causal history is unaffected by the retrospective switch.
    assert np.array_equal(off.probabilities.to_numpy(), res.probabilities.to_numpy())


def test_transition_counts_and_matrix_hand_example():
    a = pd.Series([1, 1, 2, 2, 2, 1, 3])
    counts = transition_counts(a, 3)
    # pairs: (1,1) (1,2) (2,2) (2,2) (2,1) (1,3)
    expected = np.array([[1, 1, 1], [1, 2, 0], [0, 0, 0]])
    np.testing.assert_array_equal(counts.to_numpy(), expected)
    assert counts.to_numpy().sum() == len(a) - 1
    probs = transition_matrix(counts)
    np.testing.assert_allclose(probs.loc[1].to_numpy(), [1 / 3, 1 / 3, 1 / 3])
    np.testing.assert_allclose(probs.loc[2].to_numpy(), [1 / 3, 2 / 3, 0.0])
    assert probs.loc[3].isna().all()     # state 3 has no outgoing observation: not invented


def test_transitions_present_with_enough_obs_and_rows_sum_to_one(realistic_result):
    _, cfg, res = realistic_result
    assert res.transitions is not None and res.transition_counts is not None
    n = len(res.assignments)
    assert n - 1 >= cfg.min_transition_obs
    assert int(res.transition_counts.to_numpy().sum()) == n - 1
    visited = res.transition_counts.sum(axis=1) > 0
    np.testing.assert_allclose(res.transitions.loc[visited].sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    np.testing.assert_array_equal(res.transition_counts.to_numpy(),
                                  transition_counts(res.assignments, cfg.n_states).to_numpy())


def test_transitions_none_with_too_few_observations(realistic_result):
    usable, cfg, res = realistic_result
    n_trans = len(res.assignments) - 1
    strict = run_regime_detection(usable, replace(cfg, min_transition_obs=n_trans + 1))
    assert strict.transitions is None and strict.transition_counts is None
    assert any("transition" in w for w in strict.warnings)
    exact = run_regime_detection(usable, replace(cfg, min_transition_obs=n_trans))
    assert exact.transitions is not None


def test_average_duration_hand_example_and_consistency(realistic_result):
    a = [1, 1, 2, 2, 2, 1, 3]
    assert run_lengths(a) == [(1, 2), (2, 3), (1, 1), (3, 1)]
    d = average_durations(a, 4)
    # state 1 runs: 2 and 1 -> 1.5 ; state 2: 3 ; state 3: 1 ; state 4 never occurs -> NaN
    assert d[1] == pytest.approx(1.5) and d[2] == pytest.approx(3.0) and d[3] == pytest.approx(1.0)
    assert math.isnan(d[4])
    _, cfg, res = realistic_result
    assert set(res.avg_duration) == set(range(1, cfg.n_states + 1))
    # Sum over states of (runs * mean length) == number of causal rows.
    runs = run_lengths(res.assignments)
    total = sum(res.avg_duration[s] * sum(1 for sid, _ in runs if sid == s)
                for s in res.avg_duration if not math.isnan(res.avg_duration[s]))
    assert total == pytest.approx(len(res.assignments))


# --------------------------------------------------------------------------------------
# Errors, determinism, input handling, speed
# --------------------------------------------------------------------------------------
def test_insufficient_history_raises_and_minimum_works():
    usable = realistic_usable(700, seed=4)
    m = 200
    cfg = RegimeConfig(n_states=2, min_train_size=m, refit_every=50, n_init=1)
    with pytest.raises(InsufficientHistoryError) as err:
        run_regime_detection(usable.iloc[:m], cfg)
    assert isinstance(err.value, ResearchError)
    assert f"{m + 1}" in str(err.value) and f"have {m}" in str(err.value)
    # Leading NaN rows do not count as history.
    padded = usable.iloc[: m + 1].copy()
    padded.iloc[:5, 0] = np.nan
    with pytest.raises(InsufficientHistoryError):
        run_regime_detection(padded, cfg)
    ok = run_regime_detection(usable.iloc[: m + 1], cfg)
    assert len(ok.probabilities) == 1
    assert ok.probabilities.index[0] == usable.index[m]
    assert ok.transitions is None


def test_deterministic_given_seed(realistic_result):
    usable, cfg, res = realistic_result
    again = run_regime_detection(usable, cfg)
    pd.testing.assert_frame_equal(res.probabilities, again.probabilities, check_exact=True)
    pd.testing.assert_series_equal(res.assignments, again.assignments)
    pd.testing.assert_frame_equal(res.profiles, again.profiles, check_exact=True)
    pd.testing.assert_frame_equal(res.refits, again.refits, check_exact=True)
    assert res.current == again.current
    assert res.labels == again.labels
    assert res.label_thresholds == again.label_thresholds


def test_inf_and_interior_nan_rows_are_dropped_not_filled():
    usable = realistic_usable(700, seed=4).copy()
    usable.iloc[400, 1] = np.inf
    usable.iloc[401, 2] = np.nan
    cfg = RegimeConfig(n_states=2, min_train_size=200, refit_every=50, n_init=1)
    res = run_regime_detection(usable, cfg)
    assert usable.index[400] not in res.probabilities.index
    assert usable.index[401] not in res.probabilities.index
    assert len(res.probabilities) == len(usable) - 2 - 200
    assert any("skipped" in w for w in res.warnings)


def test_input_validation():
    usable = realistic_usable(700, seed=4)
    cfg = RegimeConfig(n_states=2, min_train_size=200, refit_every=50, n_init=1)
    with pytest.raises(ValueError, match="missing required columns"):
        run_regime_detection(usable.drop(columns=["mom_60"]), cfg)
    with pytest.raises(ValueError, match="strictly increasing"):
        run_regime_detection(usable.iloc[::-1], cfg)
    assert tuple(COLS) == REGIME_FEATURE_COLUMNS


def test_refit_table_contract_columns_and_label_history(realistic_result):
    _, _, res = realistic_result
    for col in ["refit_date", "n_train", "max_match_distance", "relabel_warning"]:
        assert col in res.refits.columns
    assert res.refits["relabel_warning"].dtype == bool
    assert set(res.refits["kind"]) == {"walk_forward", "final"}
    for raw in res.refits["state_labels"]:
        assert set(json.loads(raw)) == {"S1", "S2", "S3"}


def test_realistic_size_runs_in_a_few_seconds():
    usable = realistic_usable(2552, seed=3)
    assert 2250 <= len(usable) <= 2350
    started = time.perf_counter()
    res = run_regime_detection(usable, RegimeConfig())          # defaults: 4 states, refit every 63
    elapsed = time.perf_counter() - started
    assert elapsed < 20.0, f"regime detection took {elapsed:.1f}s"
    n_wf = len(range(504 - 1, len(usable) - 1, 63))
    assert (res.refits["kind"] == "walk_forward").sum() == n_wf
    assert len(res.probabilities) == len(usable) - 504


def test_degenerate_mixture_raises_a_user_facing_research_error():
    """A constant feature gives a zero-variance direction; with reg_covar=0 sklearn cannot fit the
    covariance. The error must be a ResearchError with a readable hint, not a raw ValueError."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.standard_normal((400, 5)), columns=COLS,
                         index=pd.bdate_range("2015-01-01", periods=400, name="date"))
    frame["drawdown_252"] = 0.0
    cfg = RegimeConfig(n_states=3, min_train_size=200, refit_every=50, n_init=1, reg_covar=0.0)
    with pytest.raises(RegimeFitError, match="reg_covar") as err:
        run_regime_detection(frame, cfg)
    assert isinstance(err.value, ResearchError)
    assert "first 200 sessions" in str(err.value)
    # The default regularisation handles the same data.
    ok = run_regime_detection(frame, replace(cfg, reg_covar=1e-4))
    np.testing.assert_allclose(ok.probabilities.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-12)


def test_unpopulated_state_is_reported_as_empty_not_imprecise():
    # Only two distinct feature vectors exist, so the argmax can populate at most two of the three
    # states: at least one state has no training rows in every fit, whatever the mixture does.
    rng = np.random.default_rng(1)
    points = rng.standard_normal((2, 5))
    values = points[np.arange(400) % 2]
    frame = pd.DataFrame(values, columns=COLS, index=pd.bdate_range("2015-01-01", periods=400, name="date"))
    res = run_regime_detection(frame, RegimeConfig(n_states=3, min_train_size=200, refit_every=50, n_init=1))
    empty = [int(s) for s in res.profiles.index if res.profiles.loc[s, "n_train_rows"] == 0]
    assert len(empty) >= 1
    assert int(res.profiles["n_train_rows"].sum()) == len(frame)
    for sid in empty:
        assert res.labels[sid].startswith(EMPTY_STATE_LABEL)
        assert any(w.startswith(f"S{sid} is not the most likely state") for w in res.warnings)
        assert not any(w.startswith(f"S{sid} is assigned to only 0") for w in res.warnings)


def test_current_consistency_note_only_when_final_and_walk_forward_disagree():
    base = {"date": pd.Timestamp("2024-03-28"), "state_id": 3, "walkforward_state_id": 3,
            "walkforward_fit_date": pd.Timestamp("2024-01-02")}
    assert current_consistency_note(base) is None
    note = current_consistency_note({**base, "walkforward_state_id": 2})
    assert note is not None
    assert "2024-03-28" in note and "2024-01-02" in note
    assert "assigns S3" in note and "assigned S2" in note


def test_current_note_in_result_matches_the_two_assignments(realistic_result):
    _, _, res = realistic_result
    cur = res.current
    assert cur["walkforward_state_id"] == int(res.assignments.iloc[-1])
    assert cur["walkforward_fit_date"] == res.fit_dates.iloc[-1]
    has_note = any("causal walk-forward model" in w for w in res.warnings)
    assert has_note == (cur["walkforward_state_id"] != cur["state_id"])


def test_state_key_dict_accepts_both_key_spellings():
    probs = StateKeyDict({"S1": 0.25, "S2": 0.75})
    assert probs[2] == 0.75 and probs["S2"] == 0.75 and probs["2"] == 0.75 and probs[np.int64(1)] == 0.25
    assert probs.get(1) == 0.25 and probs.get(3) is None and probs.get("S3", -1.0) == -1.0
    assert 2 in probs and "s1" in probs and 3 not in probs
    for bad in (2.5, 1.0, True, None, "S", "Sx", "S2.5"):
        assert bad not in probs
        with pytest.raises(KeyError):
            probs[bad]
    # A plain dict otherwise: canonical keys on iteration, equality, JSON.
    assert list(probs) == ["S1", "S2"] and probs == {"S1": 0.25, "S2": 0.75}
    assert json.loads(json.dumps(probs)) == {"S1": 0.25, "S2": 0.75}
    labels = StateKeyDict({1: "Low-vol uptrend", 2: "High-vol drawdown"})
    assert labels["S2"] == "High-vol drawdown" and list(labels) == [1, 2]


def test_result_dicts_accept_int_and_column_keys(realistic_result):
    _, cfg, res = realistic_result
    sid = res.current["state_id"]
    assert res.current["probabilities"][sid] == res.current["probabilities"][f"S{sid}"] == res.current["probability"]
    for s in range(1, cfg.n_states + 1):
        assert res.labels[f"S{s}"] == res.labels[s]
        assert res.avg_duration[f"S{s}"] == res.avg_duration[s] or math.isnan(res.avg_duration[s])
    # Pairing probabilities with labels works whichever key spelling a consumer iterates over.
    assert {key: res.labels[key] for key in res.current["probabilities"]} == {
        f"S{s}": res.labels[s] for s in range(1, cfg.n_states + 1)}


def test_fits_run_single_threaded_and_thread_limits_are_restored(monkeypatch):
    """Oversubscribed BLAS/OpenMP pools made the default run 25-45x slower on a busy machine; the
    fits must run with one thread, and the process-wide limits must be restored afterwards
    (also when the run fails)."""
    import src.regimes.gmm as gmm_module

    seen: list[set[int]] = []

    class RecordingMixture(GaussianMixture):
        def fit(self, X, y=None):
            seen.append({int(info["num_threads"]) for info in threadpool_info()})
            return super().fit(X, y)

    monkeypatch.setattr(gmm_module, "GaussianMixture", RecordingMixture)
    before = sorted((i["filepath"], i["num_threads"]) for i in threadpool_info())
    usable = realistic_usable(700, seed=4)
    cfg = RegimeConfig(n_states=2, min_train_size=200, refit_every=100, n_init=1)
    res = run_regime_detection(usable, cfg)
    # Hand count: walk-forward fits at 199, 299, ..., < N-1, plus the final fit.
    assert len(seen) == len(range(199, len(usable) - 1, 100)) + 1 == len(res.refits)
    assert all(s == {1} for s in seen)
    assert sorted((i["filepath"], i["num_threads"]) for i in threadpool_info()) == before
    constant = usable.copy()
    constant["drawdown_252"] = 0.0
    with pytest.raises(RegimeFitError):
        run_regime_detection(constant, replace(cfg, reg_covar=0.0))
    assert sorted((i["filepath"], i["num_threads"]) for i in threadpool_info()) == before
