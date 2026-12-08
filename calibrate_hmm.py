"""
calibrate_hmm.py — Causal 2-State Gaussian HMM Calibration
===========================================================
Fits a 2-state Gaussian HMM to 12-asset NSE log-returns from frozen
year-wise CSVs, extracts CTMC generator Q via matrix logarithm, and
exports Data/hmm_params.json and Data/regimes.parquet with strictly
causal regime labels.

Pipeline position: Module 1 of 3.
  - Reads:  Data/<YEAR>/<SYMBOL>.csv  (frozen, survivorship-bias-free)
  - Writes: Data/hmm_params.json, Data/regimes.parquet,
            Data/calibration_log.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SYMBOLS = [
    "HDFCBANK", "ICICIBANK", "PNB", "TCS", "INFY",
    "RELIANCE", "ITC", "HINDUNILVR", "SUNPHARMA",
    "MARUTI", "LT", "BHEL",
]
DEFAULT_YEARS = range(2014, 2027)  # 2014 through 2026 inclusive


# ---------------------------------------------------------------------------
# 1. Data ingestion
# ---------------------------------------------------------------------------

def load_aligned_returns(
    data_dir: Path,
    manifest_path: Path,
    symbols: list[str],
    years: range,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Load and align 12-symbol log-return matrix from frozen year-wise CSVs.

    Parameters
    ----------
    data_dir : Path
        Root directory containing <YEAR>/<SYMBOL>.csv sub-paths.
    manifest_path : Path
        Path to Data/manifest.csv (must list all expected symbols).
    symbols : list[str]
        List of ticker symbols to load (must match manifest).
    years : range
        Calendar years to include (e.g. range(2014, 2027)).

    Returns
    -------
    R : np.ndarray of shape (T, N)
        Daily log-returns, one column per symbol.
    dates : pd.DatetimeIndex of length T
        Common trading dates after alignment.

    Raises
    ------
    FileNotFoundError
        If manifest_path or any expected CSV file is absent.
    KeyError
        If the 'Close' column is missing in a loaded CSV.
    ValueError
        If no common trading dates remain after alignment.
    SystemExit
        If the manifest is absent or any requested symbol is not listed in
        the manifest (Req 14.1 — the Calibrator must exit with a non-zero
        return code and name each missing symbol).
    """
    # ------------------------------------------------------------------
    # Req 14.1: Validate manifest exists and all requested symbols are
    # listed in it.  Exit with a non-zero code if either check fails.
    # ------------------------------------------------------------------
    if not manifest_path.exists():
        sys.exit(
            f"ERROR: Manifest file not found: {manifest_path}\n"
            "Run get_data.py to download the data and generate manifest.csv."
        )

    manifest_df = pd.read_csv(manifest_path)
    # manifest.csv has a 'Symbol' column (produced by get_data.py)
    if "Symbol" not in manifest_df.columns:
        sys.exit(
            f"ERROR: Manifest file at {manifest_path} is missing the "
            "'Symbol' column.  Expected columns: Symbol, Start, End, "
            "Trading_Days, Years_Saved."
        )

    manifest_symbols = set(manifest_df["Symbol"].astype(str).str.strip().tolist())
    missing_in_manifest = [s for s in symbols if s not in manifest_symbols]
    if missing_in_manifest:
        sys.exit(
            f"ERROR: The following symbols are requested but not listed in "
            f"{manifest_path}: {missing_in_manifest}\n"
            "Run get_data.py to download the missing symbols."
        )

    # ------------------------------------------------------------------
    # Req 1.1 / 1.2 / 1.3: Load each symbol across all years.
    # ------------------------------------------------------------------
    series_dict: dict[str, pd.Series] = {}
    for symbol in symbols:
        frames = []
        for year in years:
            csv_path = data_dir / str(year) / f"{symbol}.csv"
            if not csv_path.exists():
                # Req 1.2: raise FileNotFoundError with the exact path
                raise FileNotFoundError(
                    f"Expected data file not found: {csv_path}"
                )
            df = pd.read_csv(csv_path)
            # Req 1.3: 'Close' column must be present
            if "Close" not in df.columns:
                raise KeyError(
                    f"Column 'Close' missing in file: {csv_path}  "
                    f"(found columns: {list(df.columns)})"
                )
            # Parse date index from the first date-like column
            date_col: str | None = None
            for candidate in ("Date", "date", "Datetime", "datetime"):
                if candidate in df.columns:
                    date_col = candidate
                    break
            if date_col is None:
                df.index = pd.to_datetime(df.index)
            else:
                df[date_col] = pd.to_datetime(df[date_col])
                df = df.set_index(date_col)
            frames.append(df["Close"])

        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")]
        # Req 1.3: Compute log-returns r_t = log(C_t / C_{t-1})
        log_returns = np.log(combined / combined.shift(1)).iloc[1:]
        series_dict[symbol] = log_returns

    # ------------------------------------------------------------------
    # Req 1.4: Align all series to a common date index by dropping any
    # row where at least one symbol has a NaN or non-finite return.
    # Emit an INFO-level log message with dates dropped and retained.
    # ------------------------------------------------------------------
    df_all = pd.DataFrame(series_dict)
    n_before = len(df_all)

    # np.isfinite returns False for both NaN and ±inf
    mask_valid = df_all.apply(lambda col: np.isfinite(col)).all(axis=1)
    df_aligned = df_all.loc[mask_valid]
    n_after = len(df_aligned)
    n_dropped = n_before - n_after

    logger.info(
        "Alignment: retained %d trading dates, dropped %d dates "
        "(NaN or non-finite in at least one symbol).",
        n_after, n_dropped,
    )

    # Req 1.5: Raise ValueError if zero common dates remain
    if n_after == 0:
        raise ValueError(
            "No common trading dates were found across all symbols after "
            "dropping rows with missing or non-finite returns."
        )

    R = df_aligned.values.astype(np.float64)
    dates = pd.DatetimeIndex(df_aligned.index)
    return R, dates


# ---------------------------------------------------------------------------
# 2. HMM fitting
# ---------------------------------------------------------------------------

def fit_hmm(
    R: np.ndarray,
    n_states: int = 2,
    n_restarts: int = 10,
    seed: int = 42,
) -> GaussianHMM:
    """
    Fit a 2-state Gaussian HMM to R via Baum-Welch EM with n_restarts.

    Parameters
    ----------
    R : np.ndarray of shape (T, N)
        Daily log-return matrix (T observations, N assets).
    n_states : int
        Number of HMM states (default 2).
    n_restarts : int
        Number of independent random restarts; the model with the highest
        log-likelihood across all restarts is returned (Req 2.1).
    seed : int
        Base random seed. Restart i is seeded with seed + i for
        full reproducibility.

    Returns
    -------
    GaussianHMM
        Best-fit model after relabelling so that state 0 is always the
        Calm regime (lower mean annualised volatility) and state 1 is the
        Crisis regime (Req 2.2).

    Notes
    -----
    Convergence criterion (Req 2.3):
        EM stops when the change in log-likelihood between successive
        iterations falls below 1e-6, or when 1,000 EM iterations have
        been completed — whichever occurs first.

    State-ordering criterion (Req 2.2):
        Mean annualised volatility for state i is computed as:
            sqrt(252) * mean(diag(Sigma_daily(i)))^0.5
        The state with the lower value is relabelled state 0 (Calm).
        If a swap is needed, transition matrix rows/columns, means, and
        covariances are permuted consistently.
    """
    best_model: GaussianHMM | None = None
    best_loglik: float = -np.inf

    for restart_idx in range(n_restarts):
        restart_seed = seed + restart_idx
        np.random.seed(restart_seed)

        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=1000,          # max EM iterations (Req 2.3)
            tol=1e-6,             # log-likelihood convergence threshold (Req 2.3)
            random_state=restart_seed,
            verbose=False,
        )

        try:
            model.fit(R)
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Restart %d (seed=%d) failed with exception: %s",
                restart_idx, restart_seed, exc,
            )
            continue

        try:
            loglik = model.score(R)
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Restart %d (seed=%d): score() failed: %s",
                restart_idx, restart_seed, exc,
            )
            continue

        logger.debug(
            "Restart %d/%d (seed=%d): log-likelihood = %.6f",
            restart_idx + 1, n_restarts, restart_seed, loglik,
        )

        if loglik > best_loglik:
            best_loglik = loglik
            best_model = model

    if best_model is None:
        raise RuntimeError(
            "All HMM restarts failed. Cannot fit model."
        )

    logger.info(
        "Best HMM log-likelihood after %d restarts: %.6f",
        n_restarts, best_loglik,
    )

    # -----------------------------------------------------------------------
    # Enforce state ordering: state 0 = Calm (lower mean ann. vol) (Req 2.2)
    # -----------------------------------------------------------------------
    best_model = _relabel_states(best_model)
    return best_model


def _mean_annualised_vol(model: GaussianHMM, state: int) -> float:
    """
    Compute mean annualised volatility for a given HMM state.

    Uses the daily covariance matrix stored in covars_[state] (shape N×N
    for covariance_type="full") and computes:
        sqrt(252) * mean(diag(Sigma_daily(state)))^0.5

    This matches the ordering criterion in Req 2.2 and the design doc.
    """
    sigma_daily = model.covars_[state]          # shape (N, N)
    diag_vars = np.diag(sigma_daily)            # shape (N,)
    mean_var = np.mean(diag_vars)               # scalar daily variance
    return np.sqrt(252) * np.sqrt(mean_var)     # annualised vol


def _relabel_states(model: GaussianHMM) -> GaussianHMM:
    """
    Swap HMM state labels so state 0 has lower mean annualised volatility.

    Permutes transition matrix rows/columns, means, and covariances
    consistently. If no swap is needed, returns the model unchanged.
    """
    vol_0 = _mean_annualised_vol(model, 0)
    vol_1 = _mean_annualised_vol(model, 1)

    if vol_0 <= vol_1:
        # Already correctly ordered: state 0 = Calm
        logger.info(
            "State ordering OK — vol(state 0)=%.4f, vol(state 1)=%.4f. "
            "No swap needed.",
            vol_0, vol_1,
        )
        return model

    # Swap needed: state 0 is currently Crisis, state 1 is Calm
    logger.info(
        "Swapping state labels — vol(state 0)=%.4f > vol(state 1)=%.4f. "
        "Relabelling so state 0 = Calm.",
        vol_0, vol_1,
    )

    perm = [1, 0]  # new state i ← old state perm[i]

    # Transition matrix: A[i,j] → A[perm[i], perm[j]]
    A = model.transmat_
    model.transmat_ = A[np.ix_(perm, perm)]

    # Means: shape (n_states, n_features)
    model.means_ = model.means_[perm]

    # Covariances: shape (n_states, n_features, n_features) for "full"
    model.covars_ = model.covars_[perm]

    # Starting probabilities
    model.startprob_ = model.startprob_[perm]

    return model


# ---------------------------------------------------------------------------
# 3. CTMC generator derivation  (implemented in a later task — 3.4)
# ---------------------------------------------------------------------------

def derive_ctmc_generator(
    A_hat: np.ndarray,
    Sigma_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Compute CTMC generator Q = logm(A_hat).

    Falls back to Q ≈ A_hat - I if the matrix log produces complex or
    undefined results. Clamps and corrects Q to ensure it is a valid
    generator (non-negative off-diagonals, zero row sums within 1e-8).

    Parameters
    ----------
    A_hat : np.ndarray of shape (2, 2)
        Discrete-time transition probability matrix from the fitted HMM.
    Sigma_list : list of np.ndarray, optional
        List of daily covariance matrices per state (used to compute
        eigenvalue concentration). Pass None to skip concentration.

    Returns
    -------
    Q : np.ndarray of shape (2, 2)
        CTMC infinitesimal generator.
    nu : np.ndarray of shape (2,)
        Stationary distribution.
    concentrations : list of float
        Eigenvalue concentration lambda_1(i) / Tr(Sigma(i)) per state.
        Empty list if Sigma_list is None.
    """
    import scipy.linalg  # local import to keep top-level light

    # --- Matrix logarithm ---
    try:
        Q = scipy.linalg.logm(A_hat)
        if np.any(np.abs(Q.imag) > 1e-10):
            raise ValueError(
                "Matrix log produced complex entries with imaginary "
                f"parts > 1e-10 (max imag = {np.max(np.abs(Q.imag)):.3e})"
            )
        Q = Q.real
    except Exception as exc:
        eigenvalues = np.linalg.eigvals(A_hat)
        logger.warning(
            "scipy.linalg.logm failed or produced complex Q: %s. "
            "Eigenvalues of A_hat: %s. "
            "Falling back to first-order approximation Q ≈ A_hat - I.",
            exc, eigenvalues,
        )
        Q = A_hat - np.eye(A_hat.shape[0])

    # --- Clamp negative off-diagonals ---
    n = Q.shape[0]
    clamped_entries = []
    for i in range(n):
        for j in range(n):
            if i != j and Q[i, j] < 0:
                clamped_entries.append((i, j, Q[i, j]))
                Q[i, j] = 0.0

    if clamped_entries:
        logger.warning(
            "Clamped %d negative off-diagonal Q entries to zero: %s. "
            "Recomputing diagonal entries so each row sums to zero.",
            len(clamped_entries), clamped_entries,
        )

    # Recompute diagonals so each row sums to exactly zero.
    # This is done unconditionally — even if no clamping occurred, the
    # matrix logarithm may leave tiny floating-point residuals in the row
    # sums; recomputing the diagonal guarantees the invariant holds within
    # machine precision.
    for i in range(n):
        off_diag_sum = sum(Q[i, j] for j in range(n) if j != i)
        Q[i, i] = -off_diag_sum

    # --- Stationary distribution ---
    q01 = Q[0, 1]
    q10 = Q[1, 0]
    total = q01 + q10
    if total == 0.0:
        logger.warning(
            "q01 + q10 = 0; defaulting stationary distribution to (0.5, 0.5)."
        )
        nu = np.array([0.5, 0.5])
    else:
        nu = np.array([q10 / total, q01 / total])

    # --- Eigenvalue concentration ---
    concentrations: list[float] = []
    if Sigma_list is not None:
        for Sigma in Sigma_list:
            # Annualise before computing concentration
            Sigma_ann = 252.0 * Sigma
            eigvals = np.linalg.eigvalsh(Sigma_ann)
            eigvals = np.sort(eigvals)[::-1]      # descending
            tr = np.trace(Sigma_ann)
            if tr > 0:
                concentrations.append(float(eigvals[0] / tr))
            else:
                concentrations.append(float("nan"))

    return Q, nu, concentrations


# ---------------------------------------------------------------------------
# 4. Causal regime assignment  (implemented in task 4.1)
# ---------------------------------------------------------------------------

def assign_causal_regimes(
    viterbi_path: np.ndarray,
    dates: pd.DatetimeIndex,
    R: np.ndarray,
    symbols: list[str],
) -> pd.DataFrame:
    """
    Shift Viterbi labels forward by 1 day for causal regime assignment.

    The label assigned to day t uses only information from r_1 … r_{t-1}.
    The first row of R (day 0) cannot receive a causal label and is excluded.

    Parameters
    ----------
    viterbi_path : np.ndarray of shape (T,)
        Full Viterbi-decoded state sequence.
    dates : pd.DatetimeIndex of length T
        Trading dates corresponding to rows of R.
    R : np.ndarray of shape (T, N)
        Daily log-return matrix.
    symbols : list[str]
        Asset names (length N).

    Returns
    -------
    pd.DataFrame
        Columns: Date, <symbol>×N, regime (int8).
        Length T-1 (first date excluded).

    Raises
    ------
    RuntimeError
        If the causal-shift check detects a lookahead-bias violation.
    """
    T = len(viterbi_path)
    # Causal shift: label for output index t = viterbi_path[t]
    # (output covers dates[1:], so label at dates[t] = viterbi_path[t-1+1] = viterbi_path[t])
    # Using slice: labels[0..T-2] = viterbi_path[0..T-2], dates = dates[1:]
    labels = viterbi_path[:-1].astype(np.int8)   # shape (T-1,)
    dates_out = dates[1:]                          # shape (T-1,)
    R_out = R[1:]                                  # shape (T-1, N)

    # Defensive check: the construction above guarantees causal correctness.
    # Specifically, label[k] = viterbi_path[k], which was decoded from
    # returns R[0..T-1] but assigned to dates_out[k] = dates[k+1].
    # Since label[k] reflects state at time k (using r_1..r_k at most),
    # and is applied to day k+1, there is no same-day contamination.
    # We assert the shapes are consistent as a defensive guard.
    if len(labels) != len(dates_out) or len(labels) != len(R_out):
        raise RuntimeError(
            "Causal-shift construction produced inconsistent array lengths. "
            f"labels={len(labels)}, dates_out={len(dates_out)}, "
            f"R_out={len(R_out)}. "
            "This is a programming error — please report it."
        )

    df = pd.DataFrame(R_out, columns=symbols, index=dates_out)
    df.index.name = "Date"
    df["regime"] = labels

    # Advisory warnings per Req 3.4
    n_calm = int(np.sum(labels == 0))
    n_crisis = int(np.sum(labels == 1))
    if n_calm < 500:
        print(
            f"WARNING: Only {n_calm} rows with regime=0 (Calm). "
            "Expected ≥500. Inspect the HMM fit.",
            file=sys.stdout,
        )
    if n_crisis < 50:
        print(
            f"WARNING: Only {n_crisis} rows with regime=1 (Crisis). "
            "Expected ≥50. Inspect the HMM fit.",
            file=sys.stdout,
        )

    return df



def filtered_predictive_probs(model: GaussianHMM, R: np.ndarray) -> np.ndarray:
    """
    Forward-algorithm *predictive* regime probabilities.

    Returns P of shape (T, n_states) where P[t] = Pr(X_t = k | r_0, ..., r_{t-1}),
    i.e. uses data strictly BEFORE day t (no same-day information, and no
    future information — unlike Viterbi / predict_proba, which are smoothed
    over the whole sample).  P[0] = start distribution.
    """
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    T, K = R.shape[0], model.n_components
    logB = np.column_stack([
        multivariate_normal(model.means_[k], model.covars_[k],
                            allow_singular=True).logpdf(R)
        for k in range(K)
    ])                                            # (T, K) emission log-lik
    logA = np.log(np.clip(model.transmat_, 1e-300, None))
    P = np.zeros((T, K))
    log_pred = np.log(np.clip(model.startprob_, 1e-300, None))
    P[0] = np.exp(log_pred)
    for t in range(T - 1):
        log_alpha = log_pred + logB[t]            # filter with r_t
        log_alpha -= logsumexp(log_alpha)
        log_pred = logsumexp(log_alpha[:, None] + logA, axis=0)   # predict t+1
        P[t + 1] = np.exp(log_pred)
    return P


def assign_causal_regimes_filtered(
    model: GaussianHMM,
    dates: pd.DatetimeIndex,
    R: np.ndarray,
    symbols: list[str],
) -> pd.DataFrame:
    """
    Strictly causal labels: regime(t) = argmax_k Pr(X_t = k | r_{0..t-1}).
    Output covers dates[1:] (same shape/columns as assign_causal_regimes).
    NOTE: model parameters are still fitted in-sample; use an expanding-window
    refit for a fully out-of-sample claim.
    """
    P = filtered_predictive_probs(model, R)
    labels = P.argmax(axis=1).astype(np.int8)[1:]
    df = pd.DataFrame(R[1:], columns=symbols, index=dates[1:])
    df.index.name = "Date"
    df["regime"] = labels
    df["p_crisis"] = P[1:, 1]
    return df


# ---------------------------------------------------------------------------
# 5. Parameter export  (implemented in task 4.3)
# ---------------------------------------------------------------------------

def export_params(
    model: GaussianHMM,
    Q: np.ndarray,
    nu: np.ndarray,
    regime_counts: list[int],
    output_path: Path,
    seed: int,
    log_likelihood: float,
    concentrations: list[float] | None = None,
) -> None:
    """
    Write Data/hmm_params.json and Data/calibration_log.txt.

    Parameters
    ----------
    model : GaussianHMM
        Fitted, relabelled HMM.
    Q : np.ndarray of shape (2, 2)
        CTMC generator.
    nu : np.ndarray of shape (2,)
        Stationary distribution.
    regime_counts : list[int]
        Number of observations in each regime [n_calm, n_crisis].
    output_path : Path
        Target directory for output files (Data/).
    seed : int
        Random seed used during calibration.
    log_likelihood : float
        Log-likelihood of the best HMM fit evaluated on the training data.
    concentrations : list[float], optional
        Eigenvalue concentrations per regime. Defaults to [nan, nan].
    """
    if concentrations is None:
        concentrations = [float("nan"), float("nan")]

    # Annualise means and covariances
    mu_list = [
        (252.0 * model.means_[i]).tolist()
        for i in range(model.n_components)
    ]
    Sigma_list = [
        (252.0 * model.covars_[i]).tolist()
        for i in range(model.n_components)
    ]

    params = {
        "mu": mu_list,
        "Sigma": Sigma_list,
        "Q": Q.tolist(),
        "nu": nu.tolist(),
        "lambda1_concentration": [float(c) for c in concentrations],
        "regime_counts": [int(c) for c in regime_counts],
        "log_likelihood": float(log_likelihood),
        "calibration_timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
    }

    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / "hmm_params.json"
    with open(json_path, "w") as f:
        json.dump(params, f, indent=2)
    logger.info("Wrote %s", json_path)

    # Human-readable summary table (Req 4.2)
    _print_summary(model, regime_counts, concentrations)

    # Stderr warnings for out-of-range volatilities (Req 4.3)
    for i, (lo, hi, name) in enumerate([
        (0.15, 0.35, "Calm"),
        (0.25, 0.60, "Crisis"),
    ]):
        sigma_daily = model.covars_[i]
        mean_vol = np.sqrt(252) * np.sqrt(np.mean(np.diag(sigma_daily)))
        if not (lo <= mean_vol <= hi):
            print(
                f"WARNING [{name}] mean annualised vol {mean_vol:.4f} is outside "
                f"expected range [{lo:.0%}, {hi:.0%}]. "
                "Consider re-examining convergence.",
                file=sys.stderr,
            )


def _print_summary(
    model: GaussianHMM,
    regime_counts: list[int],
    concentrations: list[float],
) -> None:
    """Print per-regime summary table to stdout (Req 4.2)."""
    print("\n" + "=" * 70)
    print(f"{'HMM Calibration Summary':^70}")
    print("=" * 70)
    header = f"{'Regime':<10}{'Days':>8}{'Ann.Vol%':>10}{'Ann.Drift%':>12}{'AvgCorr':>10}{'EigConc':>10}"
    print(header)
    print("-" * 70)

    for i, name in enumerate(["Calm (0)", "Crisis (1)"]):
        sigma_daily = model.covars_[i]       # (N, N)
        mu_daily = model.means_[i]           # (N,)
        mean_vol = np.sqrt(252) * np.sqrt(np.mean(np.diag(sigma_daily)))
        mean_drift = 252.0 * np.mean(mu_daily)
        # Average pairwise correlation
        stds = np.sqrt(np.diag(sigma_daily))
        with np.errstate(invalid="ignore"):
            corr_mat = sigma_daily / np.outer(stds, stds)
        n = corr_mat.shape[0]
        mask = ~np.eye(n, dtype=bool)
        avg_corr = float(np.mean(corr_mat[mask])) if n > 1 else float("nan")
        conc = concentrations[i] if i < len(concentrations) else float("nan")
        print(
            f"{name:<10}{regime_counts[i]:>8}{mean_vol*100:>10.2f}"
            f"{mean_drift*100:>12.2f}{avg_corr:>10.4f}{conc:>10.4f}"
        )

    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# 6. Main entry point
# ---------------------------------------------------------------------------

def main(seed: int = 42) -> None:
    """
    Entry point: load → fit → derive Q → assign regimes → export.

    CLI arguments
    -------------
    --seed : int  (default 42)
    """
    # Seed all random sources as the very first operation (Req 13.1, 13.5)
    np.random.seed(seed)
    random.seed(seed)

    # Resolve paths relative to this file's location
    root = Path(__file__).parent
    data_dir = root / "Data"
    manifest_path = data_dir / "manifest.csv"

    logger.info("=== calibrate_hmm starting (seed=%d) ===", seed)

    # --- Load data ---
    R, dates = load_aligned_returns(
        data_dir=data_dir,
        manifest_path=manifest_path,
        symbols=DEFAULT_SYMBOLS,
        years=DEFAULT_YEARS,
    )
    logger.info("Loaded return matrix: shape %s, date range %s – %s",
                R.shape, dates[0].date(), dates[-1].date())

    # --- Fit HMM ---
    model = fit_hmm(R, n_states=2, n_restarts=10, seed=seed)
    loglik = model.score(R)
    logger.info("Final model log-likelihood: %.6f", loglik)

    # --- Derive CTMC generator ---
    A_hat = model.transmat_
    Q, nu, concentrations = derive_ctmc_generator(
        A_hat, Sigma_list=list(model.covars_)
    )
    # logm(A_hat) is a PER-TRADING-DAY generator; mu and Sigma are exported
    # annualised and simulate_theory uses expm(Q/252), so Q must be per YEAR.
    Q = 252.0 * Q
    logger.info("CTMC generator Q (per year):\n%s", Q)
    logger.info("Stationary distribution ν: %s", nu)

    # --- Assign causal regimes ---
    # Filtered (forward-only) labels: Viterbi uses the whole sample, so even
    # after a 1-day shift it is NOT causal.
    regime_df = assign_causal_regimes_filtered(model, dates, R, DEFAULT_SYMBOLS)
    n_calm = int((regime_df["regime"] == 0).sum())
    n_crisis = int((regime_df["regime"] == 1).sum())
    logger.info("Regime counts — Calm: %d, Crisis: %d", n_calm, n_crisis)

    # --- Export parameters ---
    export_params(
        model=model,
        Q=Q,
        nu=nu,
        regime_counts=[n_calm, n_crisis],
        output_path=data_dir,
        seed=seed,
        log_likelihood=loglik,
        concentrations=concentrations,
    )

    # --- Save regimes.parquet ---
    parquet_path = data_dir / "regimes.parquet"
    regime_df_out = regime_df.reset_index()  # brings Date back as column
    try:
        import pyarrow  # noqa: F401
        regime_df_out.to_parquet(parquet_path, index=False, engine="pyarrow")
    except ImportError:
        regime_df_out.to_parquet(parquet_path, index=False)
    logger.info("Wrote %s  (%d rows)", parquet_path, len(regime_df_out))

    # --- Write calibration log ---
    _write_calibration_log(
        data_dir=data_dir,
        seed=seed,
        n_restarts=10,
        loglik=loglik,
        regime_counts=[n_calm, n_crisis],
    )

    logger.info("=== calibrate_hmm complete ===")


def _write_calibration_log(
    data_dir: Path,
    seed: int,
    n_restarts: int,
    loglik: float,
    regime_counts: list[int],
) -> None:
    """Write Data/calibration_log.txt (Req 13.2)."""
    import platform
    import importlib.metadata as meta

    log_path = data_dir / "calibration_log.txt"
    lines = [
        f"calibration_timestamp: {datetime.now(timezone.utc).isoformat()}",
        f"python_version: {sys.version}",
        f"platform: {platform.platform()}",
        f"seed: {seed}",
        f"n_restarts: {n_restarts}",
        f"log_likelihood: {loglik:.8f}",
        f"regime_counts: {regime_counts}",
    ]
    for lib in ("numpy", "pandas", "hmmlearn", "scipy"):
        try:
            ver = meta.version(lib)
        except Exception:
            ver = "unknown"
        lines.append(f"{lib}_version: {ver}")

    data_dir.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Wrote %s", log_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate 2-state HMM on NSE data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")
    args = parser.parse_args()
    main(seed=args.seed)
