"""Basket/cash CRRA solver entry point. Use solve() for the corrected ergodic
problem. Legacy grid, spread-variance and operator helpers below are retained
for compatibility; they do not define the basket/cash HJB.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Default friction parameters (Finance Act 2024)
# ---------------------------------------------------------------------------

#: Buy-side friction: 0.10% STT + 0.015% stamp duty.
LAMBDA_BUY_DEFAULT: float = 0.00115

#: Sell-side friction: 0.10% STT only (no stamp duty on sells).
LAMBDA_SELL_DEFAULT: float = 0.001

#: Default gain fraction: fraction of unrealised gain realised per rebalancing trade.
GAIN_FRACTION_DEFAULT: float = 0.5


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class ConvergenceError(Exception):
    """Raised when policy iteration exceeds max_iter without converging."""


# ---------------------------------------------------------------------------
# Grid construction
# ---------------------------------------------------------------------------

def build_grid(n_points: int = 2000) -> np.ndarray:
    """Return a uniform grid of *n_points* strictly interior to (0, 1).

    The grid is ``np.linspace(0, 1, n_points + 2)[1:-1]``, which gives exactly
    *n_points* values, all in the open interval ``(0, 1)``, with uniform spacing
    ``h = 1 / (n_points + 1)``.

    Parameters
    ----------
    n_points : int
        Number of interior grid points.  Must be >= 1000 (enforced by callers).

    Returns
    -------
    pi : np.ndarray, shape (n_points,)
        Interior grid points in (0, 1) exclusive.

    Examples
    --------
    >>> pi = build_grid(2000)
    >>> len(pi)
    2000
    >>> pi[0] > 0 and pi[-1] < 1
    True
    >>> h = 1 / (2000 + 1)
    >>> abs(pi[1] - pi[0] - h) < 1e-14
    True
    """
    return np.linspace(0.0, 1.0, n_points + 2)[1:-1]


# ---------------------------------------------------------------------------
# Covariance reduction
# ---------------------------------------------------------------------------

def collapse_to_sigma_rel(
    Sigma: np.ndarray,
    e1_idx: int = 0,
    e2_idx: int = 1,
) -> float:
    """Collapse a full *N x N* covariance matrix to the 2-asset relative variance.

    Computes::

        sigma_rel^2  =  Sigma[e1, e1] + Sigma[e2, e2] - 2 * Sigma[e1, e2]

    This is the variance of the return spread ``r_{e1} - r_{e2}``, i.e.
    ``z^T Sigma z`` with ``z = e_{e1} - e_{e2}``.  For any positive semi-definite
    ``Sigma`` the result is guaranteed to be non-negative.

    The default indices correspond to:

    * ``e1_idx = 0`` → HDFCBANK (largest NIFTY 50 constituent)
    * ``e2_idx = 1`` → ICICIBANK (second-largest NIFTY 50 constituent)

    See the module docstring for the full derivation.

    Parameters
    ----------
    Sigma : np.ndarray, shape (N, N)
        Annualised covariance matrix.  Must be positive semi-definite.
    e1_idx : int
        Row/column index of the first asset in *Sigma*.  Defaults to 0 (HDFCBANK).
    e2_idx : int
        Row/column index of the second asset in *Sigma*.  Defaults to 1 (ICICIBANK).

    Returns
    -------
    sigma_rel_sq : float
        Non-negative relative variance ``sigma_rel^2``.

    Raises
    ------
    AssertionError
        If the computed value is negative (which would indicate that *Sigma* is not
        positive semi-definite).

    Examples
    --------
    >>> import numpy as np
    >>> Sigma = np.array([[0.04, 0.02], [0.02, 0.09]])
    >>> collapse_to_sigma_rel(Sigma, 0, 1)
    0.09
    """
    sigma_rel_sq: float = (
        float(Sigma[e1_idx, e1_idx])
        + float(Sigma[e2_idx, e2_idx])
        - 2.0 * float(Sigma[e1_idx, e2_idx])
    )
    assert sigma_rel_sq >= 0.0, (
        f"sigma_rel^2 = {sigma_rel_sq:.6e} is negative for asset pair "
        f"({e1_idx}, {e2_idx}); Sigma may not be positive semi-definite."
    )
    return sigma_rel_sq


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_params(
    gamma: float,
    lambda_buy: float,
    lambda_sell: float,
    gain_fraction: float,
    n_grid: int,
) -> None:
    """Validate solver input parameters and raise ``ValueError`` for any that are
    out of domain.

    Parameters
    ----------
    gamma : float
        Relative risk-aversion coefficient.  Must be strictly positive.
    lambda_buy : float
        Buy-side transaction cost fraction.  Must be non-negative.
    lambda_sell : float
        Sell-side transaction cost fraction (before tax-drag adjustment).
        Must be non-negative.
    gain_fraction : float
        Fraction of unrealised gain realised per rebalancing trade.
        Must be in ``[0, 1]``.
    n_grid : int
        Number of interior grid points.  Must be at least 1,000.

    Raises
    ------
    ValueError
        With a message identifying the specific invalid parameter, if any of the
        following conditions hold:

        * ``gamma <= 0``
        * ``lambda_buy < 0``
        * ``lambda_sell < 0``
        * ``gain_fraction < 0`` or ``gain_fraction > 1``
        * ``n_grid < 1000``

    Examples
    --------
    >>> validate_params(5.0, 0.00115, 0.001, 0.5, 2000)  # no error
    >>> validate_params(-1.0, 0.00115, 0.001, 0.5, 2000)
    Traceback (most recent call last):
        ...
    ValueError: gamma must be strictly positive, got -1.0
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be strictly positive, got {gamma!r}")
    if lambda_buy < 0:
        raise ValueError(
            f"lambda_buy must be non-negative, got {lambda_buy!r}"
        )
    if lambda_sell < 0:
        raise ValueError(
            f"lambda_sell must be non-negative, got {lambda_sell!r}"
        )
    if not (0.0 <= gain_fraction <= 1.0):
        raise ValueError(
            f"gain_fraction must be in [0, 1], got {gain_fraction!r}"
        )
    if n_grid < 1000:
        raise ValueError(
            f"n_grid must be at least 1000, got {n_grid!r}"
        )


# ---------------------------------------------------------------------------
# Tax-drag computation
# ---------------------------------------------------------------------------

def compute_effective_sell_costs(
    lambda_sell: float,
    gain_fraction: float,
) -> tuple:
    """Compute the effective sell-side costs after STCG and LTCG tax adjustments.

    Under Finance Act 2024, capital-gains tax adds an extra effective friction to
    the sell side:

    * Short-term capital gains (STCG, holding period < 252 trading days): 20% rate
    * Long-term capital gains (LTCG, holding period >= 252 trading days): 12.5% rate

    The effective sell costs are::

        lambda_sell_stcg = lambda_sell + 0.20  * gain_fraction
        lambda_sell_ltcg = lambda_sell + 0.125 * gain_fraction

    Parameters
    ----------
    lambda_sell : float
        Base sell-side transaction cost (pre-tax).  Should be non-negative.
    gain_fraction : float
        Fraction of unrealised gain that is realised in a typical rebalancing trade.
        Must be in ``[0, 1]``.

    Returns
    -------
    lambda_sell_stcg : float
        Effective sell cost for a short-term holding.
    lambda_sell_ltcg : float
        Effective sell cost for a long-term holding.

    Examples
    --------
    >>> stcg, ltcg = compute_effective_sell_costs(0.001, 0.5)
    >>> abs(stcg - (0.001 + 0.20 * 0.5)) < 1e-15
    True
    >>> abs(ltcg - (0.001 + 0.125 * 0.5)) < 1e-15
    True
    """
    lambda_sell_stcg: float = lambda_sell + 0.20 * gain_fraction
    lambda_sell_ltcg: float = lambda_sell + 0.125 * gain_fraction
    return lambda_sell_stcg, lambda_sell_ltcg


# ---------------------------------------------------------------------------
# Differential operator assembly
# ---------------------------------------------------------------------------

def build_differential_operator(
    pi: np.ndarray,
    mu_rel: float,
    sigma_rel_sq: float,
    q_ii: float,
    r: float = 0.0,
    gamma: float = 5.0,
) -> "scipy.sparse.csr_matrix":
    """Assemble the tridiagonal finite-difference matrix for the second-order
    elliptic operator *L_i* acting on v(·, i).

    The operator is::

        L_i v(π)  :=  (1/2) σ_rel²(i) π²(1−π)² v''(π)
                      +  μ_rel(i) π(1−π) v'(π)
                      −  γ v(π)

    When embedded in the coupled HJB QVI the full per-regime diagonal block
    becomes ``L_i + q_{ii} I`` (where ``q_{ii} < 0`` is the diagonal entry of
    the CTMC generator), which is exactly what this function returns.

    **Finite-difference stencils**

    Let *N* = ``len(pi)``, ``h = pi[1] - pi[0]`` (uniform spacing), and
    ``a_j = 0.5 * σ_rel² * π_j² * (1−π_j)²``,
    ``b_j = μ_rel * π_j * (1−π_j)``.

    *Interior rows* (1 ≤ j ≤ N−2) — central differences::

        v'(π_j)  ≈  (v_{j+1} − v_{j−1}) / (2h)
        v''(π_j) ≈  (v_{j+1} − 2 v_j + v_{j−1}) / h²

    Row j entries::

        lower : a_j/h²  −  b_j/(2h)
        diag  : −2 a_j/h²  −  γ  +  q_{ii}
        upper : a_j/h²  +  b_j/(2h)

    *Boundary rows* (j = 0 and j = N−1) — one-sided differences
    (ghost points beyond the domain set to zero)::

        j = 0  (left boundary, forward differences):
            v'(π_0)  ≈  (v_1 − v_0) / h
            v''(π_0) ≈  (v_1 − 2 v_0) / h²

            lower : 0
            diag  : −2 a_0/h²  −  b_0/h  −  γ  +  q_{ii}
            upper :    a_0/h²  +  b_0/h

        j = N−1 (right boundary, backward differences):
            v'(π_{N-1})  ≈  (v_{N-1} − v_{N-2}) / h
            v''(π_{N-1}) ≈  (v_{N-2} − 2 v_{N-1}) / h²

            lower :    a_{N-1}/h²  −  b_{N-1}/h
            diag  : −2 a_{N-1}/h²  +  b_{N-1}/h  −  γ  +  q_{ii}
            upper : 0

    The coefficients ``a_j`` vanish at the endpoints (since
    ``a_j ∝ π_j²(1−π_j)²``), so the ghost-point treatment has negligible
    numerical impact while keeping the matrix strictly tridiagonal.

    Parameters
    ----------
    pi : np.ndarray, shape (N,)
        Uniform interior grid in ``(0, 1)``, as returned by :func:`build_grid`.
    mu_rel : float
        Relative drift ``μ_1(i) − μ_2(i)`` in regime *i*.
    sigma_rel_sq : float
        Relative variance ``σ_rel²(i)`` in regime *i*.  Must be non-negative.
    q_ii : float
        Diagonal entry of the CTMC generator for regime *i* (non-positive).
        The function adds ``q_{ii} * I`` to the operator so that the returned
        block matrix is ``L_i + q_{ii} I = L_i − q_{ij} I``.
    r : float
        Risk-free rate (default 0).  Currently unused — reserved for future
        discounting; included for interface compatibility with
        :func:`policy_iteration`.
    gamma : float
        Relative risk-aversion coefficient (must be strictly positive).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (N, N)
        Sparse tridiagonal matrix representing ``L_i + q_{ii} I``.

    Examples
    --------
    >>> import numpy as np
    >>> pi = build_grid(100)
    >>> L = build_differential_operator(pi, mu_rel=0.05, sigma_rel_sq=0.04,
    ...                                  q_ii=-0.5, gamma=5.0)
    >>> L.shape
    (100, 100)
    >>> import scipy.sparse
    >>> scipy.sparse.issparse(L)
    True
    """
    import scipy.sparse  # local import to avoid top-level mandatory dependency

    N: int = len(pi)
    h: float = float(pi[1] - pi[0])  # uniform spacing
    h2: float = h * h

    # --- PDE coefficients at each grid point ---
    a: np.ndarray = 0.5 * sigma_rel_sq * pi ** 2 * (1.0 - pi) ** 2  # (N,)
    b: np.ndarray = mu_rel * pi * (1.0 - pi)                          # (N,)

    # --- Monotone (upwind) scheme -------------------------------------------
    # Central differencing for the drift term gives NEGATIVE off-diagonals near
    # pi=0,1 (a -> 0, drift dominates), breaking the M-matrix property that
    # policy iteration / viscosity-solution convergence rely on.  Use upwind:
    # forward difference where b>=0, backward where b<0.  Ghost points outside
    # (0,1) are zero (a, b -> 0 there).
    bp = np.maximum(b, 0.0)
    bm = np.minimum(b, 0.0)
    lower = a / h2 - bm / h
    upper = a / h2 + bp / h
    diag  = -2.0 * a / h2 - bp / h + bm / h - gamma + q_ii

    # --- Assemble sparse tridiagonal matrix in CSR format ---
    offsets = np.array([-1, 0, 1])
    data = [lower[1:], diag, upper[:-1]]  # scipy diags convention (drops ghost entries)
    L = scipy.sparse.diags(data, offsets, shape=(N, N), format="csr")
    return L

from basket_cash_hjb import solve

if __name__ == "__main__":
    from pathlib import Path
    from run_basket_cash import main
    folder = Path(__file__).resolve().parent
    main(folder / "training_model.json", folder / "basket_cash_results.csv")
