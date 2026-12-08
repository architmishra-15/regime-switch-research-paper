"""Long-only basket/cash ergodic CRRA HJB, in log certainty-equivalent units."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, MatrixRankWarning
import warnings


def solve(mu, variance, Q, rate, gamma, buy, sell, intervals=1000):
    mu, var, Q = map(lambda v: np.asarray(v, dtype=float), (mu, variance, Q))
    k = len(mu)
    if (var.shape != (k,) or Q.shape != (k, k) or not np.allclose(Q.sum(1), 0)
            or np.any(Q - np.diag(np.diag(Q)) < 0) or np.any(var <= 0)
            or gamma <= 0 or not 0 < buy < 1 or not 0 < sell < 1 or intervals < 10
            or not all(np.isfinite(v).all() for v in (mu, var, Q, [rate, gamma, buy, sell]))):
        raise ValueError("Invalid coefficients, costs or grid.")
    if k > 1:
        from scipy.sparse.csgraph import connected_components
        if connected_components(Q, directed=True, connection="strong")[0] != 1:
            raise ValueError("A shared growth rate requires communicating regimes.")
    n = intervals + 1
    size = k * n
    h = 1 / intervals
    x = np.tile(np.linspace(0, 1, n), k)
    m, v = np.repeat(mu, n), np.repeat(var, n)
    G = rate + x * (m - rate) - gamma * v * x**2 / 2
    drift = x * (1-x) * (m - rate - gamma*v*x)
    diffusion = v * (x*(1-x))**2 / 2
    left = diffusion/h**2 + np.maximum(-drift, 0)/h
    right = diffusion/h**2 + np.maximum(drift, 0)/h
    ix = np.arange(size)
    lo = np.maximum(ix - 1, (ix//n)*n)
    hi = np.minimum(ix + 1, (ix//n+1)*n-1)
    # Integrate the gradient constraints exactly over each trade step.
    buy_fee = np.log1p(buy*h/(1+buy*x))
    sell_fee = np.log1p(sell*h/(1-sell*x))
    theta = 1-gamma
    def increment(delta):
        return np.expm1(theta*delta)/theta if theta else delta
    target = np.clip((m-rate)/(gamma*v), 0, 1)
    width = (3*(buy+sell)*target**2*(1-target)**2/(4*gamma))**(1/3)
    policy = np.where(x<target-width, 1, np.where(x>target+width, 2, 0))
    psi = np.zeros(size)
    beta = 0.
    anchor = intervals//2
    for iteration in range(2000):
        dl, dr = psi[lo]-psi, psi[hi]-psi
        flow = G-beta + left*increment(dl) + right*increment(dr)
        jumps = []
        for j in range(k):
            dest = j*n + ix%n
            delta = psi[dest]-psi
            q = Q[ix//n, j] * (ix//n != j)
            flow += q*increment(delta)
            jumps.append((dest, q*np.exp(theta*delta)))
        b = (dr-buy_fee)/h
        s = (dl-sell_fee)/h
        b[hi==ix], s[lo==ix] = -np.inf, -np.inf
        branches = np.array([flow,b,s])
        residual = branches.max(axis=0)
        if iteration and max(abs(residual)) < 5e-12:
            break
        if iteration:
            best = branches.argmax(axis=0)
            policy = np.where(residual-branches[policy,ix]>1e-13, best, policy)
        active = policy==0
        wl = np.where(active,left*np.exp(theta*dl), (policy==2)/h)
        wr = np.where(active,right*np.exp(theta*dr), (policy==1)/h)
        diag = -wl-wr
        rows, cols, vals = [ix,ix], [lo,hi], [wl,wr]
        for dest, weight in jumps:
            weight = weight*active
            rows.append(ix); cols.append(dest); vals.append(weight)
            diag -= weight
        rows.extend([ix,ix,[size]]); cols.extend([ix,np.full(size,size),[anchor]])
        vals.extend([diag,-active.astype(float),[1.]])
        jac = coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                         shape=(size+1,size+1)).tocsc()
        rhs = -np.r_[branches[policy,ix],psi[anchor]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)
            step = spsolve(jac, rhs)
        if not np.isfinite(step).all() or max(abs(step)) > 1:
            # A provisional policy can have multiple recurrent classes. A
            # pseudo-time step regularizes its evaluation, keeping the original
            # undiscounted residual as the convergence criterion.
            from scipy.sparse import diags
            update = spsolve(jac[:-1,:-1] - diags(np.ones(size)), rhs[:-1])
            step = np.r_[update-update[anchor], update[anchor]]
        if not np.isfinite(step).all():
            raise RuntimeError("Singular policy evaluation")
        psi += step[:-1]
        beta += step[-1]
    else:
        raise RuntimeError("Active-set solver did not converge")
    bands = []
    for i in range(k):
        nt = np.flatnonzero(policy.reshape(k,n)[i]==0)
        if not len(nt) or np.any(np.diff(nt)!=1):
            raise RuntimeError("No contiguous inaction set detected")
        bands.append((nt[0]*h,nt[-1]*h))
    return beta, np.array(bands), max(abs(residual)), iteration





