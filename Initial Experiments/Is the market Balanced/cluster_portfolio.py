"""
Cluster-based long/short allocation with a crash-stressed risk model.

Idea
  * Each cluster becomes a SLEEVE: inverse-volatility basket of its members.
  * Sleeve weights u_c (signed) minimise risk measured ON MARKET-DOWN DAYS,
    subject to a net exposure and a (downside-)beta target.
  * Longs and shorts therefore emerge from the risk model:
      - the sleeves that diversify the book are held long,
      - the sleeves that are positively correlated with the longs in a sell-off
        and have the highest downside beta are the shorts (they hedge).
  * Everything is walk-forward: clusters and weights at date t use only data
    before t.

Clusters come from the residual (market-removed) correlation graph. That graph
says how stocks move relative to the market; it says nothing by itself about how
they behave in a crash, so the crash behaviour is estimated separately
(stress second-moment matrix and downside betas).

Needs signed_balance.py and hierarchical_balance.py in the same folder.
Research code, not investment advice.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from signed_balance import residual_correlation, free_k_labels
from hierarchical_balance import absorb_small

TRADING_DAYS = 252


# ----------------------------------------------------------------------------
# Clustering (on the training window only)
# ----------------------------------------------------------------------------
def cluster_free_k(train, min_size=5):
    C = residual_correlation(train)
    lab = free_k_labels(C, alpha=1.0, n_seeds=2, n_restarts=10)
    return absorb_small(C, lab, min_size)


# ----------------------------------------------------------------------------
# Sleeves and risk model
# ----------------------------------------------------------------------------
def sleeve_weights(train, labels):
    """n x K matrix: inverse-vol weights within each cluster (each column sums to 1)."""
    labels = np.asarray(labels)
    vol = train.std().to_numpy()
    cols = np.unique(labels)
    X = np.zeros((train.shape[1], len(cols)))
    for j, c in enumerate(cols):
        m = labels == c
        iv = 1.0 / vol[m]
        X[m, j] = iv / iv.sum()
    return pd.DataFrame(X, index=train.columns, columns=cols)


def stress_stats(S, mkt, q=0.10, lam=0.5, kappa=0.0):
    """
    S   : T x K sleeve returns, mkt : T market returns.
    Returns (Sigma, beta_down), both annualised-ready.
      Sigma     = lam * E[s s' | market in worst q] + (1-lam) * Cov(s)
                  (uses the SECOND moment on down days, so the mean loss counts)
      beta_down = Cov(s, m | down) / Var(m | down), then shrunk by kappa toward the
                  full-sample beta: (1-kappa)*beta_down + kappa*beta_full
    """
    down = (mkt <= mkt.quantile(q)).to_numpy()
    Sd, md = S.to_numpy()[down], mkt.to_numpy()[down]
    m2 = Sd.T @ Sd / len(Sd)
    cov = np.cov(S.to_numpy(), rowvar=False).reshape(S.shape[1], S.shape[1])
    Sigma = lam * m2 + (1 - lam) * cov
    md_c = md - md.mean()
    beta = ((Sd - Sd.mean(0)).T @ md_c) / (md_c @ md_c)
    if kappa > 0:                                   # shrink toward the full-sample beta
        mc = mkt.to_numpy() - mkt.mean()
        Sc = S.to_numpy() - S.to_numpy().mean(0)
        beta = (1 - kappa) * beta + kappa * (Sc.T @ mc) / (mc @ mc)
    return Sigma, beta


def allocate(Sigma, beta, net=1.0, beta_target=0.0, gross=3.0, cap=1.5, beta_penalty=50.0):
    """
    min  u' Sigma u  +  beta_penalty * (u'beta - beta_target)^2
    s.t. sum(u) = net,  sum|u| <= gross,  |u_c| <= cap     (u = p - n, p,n >= 0)
    Sigma is annualised internally. Falls back to equal weights if the solver fails.

    The objective is risk-only (clusters give no return forecast), so net=0 with
    beta_target=0 has the trivial solution u=0 (cash). Expected return can only come
    from the net exposure; net is the dial between return and crash protection.
    The beta target is a soft penalty: if gross/cap are too tight it is only
    partly met, so check the realised beta_down in the walk-forward log.
    """
    K = len(beta)
    Sg = Sigma * TRADING_DAYS

    def f(z):
        u = z[:K] - z[K:]
        return u @ Sg @ u + beta_penalty * (u @ beta - beta_target) ** 2

    cons = [
        {"type": "eq", "fun": lambda z: z[:K].sum() - z[K:].sum() - net},
        {"type": "ineq", "fun": lambda z: gross - z.sum()},
    ]
    x0 = np.full(K, net / K)
    z0 = np.concatenate([np.maximum(x0, 0), np.maximum(-x0, 0)])
    res = minimize(f, z0, method="SLSQP", bounds=[(0, cap)] * (2 * K), constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    if not res.success:
        return x0, False
    return res.x[:K] - res.x[K:], True


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def corr_regimes(S, mkt, q=0.10):
    """Sleeve correlation matrices on normal days and on the worst-q market days."""
    down = mkt <= mkt.quantile(q)
    return S[~down].corr(), S[down].corr()


def describe_allocation(train, labels, X, u, beta, top=6):
    rows = []
    vol = train.std().to_numpy()
    for j, c in enumerate(X.columns):
        mem = X.index[X[c] > 0]
        order = X.loc[mem, c].sort_values(ascending=False).index[:top]
        rows.append(dict(cluster=c, size=len(mem), u=round(u[j], 3),
                         beta_down=round(beta[j], 2), members=", ".join(order)))
    return pd.DataFrame(rows).sort_values("u", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Walk-forward backtest
# ----------------------------------------------------------------------------
def walk_forward(
    rets,
    lookback=504,
    rebalance=21,
    refit_every=252,
    cluster_fn=cluster_free_k,
    q=0.10,
    lam=0.5,
    net=1.0,
    beta_target=0.0,
    gross=3.0,
    cap=1.5,
    cost_bps=5.0,          # one-way, on traded notional
    borrow_bps=50.0,       # annual, on short notional
    beta_shrink=0.0,       # kappa: shrink downside beta toward full-sample beta
):
    """
    Daily-rebalanced-to-constant-weights approximation within each holding period.
    Returns (pnl: Series, weights: DataFrame at rebalance dates, log: DataFrame).
    """
    w_prev = pd.Series(0.0, index=rets.columns)
    labels, last_fit = None, -10**9
    pnl, wts, log = [], {}, []

    for t in range(lookback, len(rets), rebalance):
        train = rets.iloc[t - lookback:t]
        if labels is None or t - last_fit >= refit_every:
            labels, last_fit = cluster_fn(train), t
        X = sleeve_weights(train, labels)
        S = train @ X
        mkt = train.mean(axis=1)
        Sigma, beta = stress_stats(S, mkt, q, lam, beta_shrink)
        u, ok = allocate(Sigma, beta, net, beta_target, gross, cap)

        w = X @ u
        hold = rets.iloc[t:t + rebalance]
        r = hold @ w
        turnover = (w - w_prev).abs().sum()
        r.iloc[0] -= turnover * cost_bps / 1e4
        r -= w[w < 0].abs().sum() * borrow_bps / 1e4 / TRADING_DAYS

        pnl.append(r)
        wts[rets.index[t]] = w
        log.append(dict(date=rets.index[t], k=len(u), ok=ok, gross=float(np.abs(w).sum()),
                        net=float(w.sum()), beta_down=float(u @ beta), turnover=float(turnover)))
        w_prev = w

    return pd.concat(pnl), pd.DataFrame(wts).T, pd.DataFrame(log).set_index("date")


def evaluate(pnl, mkt, name="", crash_q=0.05):
    """Return/risk plus behaviour on the market's worst days (all in the same period)."""
    mkt = mkt.loc[pnl.index]
    eq = (1 + pnl).cumprod()
    crash = mkt <= mkt.quantile(crash_q)
    beta = np.cov(pnl, mkt)[0, 1] / mkt.var()
    out = {
        "ann_return": pnl.mean() * TRADING_DAYS,
        "ann_vol": pnl.std() * np.sqrt(TRADING_DAYS),
        "sharpe": pnl.mean() / pnl.std() * np.sqrt(TRADING_DAYS),
        "max_drawdown": (eq / eq.cummax() - 1).min(),
        "worst_day": pnl.min(),
        "beta": beta,
        "mean_on_mkt_worst_5pct": pnl[crash].mean(),
        "mkt_mean_on_those_days": mkt[crash].mean(),
        "ret_in_worst_month": pnl.rolling(21).sum().min(),
    }
    return pd.Series(out, name=name)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    from signed_balance import load_returns

    # start early enough to include the Feb-Mar 2020 crash after a 2-year lookback
    rets = load_returns(start="2016-01-01", end="2026-01-01")
    mkt = rets.mean(axis=1)

    pnl, weights, log = walk_forward(rets)
    ew = mkt.loc[pnl.index]                       # equal-weight long-only benchmark

    table = pd.concat([evaluate(pnl, mkt, "cluster long/short"),
                       evaluate(ew, mkt, "equal-weight long-only")], axis=1)
    print(table.round(4).to_string())
    print("\nrebalance log:\n", log.describe().round(3).to_string())

    # last allocation in detail
    train = rets.iloc[-504:]
    labels = cluster_free_k(train)
    X = sleeve_weights(train, labels)
    S = train @ X
    Sigma, beta = stress_stats(S, train.mean(axis=1))
    u, _ = allocate(Sigma, beta)
    print("\nlatest allocation:\n", describe_allocation(train, labels, X, u, beta).to_string(index=False))
    normal, stress = corr_regimes(S, train.mean(axis=1))
    print("\nsleeve correlations, normal days:\n", normal.round(2).to_string())
    print("\nsleeve correlations, worst 10% market days:\n", stress.round(2).to_string())

    pnl.to_csv("portfolio_pnl.csv")
    weights.to_csv("portfolio_weights.csv")


if __name__ == "__main__":
    main()