"""
Out-of-sample checks of the clusters and of the allocation built on them.

For each fold: fit clusters on a training window, then measure on the NEXT, unseen
period
  1. within- vs between-cluster correlation (raw and market-adjusted), with a
     label-shuffling null,
  2. sign agreement (market-adjusted corr > 0 within, < 0 between),
  3. out-of-sample assignment rate (is a stock still most correlated with its own cluster?),
  4. behaviour on normal vs market-down days,
  5. the allocation's inputs: predicted vs realised downside betas and the
     realised downside beta / mean return of the portfolio on test down days.

Needs signed_balance.py, hierarchical_balance.py and cluster_portfolio.py.
"""
import numpy as np
import pandas as pd

from signed_balance import residualize_on_market
from cluster_portfolio import cluster_free_k, sleeve_weights, stress_stats, allocate


# ----------------------------------------------------------------------------
# Correlation helpers
# ----------------------------------------------------------------------------
def corr_nan(returns, resid):
    """Correlation matrix with NaN on the diagonal; resid=True removes the equal-weight market."""
    R = residualize_on_market(returns) if resid else returns
    C = R.corr().to_numpy(copy=True)
    np.fill_diagonal(C, np.nan)
    return C


def within_between(C, lab):
    n = len(lab)
    off = ~np.eye(n, dtype=bool)
    same = (lab[:, None] == lab[None, :]) & off
    diff = lab[:, None] != lab[None, :]
    return (np.nanmean(C[same]), np.nanmean(C[diff]),
            float((C[same] > 0).mean()), float((C[diff] < 0).mean()))


def block_means(C, lab):
    """K x K matrix of mean pairwise correlation (diagonal = within-cluster mean)."""
    ks = np.unique(lab)
    B = np.array([[np.nanmean(C[np.ix_(lab == a, lab == b)]) for b in ks] for a in ks])
    return pd.DataFrame(B, index=ks, columns=ks)


def assign_rate(C, lab):
    """Share of stocks whose mean correlation is highest to their own cluster."""
    ks = np.unique(lab)
    M = np.column_stack([np.nanmean(C[:, lab == k], axis=1) for k in ks])
    return float(np.mean(ks[M.argmax(1)] == lab))


# ----------------------------------------------------------------------------
# One fold
# ----------------------------------------------------------------------------
def fold_report(train, test, q_test=0.2, n_perm=200, seed=0, beta_shrink=0.0, **alloc_kw):
    rng = np.random.default_rng(seed)
    lab = np.asarray(cluster_free_k(train))
    ks = np.unique(lab)

    # --- clusters: train vs test, market-adjusted ---
    Ctr, Cte = corr_nan(train, True), corr_nan(test, True)
    w_tr, b_tr, _, _ = within_between(Ctr, lab)
    w_te, b_te, sw, sb = within_between(Cte, lab)
    gap = w_te - b_te
    null_gap = np.array([np.subtract(*within_between(Cte, rng.permutation(lab))[:2])
                         for _ in range(n_perm)])
    z = (gap - null_gap.mean()) / null_gap.std()
    ar = assign_rate(Cte, lab)
    ar_null = np.mean([assign_rate(Cte, rng.permutation(lab)) for _ in range(50)])

    # --- held-out balance: frustrated share of edges vs the best trivial partition ---
    iu, ju = np.triu_indices(len(lab), 1)
    w = Cte[iu, ju]
    same_e = lab[iu] == lab[ju]
    frus = ((w > 0) & ~same_e) | ((w < 0) & same_e)
    tot_w = np.abs(w).sum()
    frus_cnt, frus_w = float(frus.mean()), float(np.abs(w[frus]).sum() / tot_w)
    triv_cnt = float(min((w > 0).mean(), (w < 0).mean()))      # one cluster or all singletons
    triv_w = float(min(w[w > 0].sum(), -w[w < 0].sum()) / tot_w)
    n_edges, frus_n, W_total, W_frus = len(w), int(frus.sum()), float(tot_w), float(np.abs(w[frus]).sum())

    # --- raw correlations, normal vs down days of the test period ---
    m_te = test.mean(axis=1)
    down = (m_te <= m_te.quantile(q_test)).to_numpy()
    wn, bn, _, _ = within_between(corr_nan(test[~down], False), lab)
    wd, bd, _, _ = within_between(corr_nan(test[down], False), lab)

    # --- allocation inputs ---
    X = sleeve_weights(train, lab)
    S_tr, S_te = train @ X, test @ X
    Sigma, beta_tr = stress_stats(S_tr, train.mean(axis=1), 0.10, 0.5, beta_shrink)  # train side only
    _, beta_te = stress_stats(S_te, m_te, q_test, 0.5)
    u, ok = allocate(Sigma, beta_tr, **alloc_kw)
    port = test @ (X @ u)
    row = dict(
        k=len(ks), sizes=" ".join(map(str, np.unique(lab, return_counts=True)[1])),
        resid_within_tr=w_tr, resid_between_tr=b_tr,
        resid_within_te=w_te, resid_between_te=b_te, gap_te=gap, gap_z=z,
        sign_within_pos=sw, sign_between_neg=sb,
        frus_cnt_te=frus_cnt, triv_cnt_te=triv_cnt, frus_w_te=frus_w, triv_w_te=triv_w,
        n_edges_te=n_edges, frus_n_te=frus_n, W_total_te=W_total, W_frus_te=W_frus,
        assign_rate=ar, assign_rate_null=ar_null,
        raw_within_normal=wn, raw_between_normal=bn, raw_within_down=wd, raw_between_down=bd,
        u=np.round(u, 2).tolist(), beta_down_train=np.round(beta_tr, 2).tolist(),
        beta_down_test=np.round(beta_te, 2).tolist(),
        port_beta_pred=float(u @ beta_tr), port_beta_real=float(u @ beta_te),
        port_mean_down=float(port[down].mean()), mkt_mean_down=float(m_te[down].mean()),
    )
    blocks = dict(
        resid_train=block_means(Ctr, lab), resid_test=block_means(Cte, lab),
        raw_normal=block_means(corr_nan(test[~down], False), lab),
        raw_down=block_means(corr_nan(test[down], False), lab),
        stress_sleeves_train=S_tr[(train.mean(axis=1) <= train.mean(axis=1).quantile(0.10)).to_numpy()].corr(),
        stress_sleeves_test=S_te[down].corr(),
    )
    return row, blocks, lab


# ----------------------------------------------------------------------------
# Walk-forward folds
# ----------------------------------------------------------------------------
def run_folds(rets, lookback=504, horizon=252, min_test=60, **alloc_kw):
    rows, last = [], None
    for t in range(lookback, len(rets) - min_test + 1, horizon):
        train, test = rets.iloc[t - lookback:t], rets.iloc[t:t + horizon]
        row, blocks, lab = fold_report(train, test, **alloc_kw)
        row = {"test_start": rets.index[t].date(), "test_end": test.index[-1].date(), **row}
        rows.append(row)
        last = (blocks, lab, train.columns)
    return pd.DataFrame(rows).set_index("test_start"), last


def main():
    from signed_balance import load_returns

    rets = load_returns(start="2016-01-01", end="2026-01-01")
    folds, (blocks, lab, cols) = run_folds(rets)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    num = folds.drop(columns=["u", "beta_down_train", "beta_down_test", "sizes", "test_end"])
    print("=== clusters: out-of-sample (market-adjusted unless 'raw') ===")
    print(num.round(3).to_string())
    print("\nmeans over folds:\n", num.mean().round(3).to_string())

    print("\n=== allocation inputs per fold ===")
    print(folds[["test_end", "sizes", "u", "beta_down_train", "beta_down_test"]].to_string())

    print("\n=== latest fold: block mean correlations ===")
    for name, B in blocks.items():
        print(f"\n{name}\n", B.round(2).to_string())

    folds.to_csv("cluster_diagnostics_folds.csv")


if __name__ == "__main__":
    main()