"""
Hierarchical signed-graph clustering with nested factor removal.

At every node S of the tree:
  1. m_S  = mean of the (already residualised) returns of the stocks in S
  2. E'   = residuals of each stock in S on [1, m_S]          (removes the S-mode)
  3. C'   = correlation matrix of E' (zero diagonal)           (signed graph)
  4. split S by free-k correlation clustering on C'
  5. keep the split only if its gain beats a null in which S has NO sub-structure
  6. recurse into each child with E' (so modes are removed cumulatively)

By Frisch-Waugh-Lovell, the residuals at depth d equal the residuals of the raw
returns on [1, m, m_S1, m_S2, ...] jointly (market + every ancestor cluster mode).

The root node is the whole universe, so its residuals are exactly the usual
market-adjusted ones and its split reproduces the flat free-k result.

Needs signed_balance.py in the same folder.
"""
import numpy as np
import pandas as pd

from signed_balance import (
    residualize_on_market, find_labels, disagreements, make_objective,
    sector_report, edge_stats,
)


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def level_residuals(E):
    """Remove the cluster's own mode: regress each column on [1, row-mean of E]."""
    return residualize_on_market(E, market=E.mean(axis=1))


def corr0(E):
    C = E.corr().to_numpy(copy=True)
    np.fill_diagonal(C, 0.0)
    return C


def absorb_small(C, labels, min_size):
    """Dissolve clusters smaller than min_size into the cluster they are most attached to."""
    labels = np.array(labels).copy()
    while True:
        ks, cnt = np.unique(labels, return_counts=True)
        small = cnt < min_size
        if small.all():                      # nothing big enough: treat as 'no split'
            return np.zeros_like(labels)
        if not small.any():
            return labels
        k = ks[small][cnt[small].argmin()]
        others = ks[ks != k]
        for i in np.where(labels == k)[0]:
            labels[i] = max(others, key=lambda x: C[i, labels == x].sum())


def split_gain(C, labels):
    """J(one cluster) - J(labels) in correlation units (>= 0 when the split helps)."""
    j_single = np.triu(np.where(C < 0, -C, 0.0), 1).sum()
    return float(j_single - disagreements(C, labels))


def cluster_once(E, alpha, min_size, n_restarts, seed):
    """Level residuals -> correlation -> free-k labels (fragments absorbed)."""
    E2 = level_residuals(E)
    C = corr0(E2)
    lab, _ = find_labels(np.where(C > 0, alpha * C, C), n_restarts=n_restarts, seed=seed)
    return E2, C, absorb_small(C, lab, min_size)


def null_gains(E, alpha, min_size, B, n_restarts, rng):
    """
    Gain distribution when S has a single common mode and independent noise.

    Fit r_i = a_i + b_i m_S + e_i on E, simulate e_i ~ N(0, s_i^2) independently,
    then apply the SAME pipeline (own-mean removal, correlation, free-k search).
    This reproduces the zero-sum artefact (mean off-diagonal corr = -1/(n_S-1))
    and the selection effect of searching for the best split.
    """
    Y = E.to_numpy()
    m = Y.mean(axis=1)
    X = np.column_stack([np.ones(len(m)), m])
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    fit = X @ coef
    sd = (Y - fit).std(axis=0, ddof=2)

    gains = np.empty(B)
    for b in range(B):
        Z = pd.DataFrame(fit + rng.normal(size=Y.shape) * sd, index=E.index, columns=E.columns)
        _, C, lab = cluster_once(Z, alpha, min_size, n_restarts, int(rng.integers(1 << 30)))
        gains[b] = split_gain(C, lab)
    return gains


# ----------------------------------------------------------------------------
# Recursive tree
# ----------------------------------------------------------------------------
def build_tree(
    E,
    max_depth=3,
    min_size=6,
    alpha=1.0,
    n_restarts=10,
    B=50,
    p_thresh=0.05,
    root_labels=None,
    test_root=False,
    seed=0,
):
    """
    E : DataFrame (T x n) of raw returns.
    root_labels : optional labels for the first split (e.g. refined k=3); otherwise free-k.
    Returns (leaf_paths: pd.Series stock -> path, log: DataFrame, one row per tree node).
    """
    rng = np.random.default_rng(seed)
    leaves, log = {}, []

    def rec(Ecur, path, depth):
        cols = list(Ecur.columns)
        n = len(cols)
        node = dict(path=path, depth=depth, n=n, k=np.nan, gain=np.nan,
                    null_mean=np.nan, null_q95=np.nan, p=np.nan, split=False, reason="")

        def leaf(reason):
            node["reason"] = reason
            log.append(node)
            for c in cols:
                leaves[c] = path

        if depth >= max_depth:
            return leaf("max depth")
        if n < 2 * min_size:
            return leaf("too small")

        is_root = depth == 0
        if is_root and root_labels is not None:
            E2 = level_residuals(Ecur)
            C = corr0(E2)
            lab = np.asarray(root_labels)
        else:
            E2, C, lab = cluster_once(Ecur, alpha, min_size, n_restarts,
                                      int(rng.integers(1 << 30)))
        ks = np.unique(lab)
        node["k"] = len(ks)
        if len(ks) < 2:
            return leaf("no split found")

        node["gain"] = split_gain(C, lab)
        if is_root and not test_root:
            accept = True
        else:
            null = null_gains(Ecur, alpha, min_size, B, max(3, n_restarts // 2), rng)
            node["null_mean"], node["null_q95"] = float(null.mean()), float(np.quantile(null, 0.95))
            node["p"] = float((1 + (null >= node["gain"]).sum()) / (B + 1))
            accept = node["p"] <= p_thresh
        if not accept:
            return leaf("split not significant")

        node["split"] = True
        log.append(node)
        # children ordered by size, labelled 0,1,2,... within this parent
        order = sorted(ks, key=lambda k: -(lab == k).sum())
        for new_id, k in enumerate(order):
            members = [c for c, l in zip(cols, lab) if l == k]
            rec(E2[members], f"{path}.{new_id}", depth + 1)

    rec(E, "0", 0)
    leaf_paths = pd.Series(leaves).reindex(E.columns)
    return leaf_paths, pd.DataFrame(log).sort_values("path").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def level_labels(leaf_paths, level):
    """Truncate each path to the given depth (level 1 = first split)."""
    return leaf_paths.map(lambda p: ".".join(p.split(".")[: level + 1]))


def print_tree(leaf_paths, sec, top=3):
    """Leaves with size and the most common sectors."""
    print("\n=== Leaves ===")
    for path, members in leaf_paths.groupby(leaf_paths):
        stocks = list(members.index)
        counts = sec.loc[stocks].value_counts().head(top)
        desc = ", ".join(f"{s} {c}" for s, c in counts.items())
        print(f"{path:10s} n={len(stocks):3d}  {desc}")
        print(f"           {', '.join(sorted(stocks))}")


def level1_between_within(E, leaf_paths, level):
    """Mean level-1 (market-only) correlation within and between the groups at `level`."""
    C = corr0(residualize_on_market(E))
    lab = pd.factorize(level_labels(leaf_paths, level))[0]
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(lab), dtype=bool)
    return float(C[same & off].mean()), float(C[~same].mean())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    from signed_balance import load_returns, fetch_sectors

    rets = load_returns()
    sec = fetch_sectors(rets.columns.tolist())

    leaf_paths, log = build_tree(rets, max_depth=3, min_size=6, B=50, seed=0)
    print(log.round(3).to_string(index=False))
    print_tree(leaf_paths, sec)

    for lvl in (1, 2, 3):
        lab = level_labels(leaf_paths, lvl)
        if lab.nunique() > 1:
            sector_report(lab.values, sec, f"depth {lvl}")
            w, b = level1_between_within(rets, leaf_paths, lvl)
            print(f"depth {lvl}: mean level-1 corr within groups {w:.3f}, between groups {b:.3f}")

    leaf_paths.to_frame("leaf").assign(sector=sec).to_csv("hierarchical_labels.csv")
    return leaf_paths, log


if __name__ == "__main__":
    main()