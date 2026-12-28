"""
Signed-graph clustering of market-residual stock correlations.

Pipeline
  1. Download prices, residualise returns on the equal-weight market mode.
  2. Residual correlation matrix C (zero diagonal) = signed weighted graph.
  3. Two partitions that gave the best results:
       a) free-k : weighted correlation clustering (k emerges from the data)
       b) k=4    : signed spectral clustering, then greedy refinement on the
                   true objective (positive weight across + negative weight within)
  4. Edge statistics and sector validation (ARI / NMI / enrichment).
"""
import os
import time

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import hypergeom
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

TICKERS = """AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA BRK-B JPM LLY V XOM UNH MA COST HD PG JNJ ABBV
WMT NFLX BAC CRM ORCL CVX KO MRK AMD PEP TMO ADBE LIN WFC MCD CSCO ACN ABT DIS GE IBM TXN QCOM
INTU CAT VZ AMGN PM DHR ISRG NOW SPGI GS RTX NEE UNP PFE LOW HON AMAT T BKNG AXP MS BLK COP ELV
SYK PGR LMT TJX C DE MDT ADP CB VRTX BA GILD SBUX MDLZ ADI CI MO SO DUK CL EOG ITW NKE UPS
BMY MMM TGT FDX USB SCHW PLD AMT""".split()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_returns(tickers=TICKERS, start="2020-01-01", end="2026-01-01"):
    tickers = list(dict.fromkeys(tickers))          # de-duplicate, keep order
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    px = px.dropna(axis=1, thresh=int(0.95 * len(px))).dropna()
    return px.pct_change().dropna()


def residualize_on_market(rets, market=None):
    """r_i,t = alpha_i + beta_i * m_t + eps_i,t ; returns eps. Default m = equal-weight mean."""
    if market is None:
        market = rets.mean(axis=1)
    X = np.column_stack([np.ones(len(market)), market.loc[rets.index].to_numpy()])
    beta = np.linalg.solve(X.T @ X, X.T @ rets.to_numpy())
    return pd.DataFrame(rets.to_numpy() - X @ beta, index=rets.index, columns=rets.columns)


def residual_correlation(rets):
    C = residualize_on_market(rets).corr().to_numpy(copy=True)
    np.fill_diagonal(C, 0.0)
    return C


def fetch_sectors(symbols, cache="sectors.csv", pause=0.05):
    """Sector per ticker (cached to csv; 'Unknown' on failure)."""
    if cache and os.path.exists(cache):
        s = pd.read_csv(cache, index_col=0).iloc[:, 0]
        if set(symbols) <= set(s.index):
            return s.loc[symbols]
    out = {}
    for t in symbols:
        try:
            out[t] = yf.Ticker(t).info.get("sector") or "Unknown"
        except Exception:
            out[t] = "Unknown"
        time.sleep(pause)
    s = pd.Series(out, name="sector")
    if cache:
        s.to_csv(cache)
    return s


# ----------------------------------------------------------------------------
# (a) Free-k: weighted correlation clustering via local search
# ----------------------------------------------------------------------------
def disagreements(A, labels, weighted=True):
    """Positive weight across clusters + negative weight within (symmetric A)."""
    A = np.array(A, dtype=float)
    np.fill_diagonal(A, 0)
    labels = np.asarray(labels)
    same = labels[:, None] == labels[None, :]
    bad = ((A > 0) & ~same) | ((A < 0) & same)
    cost = np.abs(A[bad]).sum() if weighted else bad.sum()
    return cost / 2


def local_search(A, labels, max_iter=100, seed=0):
    """Each node joins the cluster with the largest summed weight, or a new singleton."""
    rng = np.random.default_rng(seed)
    A = np.array(A, dtype=float)
    np.fill_diagonal(A, 0)
    labels = np.array(labels)
    for _ in range(max_iter):
        changed = False
        for i in rng.permutation(len(A)):
            scores = {k: A[i, labels == k].sum() for k in np.unique(labels)}
            best = max(scores, key=scores.get)
            if scores[best] < 0:                       # a new singleton scores 0
                best, best_score = labels.max() + 1, 0.0
            else:
                best_score = scores[best]
            if best_score > scores[labels[i]] + 1e-12:
                labels[i] = best
                changed = True
        if not changed:
            break
    return labels


def find_labels(A, n_restarts=20, seed=0):
    """Best of singleton start + random starts. Returns (labels, cost)."""
    rng = np.random.default_rng(seed)
    n = len(A)
    starts = [np.arange(n)] + [rng.integers(0, max(2, n // 10), n) for _ in range(n_restarts)]
    best, best_cost = None, np.inf
    for s in starts:
        lab = local_search(A, s, seed=int(rng.integers(1 << 30)))
        cost = disagreements(A, lab)
        if cost < best_cost:
            best, best_cost = lab, cost
    return best, best_cost


def free_k_labels(C, alpha=1.0, n_seeds=5, n_restarts=20):
    """Best of several seeds. alpha > 1 penalises positive edges across clusters more."""
    Aab = np.where(C > 0, alpha * C, C)
    runs = [find_labels(Aab, n_restarts=n_restarts, seed=s) for s in range(n_seeds)]
    return min(runs, key=lambda r: r[1])[0]


# ----------------------------------------------------------------------------
# (b) Fixed k: signed spectral clustering + refinement on the true objective
# ----------------------------------------------------------------------------
def _spectral_embedding(A, k, tol=1e-12):
    """Row-normalised bottom-k eigenvectors of D^-1/2 (D_bar - A) D^-1/2, D_bar = sum |A|."""
    d_bar = np.abs(A).sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.where(d_bar > tol, d_bar, 1.0))
    M = (inv_sqrt[:, None] * (np.diag(d_bar) - A)) * inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(M)
    U = evecs[:, :k]
    norms = np.linalg.norm(U, axis=1)
    nz = norms > tol
    U[nz] /= norms[nz, None]
    return U


def _kmeans(X, k, max_iter=300, seed=0, tol=1e-9):
    n = len(X)
    rng = np.random.default_rng(seed)
    centers = X[rng.choice(n, size=k, replace=False)].copy()
    prev = None
    for _ in range(max_iter):
        labels = np.argmin(((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
        for c in range(k):
            m = labels == c
            centers[c] = X[m].mean(axis=0) if m.any() else X[rng.integers(0, n)]
        inertia = float(((X - centers[labels]) ** 2).sum())
        if prev is not None and abs(prev - inertia) <= tol:
            break
        prev = inertia
    return labels


def signed_ncut(A, labels):
    """sum_c (cut_pos(C, ~C) + assoc_neg(C, C)) / vol_bar(C); smaller is better."""
    Ap, An = np.where(A > 0, A, 0.0), np.where(A < 0, -A, 0.0)
    d_bar = Ap.sum(1) + An.sum(1)
    total = 0.0
    for c in np.unique(labels):
        inn = labels == c
        vol = d_bar[inn].sum()
        if vol <= 0:
            return np.inf
        total += (Ap[np.ix_(inn, ~inn)].sum() + An[np.ix_(inn, inn)].sum()) / vol
    return float(total)


def spectral_kway(A, k, min_cluster_size=3, n_init=80, seed=42):
    """Spectral embedding + k-means restarts; keep the lowest signed normalised cut."""
    A = np.asarray(A, dtype=float)
    X = _spectral_embedding(A, k)
    rng = np.random.default_rng(seed)
    best, best_val = None, np.inf
    for _ in range(n_init):
        lab = _kmeans(X, k, seed=int(rng.integers(0, 2**31 - 1)))
        if np.bincount(lab, minlength=k).min() < min_cluster_size:
            continue
        val = signed_ncut(A, lab)
        if val < best_val:
            best, best_val = lab, val
    if best is None:
        raise RuntimeError("No feasible clustering; reduce min_cluster_size or raise n_init.")
    return best


def make_objective(A, alpha=1.0, beta=1.0, normalized=False, tol=1e-12):
    """normalized=False: alpha*W+_across + beta*W-_within (comparable across k)."""
    A = np.array(A, float)
    np.fill_diagonal(A, 0)
    Ap, An = np.where(A > tol, A, 0.0), np.where(A < -tol, -A, 0.0)
    dbar = alpha * Ap.sum(1) + beta * An.sum(1)

    def f(labels):
        _, lab = np.unique(labels, return_inverse=True)
        Z = np.eye(lab.max() + 1)[lab]
        P, N = Z.T @ Ap @ Z, Z.T @ An @ Z
        num = alpha * (P.sum(1) - np.diag(P)) + beta * np.diag(N)
        if not normalized:
            return num.sum() / 2
        return float((num / (Z.T @ dbar)).sum())
    return f


def refine_labels(f, labels, min_size=3, max_sweeps=20, seed=0):
    """Greedy node moves between existing clusters on the true objective f."""
    rng = np.random.default_rng(seed)
    labels = np.array(labels).copy()
    ks = np.unique(labels)
    best = f(labels)
    for _ in range(max_sweeps):
        improved = False
        for i in rng.permutation(len(labels)):
            cur = labels[i]
            if (labels == cur).sum() <= min_size:
                continue
            for k in ks:
                if k == cur:
                    continue
                labels[i] = k
                val = f(labels)
                if val < best - 1e-12:
                    best, cur, improved = val, k, True
                else:
                    labels[i] = cur
        if not improved:
            break
    return labels


def refined_kway(C, k=4, min_cluster_size=3, n_init=80, seed=42):
    f = make_objective(C, alpha=1.0, normalized=False)
    lab0 = spectral_kway(C, k, min_cluster_size, n_init, seed)
    return refine_labels(f, lab0, min_size=min_cluster_size), lab0


def balance_summary(A, labels, tol=1e-12):
    """
    Counts and weights of satisfied / frustrated edges, the best trivial partition
    (one cluster or all singletons), and balance ratios.
      satisfied  = positive within a cluster, negative across clusters
      frustrated = negative within, positive across
    Returns (table: DataFrame, ratios: dict).
    """
    A = np.asarray(A, dtype=float)
    labels = np.asarray(labels)
    iu, ju = np.triu_indices(len(A), 1)
    w = A[iu, ju]
    keep = np.abs(w) > tol
    w = w[keep]
    a = np.abs(w)
    same = (labels[iu] == labels[ju])[keep]
    frus = ((w > 0) & ~same) | ((w < 0) & same)

    n_tot, W_tot = len(w), float(a.sum())
    n_f, W_f = int(frus.sum()), float(a[frus].sum())
    n_triv = int(min((w > 0).sum(), (w < 0).sum()))
    W_triv = float(min(w[w > 0].sum(), -w[w < 0].sum()))

    table = pd.DataFrame(
        {"count": [n_tot, n_tot - n_f, n_f, n_triv],
         "weight": [W_tot, W_tot - W_f, W_f, W_triv]},
        index=["total edges", "satisfied", "frustrated", "best trivial (frustrated)"])
    ratios = {
        "satisfied share, count": (n_tot - n_f) / n_tot,
        "satisfied share, weight": (W_tot - W_f) / W_tot,
        "frustrated / trivial, count": n_f / n_triv,
        "frustrated / trivial, weight": W_f / W_triv,
    }
    return table, ratios


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def edge_stats(A, labels, tol=1e-12, verbose=True):
    """Positive/negative edge counts and weights within / across clusters."""
    A = np.asarray(A, dtype=float)
    labels = np.asarray(labels)
    iu, ju = np.triu_indices(len(A), 1)
    w = A[iu, ju]
    li, lj = labels[iu], labels[ju]
    same = li == lj
    pos, neg = w > tol, w < -tol

    s = {
        "pos_within": int((pos & same).sum()),      # satisfied
        "neg_across": int((neg & ~same).sum()),     # satisfied
        "pos_across": int((pos & ~same).sum()),     # frustrated
        "neg_within": int((neg & same).sum()),      # frustrated
        "w_pos_within": float(w[pos & same].sum()),
        "w_neg_across": float(-w[neg & ~same].sum()),
        "w_pos_across": float(w[pos & ~same].sum()),
        "w_neg_within": float(-w[neg & same].sum()),
    }
    s["n_edges"] = int((pos | neg).sum())
    s["frustrated"] = s["pos_across"] + s["neg_within"]
    s["frustrated_frac"] = s["frustrated"] / s["n_edges"] if s["n_edges"] else 0.0
    s["frustrated_weight"] = s["w_pos_across"] + s["w_neg_within"]

    rows = []
    for c in np.unique(labels):
        a, b = li == c, lj == c
        within, out = a & b, a ^ b
        rows.append({"cluster": c, "size": int((labels == c).sum()),
                     "pos_within": int((pos & within).sum()), "neg_within": int((neg & within).sum()),
                     "pos_to_other": int((pos & out).sum()), "neg_to_other": int((neg & out).sum())})
    per_cluster = pd.DataFrame(rows).set_index("cluster")

    if verbose:
        print(f"edges: {s['n_edges']}  (+ {int(pos.sum())}, - {int(neg.sum())})")
        print(f"within : +{s['pos_within']:5d}  -{s['neg_within']:5d}   (- within = frustrated)")
        print(f"across : +{s['pos_across']:5d}  -{s['neg_across']:5d}   (+ across = frustrated)")
        print(f"frustrated: {s['frustrated']} ({s['frustrated_frac']:.3f}), weight {s['frustrated_weight']:.1f}")
        print(per_cluster.to_string())
    return s, per_cluster


def sector_report(labels, sec, title="", min_size=3):
    """Cluster x sector table, hypergeometric enrichment (Bonferroni), ARI/NMI vs sectors."""
    labels = np.asarray(labels)
    df = pd.DataFrame({"cluster": labels, "sector": sec.values}, index=sec.index)
    ct = pd.crosstab(df["cluster"], df["sector"])
    print(f"\n=== {title} ===")
    print(ct.to_string())

    for c, g in df.groupby("cluster"):
        print(f"\nCluster {c} (n={len(g)})")
        for s, m in g.groupby("sector"):
            print(f"  [{s}] {', '.join(sorted(m.index))}")

    N, rows = len(df), []
    for c in ct.index:
        n = ct.loc[c].sum()
        for s in ct.columns:
            x, K = ct.loc[c, s], ct[s].sum()
            if x == 0 or n < min_size:
                continue
            rows.append((c, s, x, n, K, x / n, hypergeom.sf(x - 1, N, K, n)))
    enr = pd.DataFrame(rows, columns=["cluster", "sector", "x", "cluster_n", "sector_n",
                                      "frac_of_cluster", "p"])
    enr["p_bonf"] = (enr["p"] * len(enr)).clip(upper=1)
    print("\nTop enrichments:")
    print(enr.sort_values("p").head(10).round(4).to_string(index=False))
    print(f"\nARI={adjusted_rand_score(df['sector'], df['cluster']):.3f}  "
          f"NMI={normalized_mutual_info_score(df['sector'], df['cluster']):.3f}")
    return ct, enr


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    rets = load_returns()
    symbols = rets.columns.tolist()
    C = residual_correlation(rets)
    sec = fetch_sectors(symbols)

    f = make_objective(C, alpha=1.0, normalized=False)

    lab_free = free_k_labels(C, alpha=1.0)
    lab_ref, lab_spec = refined_kway(C, k=4)

    print(f"frustrated weight  spectral k=4: {f(lab_spec):.2f}   "
          f"refined k=4: {f(lab_ref):.2f}   free-k: {f(lab_free):.2f}")
    print("ARI refined vs free-k:", round(adjusted_rand_score(lab_ref, lab_free), 3))

    for name, lab in [("free-k a=1", lab_free), ("refined k=4", lab_ref)]:
        print(f"\n--- {name} ---")
        edge_stats(C, lab)
        sector_report(lab, sec, name)

    out = pd.DataFrame({"sector": sec, "free_k": lab_free, "refined_k4": lab_ref}, index=symbols)
    out.to_csv("cluster_labels.csv")
    return out


if __name__ == "__main__":
    main()