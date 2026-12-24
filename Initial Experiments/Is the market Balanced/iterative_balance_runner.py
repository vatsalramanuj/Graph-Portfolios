import pandas as pd
from signed_balance import load_returns, fetch_sectors, sector_report
from hierarchical_balance import build_tree, print_tree, level_labels, level1_between_within

rets = load_returns()                                   # same tickers, 2020-2026, same cleaning
sec = fetch_sectors(rets.columns.tolist())

leaf, log = build_tree(rets, max_depth=3, min_size=6, B=50, seed=0)
print(log.round(3).to_string(index=False))
print_tree(leaf, sec)
sector_report(level_labels(leaf, 2).values, sec, "depth 2")
print(level1_between_within(rets, leaf, 2))

import numpy as np, pandas as pd
from signed_balance import residualize_on_market

C1 = residualize_on_market(rets).corr().to_numpy(copy=True)
np.fill_diagonal(C1, np.nan)

leafs = pd.factorize(level_labels(leaf, 2))[0]      # integer codes, plain numpy
par   = pd.factorize(level_labels(leaf, 1))[0]
same = leafs[:, None] == leafs[None, :]
sib  = (par[:, None] == par[None, :]) & ~same
cous = par[:, None] != par[None, :]
print("within leaf", np.nanmean(C1[same]), " siblings", np.nanmean(C1[sib]), " cousins", np.nanmean(C1[cous]))

from sklearn.metrics import adjusted_mutual_info_score as ami

def random_refinement_ami(leaf, sec, n_rep=500, seed=0):
    rng = np.random.default_rng(seed)
    p1 = pd.factorize(level_labels(leaf, 1))[0]
    l2 = pd.factorize(level_labels(leaf, 2))[0]
    s  = sec.to_numpy()
    out = np.empty(n_rep)
    for r in range(n_rep):
        lab = l2.copy()
        for g in np.unique(p1):
            idx = np.where(p1 == g)[0]
            lab[idx] = rng.permutation(l2[idx])        # same parents, same leaf sizes
        out[r] = ami(s, lab)
    return out

null = random_refinement_ami(leaf, sec)
real = ami(sec.to_numpy(), pd.factorize(level_labels(leaf, 2))[0])
print(f"real AMI {real:.3f}  vs shuffled-within-parent {null.mean():.3f} +/- {null.std():.3f}")