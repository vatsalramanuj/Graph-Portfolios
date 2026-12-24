from cluster_portfolio import walk_forward, evaluate, stress_stats
from signed_balance import load_returns
import pandas as pd, numpy as np

rets = load_returns(start="2016-01-01", end="2026-01-01")
mk = rets.mean(axis=1)
pnl, weights, log = walk_forward(rets)

# worst months, strategy vs market
ms = pnl.groupby(pnl.index.to_period("M")).sum()
mm = mk.loc[pnl.index].groupby(pnl.index.to_period("M")).sum()
print(pd.DataFrame({"strategy": ms, "market": mm}).sort_values("strategy").head(8).round(3))

# dates of max drawdown and biggest turnover
eq = (1 + pnl).cumprod(); dd = eq / eq.cummax() - 1
print("max DD", dd.min().round(3), "at", dd.idxmin())
print(log.turnover.nlargest(3))

# is the short leg paying on crash days?
wd = weights.reindex(pnl.index, method="ffill")
r = rets.loc[pnl.index]
long_leg = (wd.clip(lower=0) * r).sum(axis=1)
short_leg = (wd.clip(upper=0) * r).sum(axis=1)
crash = mk.loc[pnl.index] <= mk.loc[pnl.index].quantile(0.05)
print("worst 5% days: long leg", long_leg[crash].mean().round(4), "short leg", short_leg[crash].mean().round(4))


e = evaluate(pnl, mk, "strategy")
print(pd.concat([e, evaluate(e.beta * mk.loc[pnl.index], mk, "EW x beta"),
                 evaluate(mk.loc[pnl.index], mk, "EW")], axis=1).round(3))

rows = []
for net, gross, cap in [(1, 3, 1.5), (0.75, 2.5, 1.25), (0.5, 2, 1.0), (0.5, 1.5, 1.0), (0.25, 1.5, 1.0)]:
    p, _, lg = walk_forward(rets, net=net, gross=gross, cap=cap)
    s = evaluate(p, mk, f"net{net}/gross{gross}")
    s["mean_beta_down"] = lg.beta_down.mean()
    s["EW_scaled_maxDD"] = evaluate(s.beta * mk.loc[p.index], mk).max_drawdown
    rows.append(s)
print(pd.DataFrame(rows).round(3).T)