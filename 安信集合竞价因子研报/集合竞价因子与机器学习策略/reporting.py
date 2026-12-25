import numpy as np
import pandas as pd
from config import DAYS, COST

KEYS = ["model", "top", "mode"]


def metrics(group):
    r = group.net
    nav = np.r_[1., 1 + r.cumsum().values]
    peak = np.maximum.accumulate(nav)
    return pd.Series(dict(days=len(r), annual=r.mean()*DAYS, total=r.sum(),
                          sharpe=r.mean()/r.std()*np.sqrt(DAYS) if r.std()>0 else np.nan,
                          drawdown=(1-nav/peak).max(), win=(r>0).mean(), used=group.used.mean()))


def tables(daily):
    summary = daily.groupby(KEYS).apply(metrics, include_groups=False).reset_index()
    monthly = daily.groupby(KEYS+[daily.date.dt.strftime("%Y-%m").rename("month")]).net.sum()
    return summary, monthly.reset_index()


def event_table(scored):
    rows = []
    for key in ("p", "ev", "joint"):
        eligible = scored if key != "joint" else scored[(scored.p >= .5) & (scored.ev > COST)]
        # All eligible events are compared retrospectively, not intraday orders.
        col = "ev" if key == "joint" else key
        picks = eligible.sort_values([col, "symbol"], ascending=[False, True]).groupby("date").head(3)
        rows.append((key, len(picks), picks.sealed.mean(), (picks.premium.mean()-COST)*1e4))
    return pd.DataFrame(rows, columns=["rule", "count", "seal_rate", "net_bp"])
