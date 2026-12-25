"""Fit only on past labels. Features are explicitly allowlisted."""
import numpy as np
from lightgbm import LGBMRanker, LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor
from xgboost import XGBRegressor, XGBClassifier
from config import FEATURES, SEED

ARGS = dict(n_estimators=45, learning_rate=.06, max_depth=4, n_jobs=1, random_state=SEED)
LGB = dict(**ARGS, num_leaves=12, verbosity=-1)


def fit_scores(train, test):
    train = train.sort_values(["date", "symbol"])
    x, y, out = train[FEATURES], train.target, test[FEATURES]
    models = {
        "LightGBM": LGBMRegressor(**LGB),
        "CatBoost": CatBoostRegressor(iterations=45, depth=4, learning_rate=.06,
                                     random_seed=SEED, thread_count=1, verbose=False,
                                     allow_writing_files=False),
        "XGB_reg": XGBRegressor(**ARGS)
    }
    result = {name: model.fit(x, y).predict(out) for name, model in models.items()}
    clf = XGBClassifier(**ARGS).fit(x, (y > 0).astype(int))
    result["XGB_cls"] = clf.predict_proba(out)[:, 1]
    groups = train.groupby("date", sort=False)
    grade = np.ceil(groups.target.rank(pct=True) * 6).astype(int) - 1
    ranker = LGBMRanker(**LGB, objective="lambdarank")
    result["Ranker"] = ranker.fit(x, grade, group=groups.size().tolist()).predict(out)
    result["F01_reverse"] = -test.F01.to_numpy()
    return result


def event_scores(events, start, end, cutoff):
    learn = events[events.exit_date < cutoff]
    test = events[(events.date >= start) & (events.exit_date < end)].copy()
    if learn.sealed.nunique() != 2 or test.empty:
        raise ValueError("Event training needs both classes and a nonempty test window")
    seal = LGBMClassifier(**LGB).fit(learn[FEATURES], learn.sealed)
    conditional = FEATURES + ["sealed"]
    reg = LGBMRegressor(**LGB).fit(learn[conditional], learn.premium)
    test["p"] = seal.predict_proba(test[FEATURES])[:, 1]
    for state in (0, 1):
        test[f"mu{state}"] = reg.predict(test[FEATURES].assign(sealed=state))
    test["ev"] = test.p * test.mu1 + (1-test.p) * test.mu0
    return test
