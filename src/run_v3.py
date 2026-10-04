"""Parallel walk-forward experiment runner (v3)."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import decision_v3 as dv

def make_test_frame(PRED, F, fold, model, corr):
    """PRED: corrected predictions (order_id, fold, model, corr, p, u, u_ref); F: features with price/freight/late/day."""
    q = PRED[(PRED.fold == fold) & (PRED.model == model) & (PRED["corr"] == corr)]
    T = q.merge(F, on="order_id", how="left"); T.attrs["u_ref"] = float(q.u_ref.iat[0]); return T

def _one(T, cfg, truth, policies, rule, seed, with_oracle):
    D, G = dv.run_fold(T, cfg, truth, policies, rule, seed, with_oracle)
    return D, G

def run_config(PRED, F, folds, model, corr, cfg, truth=None, policies=dv.POLICIES, rule=None, seed=11, with_oracle=True, n_jobs=12):
    Ts = [make_test_frame(PRED, F, f, model, corr) for f in folds]
    res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_one)(T, cfg, truth, policies, rule, seed+i, with_oracle) for i, T in enumerate(Ts))
    D = pd.concat([r[0].assign(fold=f) for r, f in zip(res, folds)], ignore_index=True)
    G = pd.concat([r[1].assign(fold=f) for r, f in zip(res, folds)], ignore_index=True)
    return D, G
