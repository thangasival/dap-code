"""Step 7: never-delivered orders labelled late (refit on confirmatory folds) and the slack-extrapolation check."""
import os, sys, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import w, r, CONF_FOLDS, N_JOBS
import predictive_v3 as pv, decision_v3 as dv, run_v3 as rv

SELC = json.load(open(r("v3_selected.json"))); CFG = {**dv.BASE, "reserve_share": SELC["reserve_share"]}

# ---- undelivered-as-late sensitivity
Fu = pv.prep(pd.read_parquet(w("features_v3_undelivered.parquet"))); rows = []
for T in [pd.Timestamp(x) for x in CONF_FOLDS]:
    S, meta = pv.fit_fold(Fu, T); S = S[(S.model == "rf") & (S.role == "test")]
    rows.append(pd.DataFrame(dict(order_id=S.order_id.values, fold=str(T.date()), model="rf", corr="none", p=S.p.values, u=S.u.values, u_ref=meta["models"]["rf"]["u_ref"])))
PRu = pd.concat(rows, ignore_index=True)
D, _ = rv.run_config(PRu, Fu[["order_id", "late", "price", "freight", "day"]], CONF_FOLDS, "rf", "none", CFG,
                     policies=["Cost threshold (no review)", "Probability-margin review (|p-0.5|)", "Exposure review (E)", "Risk x exposure review (pE)", "DAP (proposed)"],
                     with_oracle=False, n_jobs=N_JOBS)
dv.compare(D, idx=dv.block_bootstrap_idx(D.day.nunique(), 1000, 7, 0)).to_csv(r("v3_undelivered_sensitivity.csv"), index=False)

# ---- extrapolation check: share of test orders beyond training slack range; monotone-constrained LightGBM
F = pv.prep(pd.read_parquet(w("features_v3.parquet"))); PRED = pd.read_parquet(w("v3_pred.parquet"))
mono = [0]*len(pv.NUM); mono[pv.NUM.index("d_slack_at_handoff")] = -1; EXT = []
for fo in CONF_FOLDS:
    W = pv.fold_windows(fo); T = pd.Timestamp(fo)
    tr = F[(F.t_dec >= W["train"][0]) & (F.t_dec < W["train"][1]) & (F.t_known <= T)]; te = F[(F.t_dec >= W["test"][0]) & (F.t_dec < W["test"][1])]
    q99 = tr.d_slack_at_handoff.quantile(.99); cats = {c: tr[c].astype("category").cat.categories for c in pv.CAT}
    def X(df):
        Z = df[pv.NUM+pv.CAT].copy()
        for c in pv.CAT: Z[c] = pd.Categorical(Z[c], categories=cats[c])
        return Z
    m1 = lgb.LGBMClassifier(**pv.LGB_PARAMS, random_state=7).fit(X(tr), tr.late)
    m2 = lgb.LGBMClassifier(**pv.LGB_PARAMS, random_state=7, monotone_constraints=mono+[0]*len(pv.CAT)).fit(X(tr), tr.late)
    rfp = PRED[(PRED.fold == fo) & (PRED.model == "rf") & (PRED["corr"] == "none")].set_index("order_id").p; beyond = te[te.d_slack_at_handoff > q99]
    p1, p2 = m1.predict_proba(X(te))[:, 1], m2.predict_proba(X(te))[:, 1]
    EXT.append(dict(fold=fo, slack_q99_train=q99, share_beyond=(te.d_slack_at_handoff > q99).mean(), late_beyond=beyond.late.mean() if len(beyond) else np.nan,
                    rf_p_beyond=rfp.reindex(beyond.order_id).mean() if len(beyond) else np.nan, auc_gbm=roc_auc_score(te.late, p1), auc_mono=roc_auc_score(te.late, p2),
                    raw_mean_gbm=p1.mean(), raw_mean_mono=p2.mean(), rate=te.late.mean()))
pd.DataFrame(EXT).to_csv(r("v3_extrapolation_check.csv"), index=False); print(pd.DataFrame(EXT).round(3).to_string())
