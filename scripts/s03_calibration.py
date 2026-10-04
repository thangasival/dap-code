"""Step 3: deployable level corrections, non-deployable in-sample recalibration (diagnostic) and
predictive metrics by fold and pooled (Table 3, Figure 3)."""
import os, sys, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from common import w, r, DEV_FOLDS, CONF_FOLDS
import predictive_v3 as pv

SC = pd.read_parquet(w("v3_scored.parquet")); meta = {m["fold"]: m for m in json.load(open(w("v3_fold_meta.json")))}
F = pv.prep(pd.read_parquet(w("features_v3.parquet")))
rows = []
for (fo, m), S in SC.groupby(["fold", "model"]):
    te = S[S.role == "test"]
    for corr in ["none", "riu", "em"]:
        p = pv.level_correct(S, corr, prior=meta[fo]["models"][m]["base_rate_val"])
        rows.append(pd.DataFrame(dict(order_id=te.order_id.values, fold=fo, model=m, corr=corr, p=p.loc[te.index].values,
                                      u=te.u.values, u_ref=meta[fo]["models"][m]["u_ref"])))
PRED = pd.concat(rows, ignore_index=True)
# non-deployable diagnostic: monthly isotonic recalibration of the random forest on the test outcomes themselves
ins = []
for fo in CONF_FOLDS:
    q = PRED[(PRED.fold == fo) & (PRED.model == "rf") & (PRED["corr"] == "none")].merge(F[["order_id", "late"]], on="order_id")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1-1e-4).fit(q.p, q.late)
    ins.append(q.assign(p=iso.predict(q.p), corr="insample").drop(columns="late"))
PRED = pd.concat([PRED, pd.concat(ins)], ignore_index=True); PRED.to_parquet(w("v3_pred.parquet"))

def cal_slope(y, p): return LogisticRegression(C=1e6).fit(pv.logit(p).reshape(-1, 1), y).coef_[0, 0]
def ece(y, p, b=15):
    q = pd.qcut(pd.Series(p).rank(method="first"), b, labels=False)
    g = pd.DataFrame(dict(y=y, p=p, q=q)).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((abs(g.y-g.p)*g.n).sum()/g.n.sum())
def metrics(y, p): return dict(n=len(y), rate=y.mean(), mean_p=p.mean(), citl=p.mean()-y.mean(), slope=cal_slope(y, p), auroc=roc_auc_score(y, p),
                               auprc=average_precision_score(y, p), brier=np.mean((p-y)**2), ece=ece(y, p))
PP = PRED[PRED["corr"] != "insample"].merge(F[["order_id", "late"]], on="order_id")
pd.DataFrame([dict(fold=fo, model=m, corr=c, **metrics(g.late.values, g.p.values)) for (fo, m, c), g in PP.groupby(["fold", "model", "corr"])]).to_csv(r("v3_pred_metrics_by_fold.csv"), index=False)
PP["conf"] = ~PP.fold.isin(DEV_FOLDS)
pd.DataFrame([dict(conf=cf, model=m, corr=c, **metrics(g.late.values, g.p.values)) for (cf, m, c), g in PP.groupby(["conf", "model", "corr"])]).to_csv(r("v3_pred_metrics_pooled.csv"), index=False)
print("predictions:", len(PRED))
