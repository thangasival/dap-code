"""Step 1: leakage-safe features, full-sample leakage audit, descriptive series for Figure 2."""
import os, sys, json, glob, zipfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from common import DATA, w, r
import build_features as bf

# accept either extracted CSVs in data/olist/ or the Kaggle archive data/archive.zip
if not glob.glob(os.path.join(DATA, "olist_orders_dataset.csv")):
    z = os.path.join(os.path.dirname(DATA), "archive.zip")
    assert os.path.exists(z), f"Place the Kaggle Olist CSVs in {DATA} or the archive at {z}"
    os.makedirs(DATA, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.endswith(".csv"): open(os.path.join(DATA, os.path.basename(n)), "wb").write(zf.read(n))

def audit(D):
    out = {}
    for key, col in [("seller_id", "seller_past_n"), ("route", "route_past_n"), ("customer_state", "cstate_past_n")]:
        bad = 0
        for _, g in D.groupby(key):
            tk = np.sort(g.t_out.values); n = np.searchsorted(tk, g.t_dec.values, side="left"); bad += int((n != g[col].values).sum())
        out[f"history_mismatch_{key}"] = bad
    out["approval_after_handoff_orders"] = int(D.ts_anomaly.sum())
    out["approval_features_left_nonmissing"] = int(D.loc[D.ts_anomaly == 1, "h_approve_to_carrier"].notna().sum())
    out["purchase_after_handoff"] = int((D.order_purchase_timestamp > D.t_dec).sum())
    out["outcome_known_before_handoff"] = int((D.t_out < D.t_dec).sum())
    return out

def window(D): return D[(D.pm >= "2017-01") & (D.pm <= "2018-08")].reset_index(drop=True)

full = bf.build(); A = audit(full)
D = window(full); Du = window(bf.build(include_undelivered=True))
A.update(n_orders=len(D), late_rate=float(D.late.mean()), n_undelivered_added=int(Du.undelivered.sum()))
json.dump(A, open(r("leakage_audit.json"), "w"), indent=1); print(A)
D.to_parquet(w("features_v3.parquet")); Du.to_parquet(w("features_v3_undelivered.parquet"))
hm = D.t_dec.dt.to_period("M").astype(str)
D.assign(hm=hm).groupby("hm").agg(lead_med=("d_promised_lead", "median"), slack_med=("d_slack_at_handoff", "median"),
                                  late=("late", "mean"), n=("late", "size")).reset_index().to_csv(r("v3_promised_lead_by_month.csv"), index=False)
D.assign(wk=D.t_dec.dt.to_period("W").dt.start_time).groupby("wk").agg(n=("late", "size"), late=("late", "mean")).reset_index().to_csv(r("v3_weekly_late.csv"), index=False)
