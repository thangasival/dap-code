"""Step 6: planner-simulator mismatch, review cost x reviewer accuracy grid, exposure composition,
4 x 4 budget grid (Table 5), risk constraint, and the calibration dose-response (Figure 4c)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from common import w, r, CONF_FOLDS, N_JOBS
import predictive_v3 as pv, decision_v3 as dv, run_v3 as rv
from s04_dev_selection import frames

PRED, Fk = frames(); SELC = json.load(open(r("v3_selected.json")))
CFG = {**dv.BASE, "reserve_share": SELC["reserve_share"]}; M0, C0 = SELC["model"], SELC["corr"]
def summ(D): return dv.compare(D, idx=dv.block_bootstrap_idx(D.day.nunique(), 1000, 7, 0)).set_index("policy")
POL_R = ["Cost threshold (no review)", "Probability-margin review (|p-0.5|)", "Exposure review (E)", "Order-value review (price)", "Risk x exposure review (pE)",
         "Value-of-review sequential (VoR)", "Decoupled DAP, reviewer-first execution", "DAP (proposed)"]
ROB = []
def rec(tag, D, extra):
    C = summ(D)
    for p in C.index:
        ROB.append(dict(tag=tag, **extra, policy=p, rel=C.loc[p, "rel_to_ref_pct"], lo=C.loc[p, "ci_lo"], hi=C.loc[p, "ci_hi"], pb=C.loc[p, "p_boot"],
                        red=C.loc[p, "loss_reduction_vs_no_action_pct"]))
def go(cfg, **kw): return rv.run_config(PRED, Fk, CONF_FOLDS, M0, C0, cfg, with_oracle=False, n_jobs=N_JOBS, **kw)

mism = {"q_true_0.75": dict(qbar_pos=0.75, qbar_neg=0.75), "q_true_0.65": dict(qbar_pos=0.65, qbar_neg=0.65), "kappa_true_-0.05": dict(kappa=-0.05),
        "delta_het": dict(delta_het=True), "anchored_w0.5": dict(anchor_w=0.5), "cH_true_6": dict(cH=6.0),
        "combined": dict(qbar_pos=0.75, qbar_neg=0.75, kappa=-0.05, delta_het=True, anchor_w=0.5)}
for k, tr in mism.items(): rec("mismatch", go(CFG, truth=tr, policies=POL_R)[0], dict(setting=k))
for cH in [1.0, 3.0, 6.0, 12.0]:
    for q in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        rec("cH_q", go({**CFG, "cH": cH, "qbar_pos": q, "qbar_neg": q}, policies=["Cost threshold (no review)", "Risk x exposure review (pE)", "DAP (proposed)"])[0], dict(cH=cH, q=q))
for ep in [0.0, 0.3]:
    for ef in [0.0, 40.0]: rec("exposure", go({**CFG, "e_price": ep, "e_fixed": ef}, policies=POL_R)[0], dict(e_price=ep, e_fixed=ef))
GRID = []
for bH in [0.01, 0.02, 0.05, 0.10]:
    for bI in [0.01, 0.02, 0.05, 0.10]:
        D, G = go({**CFG, "bH": bH, "bI": bI}); rec("grid", D, dict(bH=bH, bI=bI)); GRID.append(G.assign(bH=bH, bI=bI))
GD = pd.concat(GRID); GD.to_parquet(w("v3_grid_diag.parquet"))
for eps in [0.08, 0.06]:
    D, G = go({**CFG, "eps": eps}, policies=["DAP (proposed)", "Risk x exposure review (pE)"]); dd = D[D.policy == "DAP (proposed)"]
    rec("eps", D, dict(eps=eps, realised_err=float(dd.auto_err.sum()/dd.n_auto.sum()), relaxed_days=int(G.relaxed.sum()), days=int(len(G))))
RB = pd.DataFrame(ROB); RB.to_csv(r("v3_robustness.csv"), index=False)

# ---- budget-grid summary (Table 5) and shadow prices (Figure 5c)
gr = RB[(RB.tag == "grid") & ~RB.policy.isin(["No action", "Oracle (knows outcome)"])].copy()
gr["tot"] = gr.groupby(["bH", "bI"]).red.transform("max"); gr["short_pct"] = ((1-gr.red/100)/(1-gr.tot/100)-1)*100
H = []
for p, g in gr[gr.policy != "DAP (proposed)"].groupby("policy"):
    adj = dv.holm(g.pb.values)
    H.append(dict(policy=p, mean_regret=g.rel.mean(), max_regret=g.rel.max(), sig_better=int(((g.hi < 0) & (adj < 0.05)).sum()),
                  sig_worse=int(((g.lo > 0) & (adj < 0.05)).sum()), sig_better_unadj=int((g.hi < 0).sum()), sig_worse_unadj=int((g.lo > 0).sum())))
SF = gr.groupby("policy").short_pct.agg(["mean", "max", lambda s: (s < 1e-9).sum()]); SF.columns = ["mean_short", "max_short", "cells_best"]
pd.DataFrame(H).set_index("policy").join(SF, how="outer").sort_values("max_short").to_csv(r("v3_grid_table.csv"))
GD.groupby(["bH", "bI"]).agg(lamI_med=("lamI", "median"), lamI_q1=("lamI", lambda s: s.quantile(.25)), lamI_q3=("lamI", lambda s: s.quantile(.75)),
                             lamH_med=("lamH", "median"), lamH_pos=("lamH", lambda s: (s > 1e-9).mean())).reset_index().to_csv(r("v3_shadow_prices.csv"), index=False)

# ---- calibration dose-response: random-forest ranking fixed, probability level shifted
F = pv.prep(pd.read_parquet(w("features_v3.parquet")))
base = PRED[(PRED.model == "rf") & (PRED["corr"] == "insample")]; DOSE = []
for b in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]:
    q = base.assign(p=pv.sigm(pv.logit(base.p.values)+b), corr=f"shift{b}")
    D, _ = rv.run_config(q, Fk, CONF_FOLDS, "rf", f"shift{b}", CFG, policies=["Cost threshold (no review)", "Risk x exposure review (pE)", "DAP (proposed)"], with_oracle=False, n_jobs=N_JOBS)
    C = summ(D); y = q.merge(F[["order_id", "late"]], on="order_id")
    DOSE.append(dict(shift=b, citl=float(y.p.mean()-y.late.mean()), ratio=float(y.p.mean()/y.late.mean()), pe=C.loc["Risk x exposure review (pE)", "rel_to_ref_pct"],
                     pe_lo=C.loc["Risk x exposure review (pE)", "ci_lo"], pe_hi=C.loc["Risk x exposure review (pE)", "ci_hi"], cost=C.loc["Cost threshold (no review)", "rel_to_ref_pct"],
                     dap_red=C.loc["DAP (proposed)", "loss_reduction_vs_no_action_pct"], pe_red=C.loc["Risk x exposure review (pE)", "loss_reduction_vs_no_action_pct"]))
pd.DataFrame(DOSE).to_csv(r("v3_calibration_dose.csv"), index=False); print(pd.DataFrame(DOSE).round(3).to_string())
