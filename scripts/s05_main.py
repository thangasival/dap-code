"""Step 5: confirmatory comparison (Table 4), framing decision, Monte Carlo error, per-fold and event-period
results, secondary predictor/reviewer/execution settings (Table A1), shadow prices by calibration,
order-level assignments (Figure 5) and the worked example (Table 2)."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import w, r, CONF_FOLDS, EVENTS, N_JOBS
import decision_v3 as dv, run_v3 as rv
from s04_dev_selection import frames

PRED, Fk = frames(); SELC = json.load(open(r("v3_selected.json")))
CFG = {**dv.BASE, "reserve_share": SELC["reserve_share"]}; M0, C0 = SELC["model"], SELC["corr"]
DEP_EXCL = ("DAP (proposed)", "Oracle (knows outcome)", "No action")
def summ(D, ref="DAP (proposed)"):
    return dv.compare(D, ref=ref, idx=dv.block_bootstrap_idx(D.day.nunique(), 1000, 7, 0)).set_index("policy")

# ---- main confirmatory run
D, G = rv.run_config(PRED, Fk, CONF_FOLDS, M0, C0, CFG, n_jobs=N_JOBS)
D.to_parquet(w("v3_main_daily.parquet")); G.to_parquet(w("v3_main_diag.parquet"))
CM = summ(D); dep = ~CM.index.isin(DEP_EXCL); CM.loc[dep, "p_holm"] = dv.holm(CM.loc[dep, "p_boot"].values)
agg = D.groupby("policy").agg(reviews=("reviews", "sum"), ai=("ai_interv", "sum"), used=("used", "sum"), BI=("BI", "sum"), rec=("rec", "sum"),
                              denied=("denied", "sum"), rationed=("rationed_share", "mean"), loss_unl=("loss_unlimited", "sum"), planned_g=("planned_g", "sum"))
T3 = CM.join(agg); T3["util_pct"] = T3.used/T3.BI*100; T3["denied_pct"] = np.where(T3.rec > 0, T3.denied/T3.rec*100, 0)
T3["rationing_cost_pct"] = (T3.total_loss/T3.loss_unl-1)*100; nd = D.day.nunique()
T3["loss_per_day"] = T3.total_loss/nd; T3["saving_vs_none_per_day"] = (T3.loc["No action", "total_loss"]-T3.total_loss)/nd

# ---- framing decision (rule fixed in config/framing_rule.json)
pe = T3.loc["Risk x exposure review (pE)"]; holm_better = ((T3.loc[dep, "rel_to_ref_pct"] < 0) & (T3.loc[dep, "p_holm"] < 0.05)).any()
optimiser = bool((pe.rel_to_ref_pct > 0) and (pe.ci_lo > 0) and not holm_better)
json.dump(dict(rxe_vs_dap=pe.rel_to_ref_pct, ci=[pe.ci_lo, pe.ci_hi], any_deployable_sig_better=bool(holm_better),
               framing="optimiser" if optimiser else "re-scoped"), open(r("v3_framing_decision.json"), "w"), indent=1)

# ---- Monte Carlo error of the R x E - DAP difference (paired draws, common random numbers)
Ts = [rv.make_test_frame(PRED, Fk, fo, M0, C0) for fo in CONF_FOLDS]
res = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(dv.run_fold)(T, CFG, None, ["Risk x exposure review (pE)", "DAP (proposed)"], None, 11+i, False, True) for i, T in enumerate(Ts))
DD = pd.concat([x[0] for x in res]); dr = np.stack(DD[DD.policy == "DAP (proposed)"].draws.values).sum(0)
pr_ = np.stack(DD[DD.policy == "Risk x exposure review (pE)"].draws.values).sum(0); mc = (pr_/dr-1)*100
json.dump(dict(mean=float(mc.mean()), sd=float(mc.std(ddof=1)), se=float(mc.std(ddof=1)/np.sqrt(len(mc))), S=len(mc)), open(r("v3_mc_error.json"), "w"), indent=1)

# ---- secondary settings
SEC = {}
for m, c in [("rf", "insample"), ("rf", "riu"), ("lr", "none"), ("lr", "riu"), ("gbm", "none"), ("gbm", "riu")]:
    SEC[f"{m}_{c}"] = rv.run_config(PRED, Fk, CONF_FOLDS, m, c, CFG, with_oracle=(c == "insample"), n_jobs=N_JOBS)
for q in [0.75, 0.65]:
    SEC[f"q{q}"] = rv.run_config(PRED, Fk, CONF_FOLDS, M0, C0, {**CFG, "qbar_pos": q, "qbar_neg": q}, with_oracle=False, n_jobs=N_JOBS)
for rule in ["reviewer_first", "value_ranked"]:
    SEC[f"exec_{rule}"] = rv.run_config(PRED, Fk, CONF_FOLDS, M0, C0, CFG, rule=rule, with_oracle=False, n_jobs=N_JOBS)
rows = []
for k, (Dk, Gk) in [("rf_none", (D, G))] + list(SEC.items()):
    C = summ(Dk); depk = [p for p in C.index if p not in DEP_EXCL]; bp = C.loc[depk, "rel_to_ref_pct"].idxmin()
    rows.append(dict(setting=k, dap_red=C.loc["DAP (proposed)", "loss_reduction_vs_no_action_pct"], pe=C.loc["Risk x exposure review (pE)", "rel_to_ref_pct"],
                     pe_lo=C.loc["Risk x exposure review (pE)", "ci_lo"], pe_hi=C.loc["Risk x exposure review (pE)", "ci_hi"],
                     margin=C.loc["Probability-margin review (|p-0.5|)", "rel_to_ref_pct"], cost=C.loc["Cost threshold (no review)", "rel_to_ref_pct"],
                     best=bp, best_rel=C.loc[bp, "rel_to_ref_pct"]))
pd.DataFrame(rows).to_csv(r("v3_secondary_settings.csv"), index=False)
ins_dap = SEC["rf_insample"][0].query("policy == 'DAP (proposed)'").loss.sum()
T3.loc["DAP with in-sample calibration (diagnostic)", ["total_loss", "loss_reduction_vs_no_action_pct", "rel_to_ref_pct"]] = [
    ins_dap, (1-ins_dap/T3.loc["No action", "total_loss"])*100, (ins_dap/T3.loc["DAP (proposed)", "total_loss"]-1)*100]
T3.to_csv(r("v3_table_main.csv"))
pd.DataFrame([dict(setting=k, lamI_med=Gk.lamI.median(), lamI_q1=Gk.lamI.quantile(.25), lamI_q3=Gk.lamI.quantile(.75), lamH_med=Gk.lamH.median(),
                   lamH_pos=(Gk.lamH > 1e-9).mean(), over_res=(Gk.planned_g.sum()/Gk.exp_rec_true.sum()-1)*100)
              for k, Gk in [("rf_none", G), ("rf_insample", SEC["rf_insample"][1]), ("gbm_riu", SEC["gbm_riu"][1]), ("rf_riu", SEC["rf_riu"][1])]]
             ).to_csv(r("v3_shadow_by_calibration.csv"), index=False)

# ---- per fold and event periods
FR = []
for fo, g in D.groupby("fold"):
    C = summ(g)
    for p in ["Risk x exposure review (pE)", "Cost threshold (no review)", "Probability-margin review (|p-0.5|)", "Decoupled DAP, reviewer-first execution", "Exposure review (E)"]:
        FR.append(dict(fold=fo, policy=p, rel=C.loc[p, "rel_to_ref_pct"], lo=C.loc[p, "ci_lo"], hi=C.loc[p, "ci_hi"], dap_red=C.loc["DAP (proposed)", "loss_reduction_vs_no_action_pct"]))
pd.DataFrame(FR).to_csv(r("v3_fold_results.csv"), index=False)
ER = []
for k, (a, b) in EVENTS.items():
    g = D[(D.day >= a) & (D.day < b)]; C = summ(g)
    for p in ["Risk x exposure review (pE)", "Cost threshold (no review)", "Probability-margin review (|p-0.5|)"]:
        ER.append(dict(period=k, days=g.day.nunique(), policy=p, rel=C.loc[p, "rel_to_ref_pct"], lo=C.loc[p, "ci_lo"], hi=C.loc[p, "ci_hi"], dap_red=C.loc["DAP (proposed)", "loss_reduction_vs_no_action_pct"]))
pd.DataFrame(ER).to_csv(r("v3_event_periods.csv"), index=False)

# ---- order-level assignments for Figure 5
AS = []
for fo in CONF_FOLDS:
    T = rv.make_test_frame(PRED, Fk, fo, M0, C0); u_ref = T.attrs["u_ref"]
    for day, d in T.groupby("day"):
        d = d.copy(); d["E"] = dv.exposure(d, CFG); n = len(d); BH, BI = np.floor(CFG["bH"]*n), np.floor(CFG["bI"]*n)
        qp, qn = dv.accuracies(d.u.values, u_ref, CFG["qbar_pos"], CFG["qbar_neg"], CFG["kappa"]); L, g = dv.expected_losses(d.p.values, d.E.values, qp, qn, CFG)
        o = dv.dap(L, g, BH, BI, z=CFG["z"])
        am = dv.assign("Probability-margin review (|p-0.5|)", d, L, g, BH, BI, CFG, {}); ap = dv.assign("Risk x exposure review (pE)", d, L, g, BH, BI, CFG, {})
        AS.append(pd.DataFrame(dict(order_id=d.order_id.values, day=str(day.date()), p=d.p.values, E=d.E.values, a_dap=o["a"], a_margin=am, a_pe=ap,
                                    lamI=o["lamI"], lamH=o["lamH"], pvor=dv.priced_vor(L, g, o["lamH"], o["lamI"]), vor=np.minimum(L[:, 0], L[:, 1])-L[:, 2])))
pd.concat(AS).to_csv(r("v3_assignments.csv"), index=False)

# ---- worked example (Table 2): one order priced at the median test-day shadow price
E_, p_, q_ = 150.0, 0.18, 0.9; cI, cH, dl = CFG["cI"], CFG["cH"], CFG["delta"]; lamI = round(float(G.lamI.median()), 2)
lC = p_*E_; lA = cI+p_*(1-dl)*E_; lH = cH+p_*(q_*(cI+(1-dl)*E_)+(1-q_)*E_)+(1-p_)*(1-q_)*cI; g_ = p_*q_+(1-p_)*(1-q_)
json.dump(dict(E=E_, p=p_, lamI=lamI, lC=lC, lA=lA, lH=lH, g=g_, vor=min(lC, lA)-lH, priced_vor=min(lC, lA+lamI)-(lH+lamI*g_), adjC=lC, adjA=lA+lamI,
               adjH=lH+lamI*g_, pdag=cI/(dl*E_), pddag=(cI+lamI)/(dl*E_)), open(r("v3_worked_example.json"), "w"), indent=1)
print(T3[["rel_to_ref_pct", "ci_lo", "ci_hi", "p_holm", "loss_reduction_vs_no_action_pct"]].round(2).to_string())
print(json.load(open(r("v3_framing_decision.json"))))
