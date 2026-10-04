"""Step 9: additional analyses reported in the revised paper.

All analyses use the confirmatory folds and are labelled in the paper as sensitivity or diagnostic analyses
(they were specified after the confirmatory comparison of step 5). Each section writes one results/v5_*.csv
file and is skipped when that file exists (set FORCE=1 to recompute). Run a subset with
    python scripts/s09_additional.py month calib grid ...
"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from common import w, r, CONF_FOLDS, DEV_FOLDS, N_JOBS
import predictive_v3 as pv, decision_v3 as dv, run_v3 as rv
from s04_dev_selection import frames

PRED, Fk = frames(); SELC = json.load(open(r("v3_selected.json")))
CFG = {**dv.BASE, "reserve_share": SELC["reserve_share"]}; M0, C0 = SELC["model"], SELC["corr"]
DAP, PE, CT, MAR = "DAP (proposed)", "Risk x exposure review (pE)", "Cost threshold (no review)", "Probability-margin review (|p-0.5|)"
DEP = [p for p in dv.POLICIES if p != DAP]                                    # 13 deployable comparators
POL_R = [CT, MAR, "Exposure review (E)", "Order-value review (price)", PE, "Value-of-review sequential (VoR)",
         "Decoupled DAP, reviewer-first execution", DAP]
FORCE = os.environ.get("FORCE", "0") == "1"
F = pv.prep(pd.read_parquet(w("features_v3.parquet")))

def summ(D, block=7, ref=DAP):
    return dv.compare(D, ref=ref, idx=dv.block_bootstrap_idx(D.day.nunique(), 1000, block, 0)).set_index("policy")
def go(cfg, model=M0, corr=C0, pred=None, **kw):
    return rv.run_config(PRED if pred is None else pred, Fk, CONF_FOLDS, model, corr, cfg, with_oracle=False, n_jobs=N_JOBS, **kw)
def done(name): return (not FORCE) and os.path.exists(r(name))
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def row(C, extra, pols=(PE, CT, MAR)):
    out = dict(**extra, dap_red=C.loc[DAP, "loss_reduction_vs_no_action_pct"])
    for p, k in zip(pols, ["pe", "cost", "margin", "x4", "x5", "x6", "x7"]):
        if p in C.index: out.update({k: C.loc[p, "rel_to_ref_pct"], f"{k}_lo": C.loc[p, "ci_lo"], f"{k}_hi": C.loc[p, "ci_hi"]})
    return out

# ------------------------------------------------------------------ 1. month-level inference and block length
def s_month():
    if done("v5_month_level.csv"): return
    D = pd.read_parquet(w("v3_main_daily.parquet")); C7 = summ(D, 7); C14 = summ(D, 14); C28 = summ(D, 28)
    M = D.pivot_table(index="fold", columns="policy", values="loss", aggfunc="sum"); rng = np.random.default_rng(0)
    bi = rng.integers(0, len(M), (2000, len(M))); boot = M.values[bi].sum(1); j = list(M.columns).index(DAP); rows = []
    for k, p in enumerate(M.columns):
        if p in ("No action", DAP): continue
        x = (M[p]/M[DAP]-1).values*100; t = stats.t.ppf(.975, len(x)-1); se = x.std(ddof=1)/np.sqrt(len(x))
        bb = (boot[:, k]/boot[:, j]-1)*100
        rows.append(dict(policy=p, pooled=C7.loc[p, "rel_to_ref_pct"], ci7_lo=C7.loc[p, "ci_lo"], ci7_hi=C7.loc[p, "ci_hi"],
                         ci14_lo=C14.loc[p, "ci_lo"], ci14_hi=C14.loc[p, "ci_hi"], ci28_lo=C28.loc[p, "ci_lo"], ci28_hi=C28.loc[p, "ci_hi"],
                         cl_lo=np.percentile(bb, 2.5), cl_hi=np.percentile(bb, 97.5), month_mean=x.mean(), month_lo=x.mean()-t*se,
                         month_hi=x.mean()+t*se, months_comp_better=int((x < 0).sum()), wilcoxon_p=stats.wilcoxon(x).pvalue))
    pd.DataFrame(rows).sort_values("pooled").to_csv(r("v5_month_level.csv"), index=False)
    P = D.pivot_table(index="day", columns="policy", values="loss", aggfunc="sum").sort_index(); ac = []
    for p in (PE, CT, MAR):
        dd = (P[p]-P[DAP]).values; dd = dd-dd.mean()
        ac.append(dict(policy=p, **{f"acf{l}": float(np.corrcoef(dd[:-l], dd[l:])[0, 1]) for l in (1, 2, 7, 14, 28)}, band=2/np.sqrt(len(dd))))
    pd.DataFrame(ac).to_csv(r("v5_daily_acf.csv"), index=False); log("month done")

# ------------------------------------------------------------------ 2. calibration windows (lagged validation window vs test month)
def s_calib():
    if done("v5_calibration_windows.csv"): return
    SC = pd.read_parquet(w("v3_scored.parquet")); PM = pd.read_csv(r("v3_pred_metrics_by_fold.csv")); rows = []
    for fo in DEV_FOLDS + CONF_FOLDS:
        S = SC[(SC.fold == fo) & (SC.model == "rf")]; W = pv.fold_windows(fo)
        va = S[(S.role == "val") & (S.t_known <= pd.Timestamp(fo))]; te = S[S.role == "test"]
        e = PM[(PM.fold == fo) & (PM.model == "rf")].set_index("corr")
        rows.append(dict(fold=fo[:7], set="confirmatory" if fo in CONF_FOLDS else "development", cal_start=str(W["val"][0].date()), cal_end=str((W["val"][1]-pd.Timedelta(days=1)).date()),
                         late_cal=va.late.mean()*100, late_test=te.late.mean()*100, shift=(va.late.mean()-te.late.mean())*100,
                         err_none=e.loc["none", "citl"]*100, err_riu=e.loc["riu", "citl"]*100,
                         slope_none=e.loc["none", "slope"], slope_riu=e.loc["riu", "slope"]))
    T = pd.DataFrame(rows); T.to_csv(r("v5_calibration_windows.csv"), index=False); T = T[T.set == "confirmatory"]
    json.dump(dict(r_none=float(np.corrcoef(T["shift"], T.err_none)[0, 1]), same_sign=int((np.sign(T["shift"]) == np.sign(T.err_none)).sum()),
                   r_riu=float(np.corrcoef(T["shift"], T.err_riu)[0, 1])), open(r("v5_calibration_windows.json"), "w"), indent=1); log("calib done")

# ------------------------------------------------------------------ 3. development-fold selection table and setting correlations
def s_select():
    if done("v5_dev_table.csv"): return
    SEL = pd.read_csv(r("v3_dev_selection.csv")); y = F[["order_id", "late"]]; rows = []
    for (m, c), g in PRED[PRED.fold.isin(DEV_FOLDS) & (PRED["corr"] != "insample")].merge(y, on="order_id").groupby(["model", "corr"]):
        from sklearn.metrics import roc_auc_score
        rows.append(dict(model=m, corr=c, dev_brier=np.mean((g.p-g.late)**2), dev_auroc=roc_auc_score(g.late, g.p), dev_mean_p=g.p.mean(), dev_rate=g.late.mean()))
    T = SEL.merge(pd.DataFrame(rows), on=["model", "corr"]); T["dap_rank"] = T.dap_loss.rank().astype(int); T["brier_rank"] = T.dev_brier.rank().astype(int)
    T.to_csv(r("v5_dev_table.csv"), index=False)
    SS = pd.read_csv(r("v3_secondary_settings.csv")).set_index("setting"); PP = pd.read_csv(r("v3_pred_metrics_pooled.csv")); PP = PP[PP.conf]
    PP["setting"] = PP.model+"_"+PP["corr"]; PP = PP.set_index("setting"); dep = ["rf_none", "rf_riu", "lr_none", "lr_riu", "gbm_none", "gbm_riu"]
    adv = SS.loc[dep, "pe"]; met = PP.loc[dep]
    cr = {"AUROC": met.auroc, "Calibration slope": met.slope, "Brier score (negated)": -met.brier,
          "Calibration-in-the-large (negated |ratio - 1|)": -(met.mean_p/met.rate-1).abs(), "ECE (negated)": -met.ece}
    pd.DataFrame([dict(metric=k, rho_adv_vs_pe=stats.spearmanr(v, adv).statistic, rho_dap_red=stats.spearmanr(v, SS.loc[dep, "dap_red"]).statistic)
                  for k, v in cr.items()]).to_csv(r("v5_setting_correlations.csv"), index=False); log("select done")

# ------------------------------------------------------------------ 4. review cost x reviewer accuracy for three planners
def s_grid():
    if done("v5_reviewer_grid.csv"): return
    rows = []
    for m, c in [("rf", "none"), ("rf", "insample"), ("gbm", "riu")]:
        for cH in [1.0, 3.0, 6.0, 12.0]:
            for q in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
                cfg = {**CFG, "cH": cH, "qbar_pos": q, "qbar_neg": q}; D, G = go(cfg, m, c, policies=[CT, PE, DAP]); C = summ(D)
                rows.append(dict(planner=f"{m}_{c}", cH=cH, q=q, dap_red=C.loc[DAP, "loss_reduction_vs_no_action_pct"],
                                 cost=C.loc[CT, "rel_to_ref_pct"], cost_lo=C.loc[CT, "ci_lo"], cost_hi=C.loc[CT, "ci_hi"],
                                 pe=C.loc[PE, "rel_to_ref_pct"], dap_reviews=int(D[D.policy == DAP].reviews.sum()),
                                 lamI_med=float(G.lamI.median()), q_star=dv.review_threshold(cH, CFG["cI"], float(G.lamI.median()))))
            log("grid", m, c, cH)
    pd.DataFrame(rows).to_csv(r("v5_reviewer_grid.csv"), index=False)

# ------------------------------------------------------------------ 5. asymmetric reviewer: sensitivity x specificity at c_H = 3
def s_asym():
    if done("v5_reviewer_asym.csv"): return
    rows = []
    for m, c in [("rf", "none"), ("rf", "insample")]:
        for qp in [0.6, 0.7, 0.8, 0.9, 0.95]:
            for qn in [0.6, 0.7, 0.8, 0.9, 0.95]:
                D, G = go({**CFG, "qbar_pos": qp, "qbar_neg": qn}, m, c, policies=[CT, PE, DAP]); C = summ(D)
                rows.append(dict(planner=f"{m}_{c}", q_pos=qp, q_neg=qn, youden=qp+qn-1, dap_red=C.loc[DAP, "loss_reduction_vs_no_action_pct"],
                                 cost=C.loc[CT, "rel_to_ref_pct"], cost_lo=C.loc[CT, "ci_lo"], cost_hi=C.loc[CT, "ci_hi"], pe=C.loc[PE, "rel_to_ref_pct"],
                                 dap_reviews=int(D[D.policy == DAP].reviews.sum()), lamI_med=float(G.lamI.median())))
        log("asym", m, c)
    pd.DataFrame(rows).to_csv(r("v5_reviewer_asym.csv"), index=False)

# ------------------------------------------------------------------ 6. buffer size and execution-time fill
def s_buffer():
    if done("v5_buffer.csv"): return
    rows = []
    for z in [0.0, 0.5, 1.0, 1.64]:
        D, G = go({**CFG, "z": z}, policies=[CT, PE, DAP]); C = summ(D); dd = D[D.policy == DAP]
        rows.append(dict(z=z, **row(C, {}), exceed_prob=dd.rationed_share.mean(), denied_pct=dd.denied.sum()/dd.rec.sum()*100,
                         util_pct=dd.used.sum()/dd.BI.sum()*100, planned_g=dd.planned_g.sum(), rec=dd.rec.sum(), buffer_mean=G.buffer.mean(),
                         pe_exceed=D[D.policy == PE].rationed_share.mean()))
        log("buffer", z)
    pd.DataFrame(rows).to_csv(r("v5_buffer.csv"), index=False)
    D, _ = go(CFG, rule="fill_idle"); C = summ(D)
    agg = D.groupby("policy").agg(used=("used", "sum"), BI=("BI", "sum"))
    C.join(agg).assign(util_pct=lambda x: x.used/x.BI*100).to_csv(r("v5_fill_idle.csv")); log("fill done")

# ------------------------------------------------------------------ 7. scenario parameters: mean intervention effect, intervention cost, informative delta
def s_scen():
    if done("v5_scenario.csv"): return
    rows = []
    for k, cfg, tr in [("delta 0.3", {**CFG, "delta": 0.3}, None), ("delta 0.7", {**CFG, "delta": 0.7}, None),
                       ("c_I 2.78", {**CFG, "cI": CFG["cI"]/2}, None), ("c_I 11.10", {**CFG, "cI": CFG["cI"]*2}, None),
                       ("delta by slack (true 0.2-0.8)", CFG, dict(delta_slack=0.3))]:
        D, G = go(cfg, truth=tr, policies=POL_R); C = summ(D)
        rows.append(dict(setting=k, **row(C, {}, (PE, CT, MAR, "Exposure review (E)", "Order-value review (price)", "Decoupled DAP, reviewer-first execution")),
                         lamI_med=float(G.lamI.median()), pddag_med=float(G.med_pddag.median()), dap_reviews=int(D[D.policy == DAP].reviews.sum())))
        log("scen", k)
    pd.DataFrame(rows).to_csv(r("v5_scenario.csv"), index=False)

# ------------------------------------------------------------------ 8. conservative planner (plans with q = 0.75)
def s_robust():
    if done("v5_conservative_planner.csv"): return
    lo = {"qbar_pos": 0.75, "qbar_neg": 0.75}; rows = []
    for qt in [0.9, 0.75, 0.65]:
        tr = dict(qbar_pos=qt, qbar_neg=qt)
        Dn, _ = go(CFG, truth=tr, policies=[CT, DAP]); Dc, _ = go({**CFG, **lo}, truth=tr, policies=[DAP])
        Dc = Dc[Dc.policy == DAP].assign(policy="DAP planning with q = 0.75")
        C = summ(pd.concat([Dn, Dc]))
        rows.append(dict(q_true=qt, conservative=C.loc["DAP planning with q = 0.75", "rel_to_ref_pct"], cons_lo=C.loc["DAP planning with q = 0.75", "ci_lo"],
                         cons_hi=C.loc["DAP planning with q = 0.75", "ci_hi"], cost=C.loc[CT, "rel_to_ref_pct"], cost_lo=C.loc[CT, "ci_lo"], cost_hi=C.loc[CT, "ci_hi"],
                         dap_red=C.loc[DAP, "loss_reduction_vs_no_action_pct"], cons_red=C.loc["DAP planning with q = 0.75", "loss_reduction_vs_no_action_pct"]))
        log("robust", qt)
    pd.DataFrame(rows).to_csv(r("v5_conservative_planner.csv"), index=False)

# ------------------------------------------------------------------ 9. sample definitions: exclude orders already late at hand-off; outcome-consistent sample
def s_sample():
    if not done("v5_exclude_known_late.csv"):
        ids = set(Fk.loc[Fk.d_slack_at_handoff < 0, "order_id"]); P2 = PRED[~PRED.order_id.isin(ids)]
        D, _ = go(CFG, pred=P2); C = summ(D); dep = C.index.isin(DEP); C.loc[dep, "p_holm"] = dv.holm(C.loc[dep, "p_boot"].values)
        C.assign(n_excluded=len(ids & set(PRED[PRED.fold.isin(CONF_FOLDS)].order_id))).to_csv(r("v5_exclude_known_late.csv")); log("known-late done")
    if not done("v5_outcome_consistent.csv"):
        Fu = pv.prep(pd.read_parquet(w("features_v3_undelivered.parquet")))
        canc = Fu.undelivered.astype(bool) & Fu.order_status.isin(["canceled", "unavailable"]); n_canc = int(canc.sum()); Fu = Fu[~canc].reset_index(drop=True); rows = []
        for T in [pd.Timestamp(x) for x in CONF_FOLDS]:
            S, meta = pv.fit_fold(Fu, T); S = S[(S.model == "rf") & (S.role == "test")]
            rows.append(pd.DataFrame(dict(order_id=S.order_id.values, fold=str(T.date()), model="rf", corr="none", p=S.p.values, u=S.u.values, u_ref=meta["models"]["rf"]["u_ref"])))
            log("refit", T.date())
        PRu = pd.concat(rows, ignore_index=True)
        D, _ = rv.run_config(PRu, Fu[["order_id", "late", "price", "freight", "day", "d_slack_at_handoff"]], CONF_FOLDS, "rf", "none", CFG, with_oracle=False, n_jobs=N_JOBS)
        C = summ(D); dep = C.index.isin(DEP); C.loc[dep, "p_holm"] = dv.holm(C.loc[dep, "p_boot"].values)
        conf_u = Fu[Fu.undelivered.astype(bool) & Fu.order_id.isin(PRu.order_id)]
        C.assign(n_undelivered=len(conf_u), n_cancelled_removed=n_canc).to_csv(r("v5_outcome_consistent.csv"))
        json.dump(dict(n_undelivered_included=int(len(conf_u)), n_test=int(PRu.order_id.nunique())), open(r("v5_outcome_consistent.json"), "w")); log("outcome-consistent done")

# ------------------------------------------------------------------ 10. calibration diagnostics: slope arm, exposure deciles, longer intercept window
def s_caldiag():
    if not done("v5_dose_slope.csv"):
        base = PRED[(PRED.model == "rf") & (PRED["corr"] == "insample")]; rows = []
        for s in [0.5, 0.75, 1.0, 1.5, 2.0]:
            parts = []
            for fo, g in base.groupby("fold"):
                z = pv.logit(g.p.values); target = g.p.mean(); lo_, hi_ = -10.0, 10.0
                for _ in range(60):
                    mid = (lo_+hi_)/2
                    if pv.sigm(s*z+mid).mean() > target: hi_ = mid
                    else: lo_ = mid
                parts.append(g.assign(p=pv.sigm(s*z+(lo_+hi_)/2), corr=f"slope{s}"))
            q = pd.concat(parts); y = q.merge(F[["order_id", "late"]], on="order_id")
            slope = LogisticRegression(C=1e6).fit(pv.logit(y.p.values).reshape(-1, 1), y.late).coef_[0, 0]
            D, _ = rv.run_config(q, Fk, CONF_FOLDS, "rf", f"slope{s}", CFG, policies=[CT, PE, DAP], with_oracle=False, n_jobs=N_JOBS); C = summ(D)
            rows.append(dict(spread=s, cal_slope=slope, ratio=y.p.mean()/y.late.mean(), **row(C, {}))); log("slope", s)
        pd.DataFrame(rows).to_csv(r("v5_dose_slope.csv"), index=False)
    if not done("v5_calib_by_exposure.csv"):
        y = Fk[["order_id", "late", "price", "freight"]].assign(E=lambda d: dv.exposure(d, CFG)); rows = []
        for m, c in [("rf", "none"), ("rf", "riu"), ("gbm", "riu"), ("lr", "none")]:
            q = PRED[(PRED.model == m) & (PRED["corr"] == c) & PRED.fold.isin(CONF_FOLDS)].merge(y, on="order_id")
            q["dec"] = pd.qcut(q.E.rank(method="first"), 10, labels=False)+1
            for k, g in q.groupby("dec"):
                rows.append(dict(setting=f"{m}_{c}", decile=k, E_med=g.E.median(), mean_p=g.p.mean(), rate=g.late.mean(), ratio=g.p.mean()/g.late.mean()))
        pd.DataFrame(rows).to_csv(r("v5_calib_by_exposure.csv"), index=False); log("exposure deciles done")
    if not done("v5_long_window.csv"):
        SC = pd.read_parquet(w("v3_scored.parquet")); parts = []
        for fo in CONF_FOLDS:
            S = SC[(SC.fold == fo) & (SC.model == "rf")]; te = S[S.role == "test"]
            p = pv.level_correct(S, "riu", window_days=90)
            parts.append(pd.DataFrame(dict(order_id=te.order_id.values, fold=fo, model="rf", corr="riu90", p=p.loc[te.index].values, u=te.u.values,
                                           u_ref=PRED[(PRED.fold == fo) & (PRED.model == "rf")].u_ref.iat[0])))
        q = pd.concat(parts); D, _ = rv.run_config(q, Fk, CONF_FOLDS, "rf", "riu90", CFG, policies=POL_R, with_oracle=False, n_jobs=N_JOBS); C = summ(D)
        y = q.merge(F[["order_id", "late"]], on="order_id")
        pd.DataFrame([dict(setting="rf + 90-day intercept update", ratio=y.p.mean()/y.late.mean(), **row(C, {}))]).to_csv(r("v5_long_window.csv"), index=False); log("long window done")

# ------------------------------------------------------------------ 11. value-of-review shares with in-sample probabilities; shadow prices by planner
def s_prices():
    if not done("v5_vor_shares.csv"):
        A = pd.read_csv(r("v3_assignments.csv")); ins = PRED[(PRED.model == "rf") & (PRED["corr"] == "insample")][["order_id", "p", "u", "u_ref"]].rename(columns={"p": "p_ins"})
        A = A.merge(ins, on="order_id"); qp, qn = dv.accuracies(A.u.values, A.u_ref.values, CFG["qbar_pos"], CFG["qbar_neg"], CFG["kappa"])
        L, g = dv.expected_losses(A.p_ins.values, A.E.values, qp, qn, CFG); A["pvor_ins"] = dv.priced_vor(L, g, A.lamH.values, A.lamI.values)
        A["ratio_pdd"] = A.p/((CFG["cI"]+A.lamI)/(CFG["delta"]*A.E)); rows = []
        for k, col in [("DAP", "a_dap"), ("Risk x exposure", "a_pe"), ("Probability-margin", "a_margin")]:
            h = A[A[col] == 2]
            rows.append(dict(policy=k, n=len(h), share_pos_own=(h.pvor > 0).mean(), share_pos_ins=(h.pvor_ins > 0).mean(), med_p=h.p.median(),
                             med_ratio=h.ratio_pdd.median(), q25_ratio=h.ratio_pdd.quantile(.25), q75_ratio=h.ratio_pdd.quantile(.75),
                             share_ratio_05_2=((h.ratio_pdd > 0.5) & (h.ratio_pdd < 2)).mean()))
        pd.DataFrame(rows).to_csv(r("v5_vor_shares.csv"), index=False); log("vor shares done")
    if not done("v5_shadow_by_planner.csv"):
        rows = []
        for m, c in [("rf", "none"), ("rf", "insample"), ("gbm", "riu")]:
            for fo in CONF_FOLDS:
                T = rv.make_test_frame(PRED, Fk, fo, m, c); u_ref = T.attrs["u_ref"]
                for day, d in T.groupby("day"):
                    E = dv.exposure(d, CFG); n = len(d); qp, qn = dv.accuracies(d.u.values, u_ref, CFG["qbar_pos"], CFG["qbar_neg"], CFG["kappa"])
                    L, g = dv.expected_losses(d.p.values, E, qp, qn, CFG)
                    for bH in [0.02, 0.05]:
                        for bI in [0.01, 0.02, 0.05, 0.10]:
                            o = dv.dap(L, g, np.floor(bH*n), np.floor(bI*n), z=CFG["z"], exact=False)
                            rows.append(dict(planner=f"{m}_{c}", bH=bH, bI=bI, day=str(day.date()), lamI=o["lamI"], lamH=o["lamH"]))
            log("prices", m, c)
        S = pd.DataFrame(rows)
        S.groupby(["planner", "bH", "bI"]).agg(lamI_med=("lamI", "median"), lamI_q1=("lamI", lambda s: s.quantile(.25)), lamI_q3=("lamI", lambda s: s.quantile(.75)),
                                                lamH_pos=("lamH", lambda s: (s > 1e-9).mean())).reset_index().to_csv(r("v5_shadow_by_planner.csv"), index=False)

# ------------------------------------------------------------------ 12. per-policy pipeline selection (risk x exposure with its own development-optimal pipeline)
def s_perpolicy():
    if done("v5_per_policy_selection.csv"): return
    SEL = pd.read_csv(r("v3_dev_selection.csv")); b = SEL.loc[SEL.pe_loss.idxmin()]
    Dm = pd.read_parquet(w("v3_main_daily.parquet")); Dm = Dm[Dm.policy.isin([DAP, "No action"])]
    Dp, _ = go(CFG, b.model, b["corr"], policies=[PE]); Dp = Dp[Dp.policy == PE].assign(policy=f"{PE} [{b.model}_{b['corr']}]")
    C = summ(pd.concat([Dm, Dp])); C.assign(pe_model=b.model, pe_corr=b["corr"]).to_csv(r("v5_per_policy_selection.csv")); log("per-policy done")

# ------------------------------------------------------------------ 13. combined mismatch with the informative (slack-dependent) intervention effect
def s_combined():
    if done("v5_combined_mismatch.csv"): return
    D, _ = go(CFG, truth=dict(qbar_pos=0.75, qbar_neg=0.75, kappa=-0.05, delta_slack=0.3, anchor_w=0.5), policies=POL_R); C = summ(D)
    pd.DataFrame([dict(setting="combined (slack-dependent effect)", **row(C, {}, (PE, CT, MAR, "Exposure review (E)", "Order-value review (price)",
                  "Decoupled DAP, reviewer-first execution")))]).to_csv(r("v5_combined_mismatch.csv"), index=False); log("combined done")

# ------------------------------------------------------------------ 14. per-policy selection with kappa = 0 (reviewer accuracy independent of the model's uncertainty score)
def s_perpolicy0():
    if done("v5_per_policy_selection_kappa0.csv"): return
    cfg0 = {**CFG, "kappa": 0.0}; Dd, _ = go(cfg0, "rf", "none", policies=[DAP]); Dp, _ = go(cfg0, "lr", "riu", policies=[PE])
    C = summ(pd.concat([Dd, Dp[Dp.policy == PE].assign(policy="pe_lr")])); k = C.loc["pe_lr"]
    pd.DataFrame([dict(kappa=0.0, rel=k.rel_to_ref_pct, lo=k.ci_lo, hi=k.ci_hi)]).to_csv(r("v5_per_policy_selection_kappa0.csv"), index=False)

SECTIONS = dict(combined=s_combined, perpolicy0=s_perpolicy0, month=s_month, calib=s_calib, select=s_select, grid=s_grid, asym=s_asym, buffer=s_buffer, scen=s_scen, robust=s_robust,
                sample=s_sample, caldiag=s_caldiag, prices=s_prices, perpolicy=s_perpolicy)
if __name__ == "__main__":
    todo = sys.argv[1:] or list(SECTIONS)
    for k in todo: log("start", k); SECTIONS[k]()
