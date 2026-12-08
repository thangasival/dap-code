"""Step 8: Figures 1-7 from the CSV results (run after steps 5, 6 and 9).

Revision 1 (D3AI minor revision): Figure 1 cites Equations (1a)-(1c); Figure 3 label and legend moved off the data;
Figure 4b y-range extended so the legend clears the data; Figure 5 shadow price shown to two decimals (11.45 BRL);
Figure 6c title gives the unit of the review cost. No data, computation or caption changed.

Each figure is written to figures/Figure_<n>.{png,tif,eps,svg,pdf} at the journal's full text width.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from common import r, f
from plotstyle import apply_style, panel_letter, save_all, WIDTH_IN, C

apply_style()
DAP, PE, CT, MAR = "DAP (proposed)", "Risk x exposure review (pE)", "Cost threshold (no review)", "Probability-margin review (|p-0.5|)"
SHORT = {PE: "Risk × exposure review", "Decoupled DAP, reviewer-first execution": "Decoupled DAP, reviewer-first",
         "Exposure review (E)": "Exposure review", "DAP index rule (rolling prices)": "DAP index rule (rolling prices)", CT: "Cost threshold (no review)",
         "Order-value review (price)": "Order-value review", "Decoupled: review-then-fill": "Decoupled: review-then-fill", "Highest-risk review (p)": "Highest-risk review",
         "Decoupled: reserved share": "Decoupled: reserved share", "Value-of-review sequential (VoR)": "Value-of-review sequential",
         "Epistemic-uncertainty review (u)": "Epistemic-uncertainty review", MAR: "Probability-margin review", "Predict-all (p>0.5)": "Predict-all (p̂ > 0.5)"}
fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")
def out(n): return f(f"Figure_{n}")
CHECKS = []
def save(fig, n, **kw): CHECKS.append(save_all(fig, out(n), title=f"Figure {n}", **kw))
def month_labels(folds): return [pd.Timestamp(x).strftime("%b\n%y") if pd.Timestamp(x).month in (1, 7) or i == 0 else pd.Timestamp(x).strftime("%b")
                                 for i, x in enumerate(folds)]

# ---------------- Figure 1: framework
fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.35)); ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
def box(x, y, wd, ht, txt, fc, ec, tc="k", fs=7):
    ax.add_patch(FancyBboxPatch((x, y), wd, ht, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
    ax.text(x+wd/2, y+ht/2, txt, ha="center", va="center", fontsize=fs, color=tc)
box(0.8, 11, 16, 10, "Order at carrier\nhand-off $x_i$\n(features known\nat hand-off)", "#F3F3F3", "#777777")
box(20.6, 11, 15.5, 10, "Calibrated risk $\\hat p_i$\nand epistemic\nuncertainty $u_i$", "#E8F1F8", C["dap"])
box(39.2, 9, 18.6, 14, "Expected losses\n$\\ell_{iC}, \\ell_{iA}, \\ell_{iH}$\n(Equations 1a–1c:\nexposure $E_i$, costs,\nreviewer accuracy)", "#E8F1F8", C["dap"])
box(61, 6.5, 20.5, 19, "Decision-Authority Program\n(0–1 program, daily)\nreview capacity $B_H$\nintervention capacity $B_I$;\nreview-triggered\ninterventions use $B_I$", "#E8F1F8", C["dap"], fs=6.6)
for x0, x1 in [(17.5, 20.0), (36.8, 38.6), (58.5, 60.4)]: ax.annotate("", (x1, 16), (x0, 16), arrowprops=dict(arrowstyle="->", lw=1.1))
for y, txt, fc, tc in [(26, "AI-continue", "#DDDDDD", "k"), (15, "AI-intervene", C["pe"], "k"), (4, "Human review", C["dap"], "w")]:
    box(86.5, y, 12.3, 5, txt, fc, fc, tc); ax.annotate("", (86.0, y+2.5), (82.4, 16), arrowprops=dict(arrowstyle="->", lw=1.0))
ax.text(71, 0.6, "dual prices $\\lambda_H, \\lambda_I$ → priced review threshold $p^{\\ddagger}$ and value of extra capacity", ha="center", fontsize=6.6, color=C["dap"])
fig.subplots_adjust(left=0, right=1, top=1, bottom=0); save(fig, 1, tight=False); plt.close(fig)

# ---------------- Figure 2: walk-forward folds and promised lead time
W = pd.read_csv(r("v3_weekly_late.csv"), parse_dates=["wk"]); W = W[(W.n >= 50) & (W.wk < "2018-09-01")]
LD = pd.read_csv(r("v3_promised_lead_by_month.csv")); LD = LD[(LD.hm >= "2017-01") & (LD.hm <= "2018-08")]
fig, ax = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.55), gridspec_kw=dict(width_ratios=[1.65, 1])); a = ax[0]
fs = pd.date_range("2017-07-01", "2018-09-01", freq="MS")
for i in range(len(fs)-1):
    a.axvspan(fs[i], fs[i+1], color=(C["dev"] if i % 2 == 0 else C["dev2"]) if i < 4 else (C["conf"] if i % 2 == 0 else C["conf2"]), lw=0, zorder=0)
for s_, e_ in [("2017-11-20", "2017-12-01"), ("2018-05-21", "2018-06-11")]: a.axvspan(pd.Timestamp(s_), pd.Timestamp(e_), color=C["event"], lw=0, zorder=0.5)
a.plot(W.wk, W.late*100, color="k", lw=0.9, marker="o", ms=1.6, zorder=2)
a.text(pd.Timestamp("2017-09-01"), 26.5, "development\nfolds", ha="center", va="center", fontsize=6)
a.text(pd.Timestamp("2018-07-10"), 26.5, "confirmatory\nfolds", ha="center", va="center", fontsize=6)
a.text(pd.Timestamp("2017-11-25"), 18.3, "Black\nFriday", fontsize=6, ha="center", color="#8A3A28")
a.text(pd.Timestamp("2018-05-31"), 15.8, "truck\nstrike", fontsize=6, ha="center", color="#8A3A28")
a.set_ylim(0, 30); a.set_ylabel("Late deliveries (%)"); a.set_xlabel("Carrier hand-off week")
a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); a.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y")); a.margins(x=0.01)
a.set_title("Monthly test folds include the stress periods")
b = ax[1]; xm = np.arange(len(LD))
b.plot(xm, LD.lead_med, marker="o", ms=2.6, color=C["dap"], label="Promised lead time"); b.plot(xm, LD.slack_med, marker="s", ms=2.6, ls="--", color=C["pe"], label="Slack at hand-off")
b.set_xticks(xm[::3]); b.set_xticklabels([pd.Timestamp(h).strftime("%b\n%Y") for h in LD.hm.values[::3]]); b.set_ylabel("Median (days)"); b.set_xlabel("Hand-off month")
b.legend(loc="upper right"); b.set_title("Promises shorten sharply in August 2018")
for i, l in enumerate("ab"): panel_letter(ax[i], l)
fig.tight_layout(w_pad=1.2); save(fig, 2); plt.close(fig)

# ---------------- Figure 3: predictive performance and the calibration lag
MM = pd.read_csv(r("v3_pred_metrics_by_fold.csv")); CW = pd.read_csv(r("v5_calibration_windows.csv"))
folds = sorted(MM.fold.unique()); x = np.arange(len(folds)); lab = month_labels(folds)
fig, ax = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.6))
for m, nm, col, mk, ls in [("lr", "Logistic regression", C["ct"], "^", ":"), ("rf", "Random forest", C["dap"], "o", "-"), ("gbm", "LightGBM", C["margin"], "s", "--")]:
    g = MM[(MM.model == m) & (MM["corr"] == "none")].sort_values("fold"); ax[0].plot(x, g.auroc, marker=mk, ms=2.6, ls=ls, color=col, label=nm)
b = ax[1]; cw = CW.set_index("fold").reindex([fo[:7] for fo in folds])
b.bar(x, cw["shift"], width=0.62, color=C["light"], label="Late rate, calibration window − test month", zorder=1)
g = MM[(MM.model == "rf") & (MM["corr"] == "none")].sort_values("fold"); b.plot(x, g.citl*100, marker="o", ms=2.6, color=C["dap"], label="Random forest", zorder=3)
g = MM[(MM.model == "rf") & (MM["corr"] == "riu")].sort_values("fold"); b.plot(x, g.citl*100, marker="s", ms=2.6, ls="--", color=C["pe"], label="Random forest + intercept update", zorder=3)
for a in ax:
    a.axvspan(-0.5, 3.5, color=C["dev"], lw=0, zorder=0); a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel("Test month (carrier hand-off)"); a.set_xlim(-0.6, len(x)-0.4)
ax[0].text(1.5, 0.885, "development", ha="center", fontsize=6); ax[0].set_ylim(0.5, 0.9); ax[0].set_ylabel("AUROC")
ax[0].set_title("Discrimination varies from month to month"); ax[0].legend(loc="lower right")
b.axhline(0, color="k", lw=0.6); b.set_ylabel("Mean predicted − observed (pp)"); b.set_title("Level errors follow the shift since calibration")
b.legend(loc="upper left", fontsize=6)
b.set_ylim(-17, 38); b.set_yticks(range(-15, 26, 5))
for i, l in enumerate("ab"): panel_letter(ax[i], l)
fig.tight_layout(w_pad=1.2); save(fig, 3); plt.close(fig)

# ---------------- Figure 4: policy comparison, monthly differences and calibration experiments
ML = pd.read_csv(r("v5_month_level.csv")).set_index("policy").drop("Oracle (knows outcome)", errors="ignore").sort_values("pooled")
FR = pd.read_csv(r("v3_fold_results.csv")); DO = pd.read_csv(r("v3_calibration_dose.csv")); SL = pd.read_csv(r("v5_dose_slope.csv"))
fig = plt.figure(figsize=(WIDTH_IN, 4.3)); gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.62, wspace=0.5)
a = fig.add_subplot(gs[:, 0]); y = np.arange(len(ML)); a.axvline(0, color=C["dap"], lw=1.1)
for yi, (p, rw) in zip(y, ML.iterrows()):
    col = C["pe"] if p == PE else (C["margin"] if p == MAR else C["other"])
    a.plot([rw.ci7_lo, rw.ci7_hi], [yi, yi], color=col, lw=1.0); a.plot(rw.pooled, yi, "o", color=col, ms=3.6)
    a.plot(rw.month_mean, yi, "D", mfc="white", mec=col, ms=3.2, mew=0.9)
a.set_yticks(y); a.set_yticklabels([SHORT[p] for p in ML.index]); a.set_xlim(-2.2, 6.2)
a.set_xlabel("Loss relative to DAP (%)"); a.set_title("Consequence-aware rules lead"); a.set_ylim(len(ML)-0.4, -1.4)
a.legend(handles=[Line2D([], [], marker="o", color="k", ls="-", ms=3.6, lw=1.0, label="Pooled, 95% CI"),
                  Line2D([], [], marker="D", mfc="white", mec="k", ls="", ms=3.2, label="Mean of 10 months")], loc="upper right", fontsize=6)
a.text(-0.15, -0.9, "← better than DAP", fontsize=6, va="center", ha="right", color="#333333")
b = fig.add_subplot(gs[0, 1:]); conf = sorted(FR.fold.unique()); xs = np.arange(len(conf)); b.axhline(0, color=C["dap"], lw=1.1)
for p, col, mk, ls, lb in [(PE, C["pe"], "o", "-", "Risk × exposure review"), (CT, C["ct"], "s", "--", "Cost threshold (no review)")]:
    g = FR[FR.policy == p].sort_values("fold"); b.plot(xs, g.rel, marker=mk, ms=3, ls=ls, color=col, label=lb)
b.set_xticks(xs); b.set_xticklabels(month_labels(conf)); b.set_ylabel("Loss vs DAP (%)"); b.set_xlabel("Test month")
b.legend(loc="lower left", ncol=2, fontsize=6); b.set_title("The ranking changes from month to month"); b.set_ylim(-6.6, 3.6)
c = fig.add_subplot(gs[1, 1]); c.axhline(0, color=C["dap"], lw=1.1)
c.fill_between(DO.ratio, DO.pe_lo, DO.pe_hi, color="#F6E2BC", lw=0); c.plot(DO.ratio, DO.pe, marker="o", ms=3, color=C["pe"])
c.axvline(1, color="#888888", lw=0.6, ls=":"); c.set_xlabel("Mean predicted / observed"); c.set_ylabel("Risk × exposure\nvs DAP (%)")
c.set_title("Level shift")
d = fig.add_subplot(gs[1, 2], sharey=c); d.axhline(0, color=C["dap"], lw=1.1)
d.fill_between(SL.cal_slope, SL.pe_lo, SL.pe_hi, color="#F6E2BC", lw=0); d.plot(SL.cal_slope, SL.pe, marker="o", ms=3, color=C["pe"])
d.axvline(1, color="#888888", lw=0.6, ls=":"); d.set_xlabel("Calibration slope"); d.set_title("Spread change, level fixed")
plt.setp(d.get_yticklabels(), visible=False)
for axx, l in [(a, "a"), (b, "b"), (c, "c"), (d, "d")]: panel_letter(axx, l, x=-0.1 if axx is not a else -0.62)
save(fig, 4); plt.close(fig)

# ---------------- Figure 5: authority regions and shadow prices
AS = pd.read_csv(r("v3_assignments.csv")); SPP = pd.read_csv(r("v5_shadow_by_planner.csv")); lam_med = AS.groupby("day").lamI.first().median()
fig, ax = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
for i, (col, title) in enumerate([("a_dap", "DAP"), ("a_margin", "Probability-margin review")]):
    a = ax[i]; rest = AS[AS[col] == 0]; rest = rest.iloc[np.random.default_rng(3).choice(len(rest), 6000, replace=False)]
    a.scatter(rest.p, rest.E, s=1.0, color="#CCCCCC", lw=0, label="AI: no action")
    iv = AS[AS[col] == 1]; a.scatter(iv.p, iv.E, s=2.6, color=C["pe"], marker="^", lw=0, label="AI: intervene")
    rv_ = AS[AS[col] == 2]; a.scatter(rv_.p, rv_.E, s=2.2, color=C["dap"], lw=0, label="Human review")
    pp = np.linspace(0.003, 1, 400); a.plot(pp, 5.55/(0.5*pp), color="k", lw=0.8, ls="--", label="Unpriced frontier $p^{\\dagger}$")
    a.plot(pp, (5.55+lam_med)/(0.5*pp), color="k", lw=0.8, label=f"Priced frontier $p^{{\\ddagger}}$ (median $\\lambda_I$ = {lam_med:.2f} BRL)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.003, 1); a.set_ylim(15, 3000); a.set_xlabel("Predicted late probability $\\hat p$")
    a.set_title(title); a.xaxis.set_major_formatter(fmt); a.yaxis.set_major_formatter(fmt)
ax[0].set_ylabel("Exposure $E$ (BRL)"); ax[1].set_yticklabels([])
c = ax[2]
for pl, col, mk, ls, lb in [("rf_none", C["dap"], "o", "-", "Random forest (selected)"), ("gbm_riu", C["ct"], "s", "--", "LightGBM + update"),
                            ("rf_insample", C["other"], "^", ":", "In-sample calibration")]:
    s = SPP[(SPP.planner == pl) & (SPP.bH == 0.05)].sort_values("bI")
    c.errorbar(s.bI*100, s.lamI_med, yerr=[s.lamI_med-s.lamI_q1, s.lamI_q3-s.lamI_med], color=col, marker=mk, ms=3, ls=ls, capsize=2, lw=1, label=lb)
c.set_xlabel("Intervention capacity $B_I$ (%)"); c.set_ylabel("Shadow price $\\lambda_I$ (BRL)"); c.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.02, 1.0)); c.set_xlim(0.3, 10.7)
c.set_title("Calibration lowers slot prices")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=6, loc="upper center", ncol=3, markerscale=2.5, bbox_to_anchor=(0.5, 1.02))
for i, l_ in enumerate("abc"): panel_letter(ax[i], l_)
fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.0); save(fig, 5); plt.close(fig)

# ---------------- Figure 6: when human review pays
RG = pd.read_csv(r("v5_reviewer_grid.csv")); AY = pd.read_csv(r("v5_reviewer_asym.csv"))
def heat(a, M, vmax, xl, yl, xt, yt, title):
    im = a.pcolormesh(np.arange(M.shape[1]+1)-0.5, np.arange(M.shape[0]+1)-0.5, M, cmap="RdBu", vmin=-vmax, vmax=vmax, shading="flat",
                       edgecolors="face", linewidth=0.0)            # vector cells (imshow would embed a raster image)
    a.set_xlim(-0.5, M.shape[1]-0.5); a.set_ylim(-0.5, M.shape[0]-0.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; a.text(j, i, (f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"), ha="center", va="center", fontsize=5.6, color="w" if abs(v) > 0.6*vmax else "k")
    a.set_xticks(range(len(xt))); a.set_xticklabels(xt); a.set_yticks(range(len(yt))); a.set_yticklabels(yt); a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(title)
    a.spines[:].set_visible(False); return im
qs = sorted(RG.q.unique()); chs = sorted(RG.cH.unique())
G1 = {pl: RG[RG.planner == pl].pivot_table(index="q", columns="cH", values="cost").loc[qs, chs].values for pl in ["rf_none", "rf_insample"]}
A1 = AY[AY.planner == "rf_insample"].pivot_table(index="q_pos", columns="q_neg", values="cost")
vmax = max(np.abs(G1["rf_none"]).max(), np.abs(G1["rf_insample"]).max(), np.abs(A1.values).max())
fig, ax = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
heat(ax[0], G1["rf_none"], vmax, "Review cost $c_H$ (BRL)", "Reviewer accuracy $\\bar q$", [f"{c_:g}" for c_ in chs], [f"{q:.2f}" for q in qs], "Selected predictor")
heat(ax[1], G1["rf_insample"], vmax, "Review cost $c_H$ (BRL)", "", [f"{c_:g}" for c_ in chs], [f"{q:.2f}" for q in qs], "In-sample calibration")
ax[1].set_yticklabels([])
for k, pl in enumerate(["rf_none", "rf_insample"]):          # necessary accuracy from the corollary at each cost (median lambda_I of that planner)
    qq = RG[(RG.planner == pl) & (RG.q == 0.9)].set_index("cH").loc[chs, "q_star"].values
    yy = (np.clip(qq, 0.575, 0.975)-0.6)/0.05
    ax[k].step(np.r_[np.arange(len(chs))-0.5, len(chs)-0.5], np.r_[yy, yy[-1]], where="post", color="k", lw=1.0, ls="--")
im = heat(ax[2], A1.values, vmax, "Specificity $\\bar q^-$", "Sensitivity $\\bar q^+$", [f"{v:.2f}" for v in A1.columns], [f"{v:.2f}" for v in A1.index], "In-sample calibration, $c_H$ = 3 BRL")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label("No-review rule vs DAP (%)\n< 0: never reviewing is better", fontsize=6); cb.ax.tick_params(labelsize=6)
cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")
ax[0].legend(handles=[Line2D([], [], color="k", ls="--", lw=1.0, label="Necessary accuracy (Corollary 1)")], loc="upper center", bbox_to_anchor=(1.05, -0.24), fontsize=6)
for i, l_ in enumerate("abc"): panel_letter(ax[i], l_)
fig.subplots_adjust(wspace=0.5, bottom=0.25, right=0.86); save(fig, 6); plt.close(fig)

# ---------------- Figure 7: capacity protection and planner-simulator mismatch
BU = pd.read_csv(r("v5_buffer.csv")); RB = pd.read_csv(r("v3_robustness.csv")); SC = pd.read_csv(r("v5_scenario.csv"))
fig = plt.figure(figsize=(WIDTH_IN, 3.0))
a = fig.add_axes([0.075, 0.30, 0.19, 0.58]); b = fig.add_axes([0.355, 0.30, 0.19, 0.58]); c = fig.add_axes([0.765, 0.30, 0.225, 0.58])
a.plot(BU.z, BU.exceed_prob*100, marker="o", ms=3, color=C["dap"], label="Days with a denial")
a.plot(BU.z, BU.denied_pct, marker="s", ms=3, ls="--", color=C["other"], label="Recommendations denied")
a.set_xlabel("Buffer multiplier $z$"); a.set_ylabel("Share under the DAP (%)"); a.set_title("Buffer protects the cap"); a.legend(fontsize=6, loc="upper right"); a.set_ylim(0, 25)
b.axhline(0, color=C["dap"], lw=1.1)
for k, col, mk, ls, lb in [("pe", C["pe"], "o", "-", "Risk × exposure review"), ("cost", C["ct"], "s", "--", "Cost threshold (no review)")]:
    b.errorbar(BU.z + (0.03 if k == "cost" else -0.03), BU[k], yerr=[BU[k]-BU[k+"_lo"], BU[k+"_hi"]-BU[k]], color=col, marker=mk, ms=3, ls=ls, capsize=2, lw=1, label=lb)
b.set_xlabel("Buffer multiplier $z$"); b.set_ylabel("Loss vs DAP (%)"); b.set_title("…at a cost in loss"); b.set_ylim(-2.0, 2.4)
mm = RB[RB.tag == "mismatch"].set_index(["setting", "policy"])
rows = [("Reviewer accuracy 0.75", "q_true_0.75"), ("Reviewer accuracy 0.65", "q_true_0.65"), ("Complementarity κ = −0.05", "kappa_true_-0.05"),
        ("Effect δ falls with slack", "slack"), ("Reviewer anchored on model", "anchored_w0.5"), ("Review cost 6 BRL", "cH_true_6"), ("All combined", "combined")]
yb = np.arange(len(rows)); wd = 0.27; sc = SC.set_index("setting").loc["delta by slack (true 0.2-0.8)"]; cb = pd.read_csv(r("v5_combined_mismatch.csv")).iloc[0]
for k, (p, col, key) in enumerate([(PE, C["pe"], "pe"), (CT, C["ct"], "cost"), ("Decoupled DAP, reviewer-first execution", C["light"], "x6")]):
    v, lo, hi = [], [], []
    for _, s_ in rows:
        if s_ == "slack": v.append(sc[key]); lo.append(sc[key+"_lo"]); hi.append(sc[key+"_hi"])
        elif s_ == "combined": v.append(cb[key]); lo.append(cb[key+"_lo"]); hi.append(cb[key+"_hi"])
        else: g = mm.loc[(s_, p)]; v.append(g.rel); lo.append(g.lo); hi.append(g.hi)
    v, lo, hi = map(np.array, (v, lo, hi))
    c.barh(yb+(k-1)*wd, v, wd, color=col, edgecolor="#444444" if col == C["light"] else col, lw=0.4, label=SHORT[p], xerr=[v-lo, hi-v], error_kw=dict(lw=0.6, capsize=1.4))
c.axvline(0, color=C["dap"], lw=1.1); c.set_yticks(yb); c.set_yticklabels([lb for lb, _ in rows]); c.invert_yaxis(); c.set_xlabel("Loss vs DAP (%)")
c.set_title("Simulator departs from planner")
h1, l1 = b.get_legend_handles_labels(); h2, l2 = c.get_legend_handles_labels()
fig.legend(h1 + [h2[2]], l1 + [l2[2]], fontsize=6, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0))
for axx, l_ in [(a, "a"), (b, "b")]: panel_letter(axx, l_, x=-0.3)
panel_letter(c, "c", x=-0.95)
save(fig, 7); plt.close(fig)
pd.DataFrame(CHECKS).to_csv(f("svg_check.csv"), index=False)
print(pd.DataFrame(CHECKS).to_string(index=False))
