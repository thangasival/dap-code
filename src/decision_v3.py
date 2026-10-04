"""Decision-Authority Program, v3.

Changes relative to v2:
  * exact daily 0-1 MILP (HiGHS) with the buffered intervention constraint; LP relaxation kept for dual prices;
  * planner parameters (cfg) and simulator parameters (truth) are separate -> planner/simulator mismatch;
  * heterogeneous intervention effects and a model-anchored reviewer in the simulator;
  * realistic decoupled planners, an order-value baseline, a rolling-price index rule;
  * alternative execution rules (AI-first, reviewer-first, value-ranked).
"""
import numpy as np, pandas as pd
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack, csr_matrix

BASE = dict(bH=0.05, bI=0.02, cI=5.55, cH=3.0, delta=0.5, qbar_pos=0.90, qbar_neg=0.90, kappa=0.05, eps=None,
            e_scale=1.0, e_price=0.15, e_fixed=20.0, z=0.5, S=20)
TRUTH_DEFAULT = dict(qbar_pos=None, qbar_neg=None, kappa=None, delta=None, delta_het=False, delta_slack=0.0, anchor_w=0.0, cH=None, cI=None)

POLICIES = ["Predict-all (p>0.5)", "Cost threshold (no review)", "Probability-margin review (|p-0.5|)",
            "Epistemic-uncertainty review (u)", "Highest-risk review (p)", "Exposure review (E)", "Order-value review (price)",
            "Risk x exposure review (pE)", "Value-of-review sequential (VoR)",
            "Decoupled: reserved share", "Decoupled: review-then-fill", "Decoupled DAP, reviewer-first execution",
            "DAP index rule (rolling prices)", "DAP (proposed)"]

def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def sigm(z): return 1/(1+np.exp(-z))

def exposure(d, cfg): return cfg["e_scale"]*(d.freight.values + cfg["e_price"]*d.price.values + cfg["e_fixed"])

def accuracies(u, u_ref, qbar_pos, qbar_neg, kappa):
    m = np.minimum(u/u_ref, 1.0)
    return np.clip(qbar_pos + kappa*m, 0.5, 0.995), np.clip(qbar_neg + kappa*m, 0.5, 0.995)

def expected_losses(p, E, qp, qn, cfg):
    cI, cH, dl = cfg["cI"], cfg["cH"], cfg["delta"]
    lC = p*E; lA = cI + p*(1-dl)*E
    lH = cH + p*(qp*(cI + (1-dl)*E) + (1-qp)*E) + (1-p)*(1-qn)*cI
    g = p*qp + (1-p)*(1-qn)
    return np.c_[lC, lA, lH], g

# ------------------------------------------------------------------ optimisation
def _mats(n, g, rho):
    r, c, v = [0]*n, list(np.arange(n)*3+2), [1.0]*n                      # review row
    r += [1]*(2*n); c += list(np.arange(n)*3+1) + list(np.arange(n)*3+2); v += [1.0]*n + list(g)   # intervention row
    m = 2
    if rho is not None:
        r += [2]*(2*n); c += list(np.arange(n)*3) + list(np.arange(n)*3+1); v += list(rho[:, 0]) + list(rho[:, 1]); m = 3
    A = coo_matrix((v, (r, c)), shape=(m, 3*n)).tocsr()
    Aeq = coo_matrix((np.ones(3*n), (np.repeat(np.arange(n), 3), np.arange(3*n))), shape=(n, 3*n)).tocsr()
    return A, Aeq

def solve_lp(L, g, BH, BI, rho=None):
    n = len(g); A, Aeq = _mats(n, g, rho); b = [BH, BI] + ([0.0] if rho is not None else [])
    r = linprog(L.ravel(), A_ub=A, b_ub=b, A_eq=Aeq, b_eq=np.ones(n), bounds=(0, 1), method="highs-ds")
    return r

def solve_milp(L, g, BH, BI, rho=None, time_limit=20):
    n = len(g); A, Aeq = _mats(n, g, rho); ub = [BH, BI] + ([0.0] if rho is not None else [])
    r = milp(L.ravel(), constraints=[LinearConstraint(A, -np.inf, ub), LinearConstraint(Aeq, 1, 1)],
             integrality=np.ones(3*n), bounds=Bounds(0, 1), options=dict(time_limit=time_limit, mip_rel_gap=1e-6))
    return r

def dap(L, g, BH, BI, rho=None, z=0.0, exact=True, iters=3):
    """Buffered DAP. Buffer B_I - z*sigma_H(x) computed by fixed-point iteration on the LP relaxation; the final
    assignment solves the exact 0-1 program with that buffer. Returns dict(a, lamH, lamI, mu, buffer, relaxed, lp, ip, frac)."""
    buf, relaxed = 0.0, False
    for _ in range(iters if z > 0 else 1):
        r = solve_lp(L, g, BH, max(BI-buf, 0.0), rho)
        if r.status != 0 and rho is not None:
            relaxed = True; rho = None; r = solve_lp(L, g, BH, max(BI-buf, 0.0), None)
        X = r.x.reshape(-1, 3)
        if z <= 0: break
        nb = z*np.sqrt(np.sum(X[:, 2]*g*(1-g)))
        if abs(nb-buf) < 1e-3: buf = nb; break
        buf = nb
    du = -r.ineqlin.marginals; frac = int(((X > 1e-6) & (X < 1-1e-6)).any(1).sum())
    if exact:
        m = solve_milp(L, g, BH, max(BI-buf, 0.0), rho)
        a = m.x.reshape(-1, 3).argmax(1) if m.x is not None else X.argmax(1); ip = float(L[np.arange(len(a)), a].sum())
    else:
        a = X.argmax(1); a[((X > 1e-6) & (X < 1-1e-6)).any(1)] = 0; ip = float(L[np.arange(len(a)), a].sum())
    return dict(a=a, lamH=float(du[0]), lamI=float(du[1]), mu=float(du[2]) if len(du) > 2 else 0.0, buffer=buf,
                relaxed=relaxed, lp=float(r.fun), ip=ip, frac=frac)

def review_threshold(cH, cI, lamI, lamH=0.0, p_dd=0.0):
    """Youden index above which review can beat both automated actions for some order (Proposition 2, Corollary):
    J = q+ + q- - 1 > (cH + lamH) / ((cI + lamI)(1 - p_dd)); returns the symmetric accuracy (1 + J*)/2."""
    J = (cH + lamH)/((cI + lamI)*(1 - p_dd)); return (1 + J)/2

def priced_vor(L, g, lamH, lamI):
    return np.minimum(L[:, 0], L[:, 1] + lamI) - (L[:, 2] + lamH + lamI*g)

# ------------------------------------------------------------------ heuristics
def greedy_fill(a, L, g, cap):
    a = a.copy(); rem = cap - g[a == 2].sum()
    cand = np.where((a == 0) & (L[:, 1] < L[:, 0]))[0]; cand = cand[np.argsort(-(L[cand, 0]-L[cand, 1]))]
    a[cand[:int(max(np.floor(rem), 0))]] = 1; return a

def review_by_score(score, L, g, BH, BI, only_positive=False, check_capacity=True):
    a = np.zeros(len(score), int); order = np.argsort(-score, kind="stable")
    if only_positive: order = order[score[order] > 0]
    ok = np.arange(len(order)) < int(BH)
    if check_capacity: ok &= np.cumsum(g[order]) <= BI + 1e-9
    a[order[ok]] = 2; return greedy_fill(a, L, g, BI)

def assign(name, d, L, g, BH, BI, cfg, st):
    p, u, E = d.p.values, d.u.values, d.E.values; n = len(d); a0 = np.zeros(n, int)
    vor = np.minimum(L[:, 0], L[:, 1]) - L[:, 2]
    if name == "Predict-all (p>0.5)":
        a = a0.copy(); i = np.where(p > 0.5)[0]; a[i[np.argsort(-p[i])][:int(BI)]] = 1; return a
    if name == "Cost threshold (no review)": return greedy_fill(a0, L, g, BI)
    if name == "Probability-margin review (|p-0.5|)": return review_by_score(-np.abs(p-0.5), L, g, BH, BI)
    if name == "Epistemic-uncertainty review (u)": return review_by_score(u, L, g, BH, BI)
    if name == "Highest-risk review (p)": return review_by_score(p, L, g, BH, BI)
    if name == "Exposure review (E)": return review_by_score(E, L, g, BH, BI)
    if name == "Order-value review (price)": return review_by_score(d.price.values, L, g, BH, BI)
    if name == "Risk x exposure review (pE)": return review_by_score(p*E, L, g, BH, BI)
    if name == "Value-of-review sequential (VoR)": return review_by_score(vor, L, g, BH, BI, only_positive=True)
    if name == "Decoupled: reserved share":
        r = cfg.get("reserve_share", 0.5)
        a = review_by_score(vor, L, g, BH, BI, only_positive=True, check_capacity=False)
        return _reserved(a, L, BI, r)
    if name == "Decoupled: review-then-fill":
        a = review_by_score(vor, L, g, BH, BI, only_positive=True, check_capacity=False); a[a == 1] = 0; return a   # AI fill at execution
    if name == "Decoupled DAP, reviewer-first execution":
        return dap(L, np.zeros(n), BH, BI, exact=True)["a"]
    if name == "DAP index rule (rolling prices)":
        lH, lI = st.get("lam_roll", (0.0, 0.0))
        adj = L + np.c_[np.zeros(n), lI*np.ones(n), lH + lI*g]; a = adj.argmin(1); h = np.where(a == 2)[0]
        if len(h) > BH: a[h[np.argsort(-vor[h])[int(BH):]]] = 0
        ai = np.where(a == 1)[0]; room = int(max(np.floor(BI - g[a == 2].sum()), 0))
        if len(ai) > room: a[ai[np.argsort(-(L[ai, 0]-L[ai, 1]))[room:]]] = 0
        return a
    if name == "DAP (proposed)":
        o = dap(L, g, BH, BI, rho=st.get("rho"), z=cfg["z"], exact=cfg.get("exact", True)); st["dap"] = o; return o["a"]
    raise ValueError(name)

def _reserved(a_rev, L, BI, r):
    a = np.where(a_rev == 2, 2, 0)
    cand = np.where((a == 0) & (L[:, 1] < L[:, 0]))[0]; cand = cand[np.argsort(-(L[cand, 0]-L[cand, 1]))]
    a[cand[:int(np.floor((1-r)*BI))]] = 1; return a

EXEC_RULE = {"Decoupled: review-then-fill": "fill_after", "Decoupled DAP, reviewer-first execution": "reviewer_first"}

# ------------------------------------------------------------------ simulation
def execute(a, d, plan, truth, BI, U, rule="ai_first"):
    """plan: planner quantities dict(L, p, qp, qn); truth: dict(qp, qn, delta (array), cI, cH, anchor_w).
    U: (S, n) uniforms shared across policies. Returns per-draw losses and execution statistics."""
    y, E = d.late.values, d.E.values; n = len(a); S = U.shape[0]
    qy = np.where(y == 1, truth["qp"], 1-truth["qn"])
    if truth["anchor_w"] > 0: qy = sigm(truth["anchor_w"]*logit(plan["p"]) + (1-truth["anchor_w"])*logit(qy))
    rec = (U < qy) & (a == 2)
    L = plan["L"]; save_ai = L[:, 0]-L[:, 1]
    pq = plan["p"]*plan["qp"]; post = pq/np.maximum(pq + (1-plan["p"])*(1-plan["qn"]), 1e-12)
    save_rec = post*plan["delta"]*E - plan["cI"]
    ai = np.where(a == 1)[0]; cap = int(BI); ex = np.zeros((S, n), bool)
    byE = np.argsort(-E)
    for s in range(S):
        r = byE[rec[s, byE]]
        if rule == "ai_first":
            ex[s, ai[:cap]] = True; ex[s, r[:max(cap-min(len(ai), cap), 0)]] = True
        elif rule == "reviewer_first":
            k = min(len(r), cap); ex[s, r[:k]] = True
            ai_s = ai[np.argsort(-save_ai[ai])]; ex[s, ai_s[:cap-k]] = True
        elif rule == "fill_after":
            k = min(len(r), cap); ex[s, r[:k]] = True
            cand = np.where((a == 0) & (save_ai > 0))[0]; cand = cand[np.argsort(-save_ai[cand])]; ex[s, cand[:cap-k]] = True
        elif rule == "fill_idle":                       # AI-first, then recommendations, then idle slots to unassigned AI candidates
            ex[s, ai[:cap]] = True; ex[s, r[:max(cap-min(len(ai), cap), 0)]] = True
            room = cap - int(ex[s].sum())
            if room > 0:
                cand = np.where((a == 0) & (save_ai > 0))[0]; cand = cand[np.argsort(-save_ai[cand])]; ex[s, cand[:room]] = True
        elif rule == "value_ranked":
            req = np.r_[ai, r]; val = np.r_[save_ai[ai], save_rec[r]]; ex[s, req[np.argsort(-val)][:cap]] = True
        else: raise ValueError(rule)
    dl = truth["delta"]; cI, cH = truth["cI"], truth["cH"]
    exec_loss = cI + y*(1-dl)*E; base = y*E
    loss_draw = (np.where(ex, exec_loss, base) + cH*(a == 2)).sum(1)
    unl = ex | rec                                         # every recommendation executed (AI requests as executed)
    loss_unl = (np.where(unl, exec_loss, base) + cH*(a == 2)).sum(1)
    nrec = rec.sum(1); nex_rec = (ex & rec).sum(1); auto = a != 2
    err = ((a == 0) & (y == 1)) | ((a == 1) & (y == 0))
    return dict(loss=loss_draw.mean(), loss_sd=loss_draw.std(ddof=1), loss_unlimited=loss_unl.mean(), rec=nrec.mean(),
                denied=(nrec-nex_rec).mean(), rationed_share=(nrec > nex_rec).mean(), used=ex.sum(1).mean(),
                auto_err=err[auto].sum(), n_auto=auto.sum(), loss_draws=loss_draw)

def oracle_assign(d, truth, cfg, BH, BI):
    y, E = d.late.values, d.E.values; cI, cH, dl = truth["cI"], truth["cH"], truth["delta"]
    qp = truth["qp"]; qn = truth["qn"]
    R = np.c_[y*E, cI + y*(1-dl)*E, cH + y*(qp*(cI + (1-dl)*E) + (1-qp)*E) + (1-y)*(1-qn)*cI]
    go = np.where(y == 1, qp, 1-qn)
    return dap(R, go, BH, BI, exact=True)["a"]

def make_truth(d, cfg, truth_over, u_ref, seed=0):
    t = {**TRUTH_DEFAULT, **(truth_over or {})}
    qbp = cfg["qbar_pos"] if t["qbar_pos"] is None else t["qbar_pos"]; qbn = cfg["qbar_neg"] if t["qbar_neg"] is None else t["qbar_neg"]
    kap = cfg["kappa"] if t["kappa"] is None else t["kappa"]
    qp, qn = accuracies(d.u.values, u_ref, qbp, qbn, kap)
    dl = cfg["delta"] if t["delta"] is None else t["delta"]
    if t["delta_het"]:                       # order-specific effect ~ Beta with mean dl and concentration 4, fixed per order
        from scipy.stats import beta as _beta
        h = pd.util.hash_pandas_object(d.order_id, index=False).values
        u01 = (h % 1_000_003 + 0.5)/1_000_003
        dl_i = _beta.ppf(u01, 4*dl, 4*(1-dl))
    elif t["delta_slack"] > 0:               # informative effect: lower when little slack remains (same mean, range dl +/- w)
        sl = d.d_slack_at_handoff.values.astype(float); rk = pd.Series(sl).rank(pct=True).fillna(0.5).values
        dl_i = np.clip(dl - t["delta_slack"] + 2*t["delta_slack"]*rk, 0.0, 1.0)
    else: dl_i = np.full(len(d), dl)
    return dict(qp=qp, qn=qn, delta=dl_i, cI=cfg["cI"] if t["cI"] is None else t["cI"], cH=cfg["cH"] if t["cH"] is None else t["cH"],
                anchor_w=t["anchor_w"])

def run_fold(T, cfg, truth_over=None, policies=POLICIES, rule=None, seed=11, with_oracle=True, keep_draws=False):
    """T: DataFrame of test orders for one fold with columns p, u, late, E-inputs, day, order_id; plus attr u_ref."""
    u_ref = T.attrs["u_ref"]; rng = np.random.default_rng(seed); recs, diag = [], []; lam_hist = []
    for day, d in T.groupby("day", sort=True):
        d = d.copy(); d["E"] = exposure(d, cfg); n = len(d); BH, BI = np.floor(cfg["bH"]*n), np.floor(cfg["bI"]*n)
        qp, qn = accuracies(d.u.values, u_ref, cfg["qbar_pos"], cfg["qbar_neg"], cfg["kappa"])
        L, g = expected_losses(d.p.values, d.E.values, qp, qn, cfg)
        truth = make_truth(d, cfg, truth_over, u_ref)
        plan = dict(L=L, p=d.p.values, qp=qp, qn=qn, delta=cfg["delta"], cI=cfg["cI"])
        U = rng.random((cfg["S"], n))
        st = dict(rho=None if cfg["eps"] is None else np.c_[d.p.values-cfg["eps"], 1-d.p.values-cfg["eps"]],
                  lam_roll=(float(np.median([l[0] for l in lam_hist[-7:]])), float(np.median([l[1] for l in lam_hist[-7:]]))) if lam_hist else T.attrs.get("lam0", (0.0, 0.0)))
        for pol in policies:
            a = assign(pol, d, L, g, BH, BI, cfg, st)
            r_ = rule or EXEC_RULE.get(pol, "ai_first")
            if rule is not None and pol in EXEC_RULE: r_ = EXEC_RULE[pol]
            ex = execute(a, d, plan, truth, BI, U, r_)
            row = dict(day=str(day.date()), policy=pol, n=n, BH=BH, BI=BI, reviews=int((a == 2).sum()), ai_interv=int((a == 1).sum()),
                       planned_g=float(g[a == 2].sum()), late=int(d.late.sum()), **{k: v for k, v in ex.items() if k != "loss_draws"})
            if keep_draws: row["draws"] = ex["loss_draws"]
            recs.append(row)
        if "dap" in st:
            o = st["dap"]; lam_hist.append((o["lamH"], o["lamI"]))
            pv_ = priced_vor(L, g, o["lamH"], o["lamI"]); h = o["a"] == 2
            diag.append(dict(day=str(day.date()), n=n, lamH=o["lamH"], lamI=o["lamI"], mu=o["mu"], buffer=o["buffer"], relaxed=o["relaxed"],
                             lp=o["lp"], ip=o["ip"], frac=o["frac"], planned_g=float(g[h].sum()),
                             exp_rec_true=float(np.where(d.late.values[h] == 1, truth["qp"][h], 1-truth["qn"][h]).sum()),
                             med_p_rev=float(np.median(d.p.values[h])) if h.any() else np.nan,
                             med_E_rev=float(np.median(d.E.values[h])) if h.any() else np.nan,
                             share_pvor_pos=float((pv_[h] > 0).mean()) if h.any() else np.nan,
                             med_pdag=float(np.median((cfg["cI"]/(cfg["delta"]*d.E.values))[h])) if h.any() else np.nan,
                             med_pddag=float(np.median(((cfg["cI"]+o["lamI"])/(cfg["delta"]*d.E.values))[h])) if h.any() else np.nan))
        if with_oracle:
            a = oracle_assign(d, truth, cfg, BH, BI); ex = execute(a, d, plan, truth, BI, U, rule or "ai_first")
            row = dict(day=str(day.date()), policy="Oracle (knows outcome)", n=n, BH=BH, BI=BI, reviews=int((a == 2).sum()),
                       ai_interv=int((a == 1).sum()), planned_g=np.nan, late=int(d.late.sum()), **{k: v for k, v in ex.items() if k != "loss_draws"})
            if keep_draws: row["draws"] = ex["loss_draws"]
            recs.append(row)
        a = np.zeros(n, int); ex = execute(a, d, plan, truth, BI, U, "ai_first")
        row = dict(day=str(day.date()), policy="No action", n=n, BH=BH, BI=BI, reviews=0, ai_interv=0, planned_g=0.0, late=int(d.late.sum()),
                   **{k: v for k, v in ex.items() if k != "loss_draws"})
        if keep_draws: row["draws"] = ex["loss_draws"]
        recs.append(row)
    return pd.DataFrame(recs), pd.DataFrame(diag)

# ------------------------------------------------------------------ inference
def block_bootstrap_idx(n_days, B=1000, block=7, seed=0):
    """Moving-block bootstrap indices over an ordered sequence of days (weekly blocks)."""
    rng = np.random.default_rng(seed); nb = int(np.ceil(n_days/block)); starts = rng.integers(0, max(n_days-block+1, 1), (B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n_days]
    return idx

def compare(D, ref="DAP (proposed)", B=1000, block=7, seed=0, idx=None):
    """Relative loss of every policy vs ref, with weekly moving-block bootstrap CIs (shared indices)."""
    P = D.pivot_table(index="day", columns="policy", values="loss", aggfunc="sum").sort_index()
    if idx is None: idx = block_bootstrap_idx(len(P), B, block, seed)
    tot = P.sum(); rows = []
    boot = P.values[idx].sum(1)                                   # (B, policies)
    j = list(P.columns).index(ref)
    for k, pol in enumerate(P.columns):
        rel = (tot[pol]/tot[ref]-1)*100; bb = (boot[:, k]/boot[:, j]-1)*100
        lo, hi = np.percentile(bb, [2.5, 97.5])
        pval = 2*min((bb <= 0).mean(), (bb >= 0).mean()) if pol != ref else 1.0
        rows.append(dict(policy=pol, total_loss=tot[pol], rel_to_ref_pct=rel, ci_lo=lo, ci_hi=hi, p_boot=min(pval, 1.0)))
    out = pd.DataFrame(rows)
    na = tot["No action"]; out["loss_reduction_vs_no_action_pct"] = (1-out.total_loss/na)*100
    return out.sort_values("rel_to_ref_pct")

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m-r)*p[i]); adj[i] = min(run, 1.0)
    return adj
