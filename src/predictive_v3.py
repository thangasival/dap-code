"""Walk-forward predictive layer (v3).

Label availability: an order's outcome is used at time T only if its promised date + 1 day <= T.
At that point the outcome is known with certainty (delivered on time, or not delivered by the promised
date -> late), and the selection depends only on a feature known at hand-off, not on the outcome.
"""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression

SEED = 7
NUM = ['n_items', 'n_sellers', 'n_products', 'price', 'freight', 'weight_g', 'vol_cm3', 'photos', 'desc_len', 'installments',
       'pay_value', 'dist_km', 'same_state', 'h_purchase_to_approve', 'h_approve_to_carrier', 'd_promised_lead',
       'd_slack_at_handoff', 'h_handoff_vs_limit', 'purchase_dow', 'handoff_dow', 'handoff_hour', 'purchase_month',
       'seller_past_n', 'seller_past_late', 'route_past_n', 'route_past_late', 'cstate_past_n', 'cstate_past_late', 'load_7d']
CAT = ['seller_state', 'customer_state', 'cat', 'pay_type']
EMBARGO, VAL_DAYS = 31, 45
FOLD_STARTS = pd.date_range("2017-07-01", "2018-08-01", freq="MS")
DEV_FOLDS = [str(t.date()) for t in FOLD_STARTS[:4]]          # 2017-07 .. 2017-10: development (pipeline choice)
MODELS = ["lr", "rf", "gbm"]
LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=50, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, n_estimators=600, verbose=-1)

def logit(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def sigm(z): return 1/(1+np.exp(-z))

def prep(F):
    F = F.copy(); F["t_known"] = F.order_estimated_delivery_date.dt.normalize() + pd.Timedelta(days=1)
    F["day"] = F.t_dec.dt.floor("D"); return F

def fold_windows(T):
    T = pd.Timestamp(T); v0 = T - pd.Timedelta(days=EMBARGO+VAL_DAYS); v1 = T - pd.Timedelta(days=EMBARGO)
    return dict(train=(pd.Timestamp("2017-01-01"), v0), val=(v0, v1), embargo=(v1, T), test=(T, T + pd.offsets.MonthBegin(1)))

def _calibrator(method, p, y):
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1-1e-4).fit(p, y); return iso.predict
    lr = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y); return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]

def fit_fold(F, T, seed=SEED):
    """Fit three models on the training window, calibrate on validation, score validation + embargo + test.
    Returns a long DataFrame of scored orders (one row per order x model) and fold metadata."""
    W = fold_windows(T); T = pd.Timestamp(T)
    known = F.t_known <= T
    tr = F[(F.t_dec >= W["train"][0]) & (F.t_dec < W["train"][1]) & known].reset_index(drop=True)
    va = F[(F.t_dec >= W["val"][0]) & (F.t_dec < W["val"][1]) & known].reset_index(drop=True)
    sc = F[(F.t_dec >= W["val"][0]) & (F.t_dec < W["test"][1])].reset_index(drop=True)      # all orders to score
    cats = {c: tr[c].astype("category").cat.categories for c in CAT}
    def X(df):
        Z = df[NUM+CAT].copy()
        for c in CAT: Z[c] = pd.Categorical(Z[c], categories=cats[c])
        return Z
    def Zc(df):
        Z = df[NUM].fillna(-1).copy()
        for c in CAT: Z[c] = X(df)[c].cat.codes
        return Z
    ytr = tr.late.values; raw, unc = {}, {}
    ct = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
                            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT)])
    rng = np.random.default_rng(seed)
    # logistic regression + 5 bootstrap refits for uncertainty
    lr = make_pipeline(ct, LogisticRegression(max_iter=2000, C=0.5)).fit(tr[NUM+CAT], ytr)
    raw["lr"] = lr.predict_proba(sc[NUM+CAT])[:, 1]; bs = []
    for b in range(5):
        ib = rng.integers(0, len(tr), len(tr))
        m = make_pipeline(ColumnTransformer(ct.transformers), LogisticRegression(max_iter=2000, C=0.5)).fit(tr[NUM+CAT].iloc[ib], ytr[ib])
        bs.append(m.predict_proba(sc[NUM+CAT])[:, 1])
    unc["lr"] = np.std(bs, 0)
    # random forest; uncertainty = between-tree standard deviation
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=seed).fit(Zc(tr), ytr)
    Zs = Zc(sc).values; raw["rf"] = rf.predict_proba(Zs)[:, 1]
    unc["rf"] = np.std(np.stack([t.predict_proba(Zs)[:, 1] for t in rf.estimators_]), 0)
    # LightGBM + 5 bootstrap refits
    gbm = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed).fit(X(tr), ytr); Xs = X(sc)
    raw["gbm"] = gbm.predict_proba(Xs)[:, 1]; bs = []
    for b in range(5):
        ib = rng.integers(0, len(tr), len(tr))
        bs.append(lgb.LGBMClassifier(**{**LGB_PARAMS, "random_state": seed+b+1}).fit(X(tr).iloc[ib], ytr[ib]).predict_proba(Xs)[:, 1])
    unc["gbm"] = np.std(bs, 0)
    # calibration on validation (two-fold cross-fitted Brier chooses Platt vs isotonic)
    is_va = ((sc.t_dec < W["val"][1]) & (sc.t_known <= T)).values
    yv = sc.late.values[is_va]; folds = np.arange(is_va.sum()) % 2; meta = {}
    out = []
    for m in MODELS:
        pv = raw[m][is_va]; best = None
        for method in ("isotonic", "platt"):
            pcv = np.zeros_like(pv)
            for f in (0, 1):
                g = _calibrator(method, pv[folds != f], yv[folds != f]); pcv[folds == f] = g(pv[folds == f])
            b = np.mean((pcv - yv)**2)
            if best is None or b < best[0]: best = (b, method, pcv)
        g = _calibrator(best[1], pv, yv); p = np.clip(g(raw[m]), 1e-4, 1-1e-4)
        u_ref = np.quantile(unc[m][is_va], 0.9)
        meta[m] = dict(method=best[1], val_brier_cf=float(best[0]), sq_err_cf=(best[2]-yv)**2, u_ref=float(u_ref),
                       base_rate_val=float(yv.mean()), mean_p_val=float(p[is_va].mean()))
        out.append(pd.DataFrame(dict(order_id=sc.order_id.values, model=m, p=p, raw=raw[m], u=unc[m])))
    S = pd.concat(out, ignore_index=True)
    S = S.merge(sc[["order_id", "t_dec", "t_known", "day", "late", "price", "freight", "pm"]], on="order_id", how="left")
    S["fold"] = str(T.date()); S["role"] = np.select([S.t_dec < W["val"][1], S.t_dec < T], ["val", "embargo"], "test")
    return S, dict(fold=str(T.date()), windows={k: [str(a.date()), str(b.date())] for k, (a, b) in W.items()},
                   n_train=len(tr), n_val=int(is_va.sum()), models={m: {k: v for k, v in meta[m].items() if k != "sq_err_cf"} for m in MODELS},
                   brier_diff=meta)

# ---------------- deployable level corrections (use only information available before each day) -------------
def level_correct(S, method, window_days=28, em_days=7, prior=None):
    """S: scored rows for ONE fold and ONE model (val+embargo+test). Returns corrected p for test rows (daily).
    'riu'  : recent intercept update -- daily intercept shift b fitted by max likelihood on orders whose label
             became known (promised date + 1 <= day) during the previous `window_days`.
    'em'   : Saerens-Latinne-Decaestecker EM prior adjustment using unlabelled predictions of the previous
             `em_days` of hand-offs (current-day orders included), with the validation base rate as source prior."""
    S = S.sort_values("t_dec"); te = S[S.role == "test"]; out = pd.Series(te.p.values, index=te.index)
    if method == "none": return out
    days = np.sort(te.day.unique())
    for d in days:
        idx = te.index[te.day == d]; p0 = te.loc[idx, "p"].values
        if method == "riu":
            h = S[(S.t_known <= d) & (S.t_known > d - pd.Timedelta(days=window_days)) & (S.t_dec < d)]
            if len(h) < 200: continue
            z, y = logit(h.p.values), h.late.values; b = 0.0
            for _ in range(25):
                q = sigm(z + b); g = np.sum(y - q); H = np.sum(q*(1-q)) + 1e-9; b += g/H
                if abs(g/H) < 1e-6: break
            out.loc[idx] = sigm(logit(p0) + b)
        elif method == "em":
            u = S[(S.t_dec >= d - pd.Timedelta(days=em_days)) & (S.t_dec < d + pd.Timedelta(days=1))].p.values
            pi0 = prior; pi = pi0
            for _ in range(100):
                a = (pi/pi0)*u; q = a/(a + ((1-pi)/(1-pi0))*(1-u)); new = q.mean()
                if abs(new-pi) < 1e-7: break
                pi = new
            a = (pi/pi0)*p0; out.loc[idx] = a/(a + ((1-pi)/(1-pi0))*(1-p0))
    return out.clip(1e-4, 1-1e-4)
