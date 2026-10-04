"""Step 4: choose predictor x level correction and the reserved share on the DEVELOPMENT folds only."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from common import w, r, DEV_FOLDS, N_JOBS
import predictive_v3 as pv, decision_v3 as dv, run_v3 as rv

def frames():
    PRED = pd.read_parquet(w("v3_pred.parquet")); F = pv.prep(pd.read_parquet(w("features_v3.parquet")))
    Fk = F[["order_id", "late", "price", "freight", "day", "t_dec", "pm", "d_promised_lead", "d_slack_at_handoff", "undelivered"]]
    return PRED, Fk

if __name__ == "__main__":
    PRED, Fk = frames(); sel = []
    for m in pv.MODELS:
        for c in ["none", "riu", "em"]:
            D, _ = rv.run_config(PRED, Fk, DEV_FOLDS, m, c, dv.BASE, policies=["DAP (proposed)", "Risk x exposure review (pE)"], with_oracle=False, n_jobs=N_JOBS)
            tot = D.groupby("policy").loss.sum()
            sel.append(dict(model=m, corr=c, dap_loss=tot["DAP (proposed)"], noaction=tot["No action"], pe_loss=tot["Risk x exposure review (pE)"]))
    SEL = pd.DataFrame(sel); SEL["dap_red_pct"] = (1-SEL.dap_loss/SEL.noaction)*100; SEL["pe_vs_dap_pct"] = (SEL.pe_loss/SEL.dap_loss-1)*100
    SEL.to_csv(r("v3_dev_selection.csv"), index=False); best = SEL.loc[SEL.dap_loss.idxmin()]
    rr = []
    for share in [0.25, 0.5, 0.75]:
        D, _ = rv.run_config(PRED, Fk, DEV_FOLDS, best.model, best["corr"], {**dv.BASE, "reserve_share": share}, policies=["Decoupled: reserved share"], with_oracle=False, n_jobs=N_JOBS)
        rr.append((share, D[D.policy == "Decoupled: reserved share"].loss.sum()))
    out = dict(model=best.model, corr=best["corr"], reserve_share=min(rr, key=lambda x: x[1])[0])
    json.dump(out, open(r("v3_selected.json"), "w")); print(SEL.round(2).to_string()); print("selected:", out)
