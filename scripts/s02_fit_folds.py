"""Step 2: fit, calibrate and score the three predictors on all fourteen walk-forward folds."""
import os, sys, json, time, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")
import pandas as pd
from common import w, r
import predictive_v3 as pv

def run(features="features_v3.parquet", folds=None, models_out="v3_scored.parquet", meta_out="v3_fold_meta.json"):
    F = pv.prep(pd.read_parquet(w(features))); SS, MET = [], []
    for T in (folds or pv.FOLD_STARTS):
        t0 = time.time(); S, meta = pv.fit_fold(F, T); SS.append(S)
        meta.pop("brier_diff", None); MET.append(meta)
        print(meta["fold"], meta["n_train"], meta["n_val"], {m: meta["models"][m]["method"] for m in pv.MODELS}, f"{time.time()-t0:.0f}s", flush=True)
    pd.concat(SS, ignore_index=True).to_parquet(w(models_out)); json.dump(MET, open(w(meta_out), "w"), indent=1)

if __name__ == "__main__":
    run()
