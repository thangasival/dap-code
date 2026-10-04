"""Run the full pipeline: python run_all.py [--from s03] [--only s05]

Step s09 (additional analyses) runs before s08 because the figures use its results."""
import argparse, subprocess, sys, os, time
STEPS = ["s01_features", "s02_fit_folds", "s03_calibration", "s04_dev_selection", "s05_main", "s06_robustness", "s07_sensitivity", "s09_additional", "s08_figures"]
ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="start", default=None); ap.add_argument("--only", default=None); a = ap.parse_args()
steps = [s for s in STEPS if a.only and s.startswith(a.only)] if a.only else STEPS[[i for i, s in enumerate(STEPS) if a.start and s.startswith(a.start)][0]:] if a.start else STEPS
here = os.path.dirname(os.path.abspath(__file__))
for s in steps:
    t0 = time.time(); print(f"== {s}", flush=True)
    rc = subprocess.call([sys.executable, os.path.join(here, "scripts", s + ".py")], cwd=here)
    if rc: sys.exit(f"{s} failed with exit code {rc}")
    print(f"== {s} done in {time.time()-t0:.0f}s", flush=True)
