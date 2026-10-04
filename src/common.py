"""Shared paths and settings. Run every script from the repository root."""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
DATA = os.environ.get("OLIST_DIR", os.path.join(ROOT, "data", "olist"))
WORK = os.path.join(ROOT, "work")          # intermediate parquet files
RES = os.path.join(ROOT, "results")        # tables reported in the paper
FIG = os.path.join(ROOT, "figures")
for d in (WORK, RES, FIG): os.makedirs(d, exist_ok=True)
os.environ["OLIST_DIR"] = DATA
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")   # for joblib/loky workers
if SRC not in sys.path: sys.path.insert(0, SRC)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 2)))

RULE = json.load(open(os.path.join(ROOT, "config", "framing_rule.json")))
DEV_FOLDS = RULE["folds"]["development"]
CONF_FOLDS = RULE["folds"]["confirmatory"]
EVENTS = {"Black Friday (20-30 Nov 2017)": ("2017-11-20", "2017-12-01"),
          "Peak lateness (15 Feb-31 Mar 2018)": ("2018-02-15", "2018-04-01"),
          "Truck strike and recovery (21 May-10 Jun 2018)": ("2018-05-21", "2018-06-11")}

def w(name): return os.path.join(WORK, name)
def r(name): return os.path.join(RES, name)
def f(name): return os.path.join(FIG, name)
