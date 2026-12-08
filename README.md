# Capacity-coupled human–AI decision authority for e-commerce late deliveries

Reproducible code for the manuscript *"Human-in-the-Loop Decision Support for E-Commerce Delivery Delays: Allocating AI Autonomy, Human Review, and Intervention Capacity"*.

The pipeline builds features known at carrier hand-off from the public Olist dataset and fits three predictors over fourteen monthly walk-forward folds. It then evaluates the Decision-Authority Program (DAP) against thirteen deployable capacity-aware policies in a semi-synthetic simulation of reviews and interventions, and writes every table and figure reported in the paper.

## 1. Data

Download the *Brazilian E-Commerce Public Dataset by Olist* from Kaggle (`olistbr/brazilian-ecommerce`, licence CC BY-NC-SA 4.0). Then either:
- extract the CSV files into `data/olist/`, or
- place the downloaded `archive.zip` in `data/`.

Alternatively, set the environment variable `OLIST_DIR` to a folder containing the CSVs. The data are not redistributed here.

## 2. Environment

Python 3.12. Install the pinned packages:

```
pip install -r requirements.txt
```

No GPU is required. A full run takes roughly 80–120 minutes on a 12-core laptop (step 9 alone about 35 minutes). Set `N_JOBS` to control parallelism; the default is the number of CPU cores minus 2.

## 3. Run

```
python run_all.py                 # all steps
python run_all.py --from s05      # resume from a step
python run_all.py --only s09      # one step
python scripts/s09_additional.py grid asym    # selected sections of step 9
```

| Step | Script | Produces |
|---|---|---|
| 1 | `scripts/s01_features.py` | `work/features_v3*.parquet`, `results/leakage_audit.json`, weekly and monthly descriptive series |
| 2 | `scripts/s02_fit_folds.py` | `work/v3_scored.parquet` (3 predictors × 14 folds) |
| 3 | `scripts/s03_calibration.py` | Level corrections, in-sample diagnostic, `results/v3_pred_metrics_*.csv` |
| 4 | `scripts/s04_dev_selection.py` | Pipeline choice on the development folds: `results/v3_dev_selection.csv`, `results/v3_selected.json` |
| 5 | `scripts/s05_main.py` | Confirmatory comparison, `results/v3_framing_decision.json`, Monte Carlo error, per-fold and event-period results, secondary settings, worked example, order-level assignments |
| 6 | `scripts/s06_robustness.py` | Planner–simulator mismatch, review cost × reviewer accuracy grid, exposure composition, 4 × 4 budget grid, risk constraint, calibration dose–response |
| 7 | `scripts/s07_sensitivity.py` | Never-delivered-as-late refit; slack-extrapolation check |
| 9 | `scripts/s09_additional.py` | Month-level inference and block lengths, calibration windows, development-fold table, setting correlations, reviewer grids for three planners, asymmetric reviewers, buffer sweep, execution-time fill, scenario parameters, informative intervention effect, conservative planner, outcome-consistent sample, exclusion of orders already late at hand-off, calibration spread experiment, calibration by exposure decile, 90-day intercept window, value-of-review shares, shadow prices by planner, per-policy pipeline selection (`results/v5_*.csv`) |
| 8 | `scripts/s08_figures.py` | `figures/Figure_1`–`Figure_7` as SVG, EPS and PDF (pure vector, exactly 17.5 cm wide) and PNG and TIFF (600 dpi); every SVG is validated by `plotstyle.check_svg` (valid XML, text converted to outlines, no embedded raster images, no transparency, no time stamp) and the result is written to `figures/svg_check.csv` |

### Regenerating the figures only (no data download needed)

Step 8 reads only the CSV/JSON files in `results/`. To rebuild Figures 1–7 from the reference results without rerunning the pipeline:

```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p results && cp results_reference/* results/        # Windows: mkdir results & copy results_reference\* results\
python run_all.py --only s08                              # or: python scripts/s08_figures.py
```

The figures are written to `figures/` and the SVG checks to `figures/svg_check.csv`.

Manuscript tables and their source files:

| Table | Source |
|---|---|
| 2 (worked example) | `v3_worked_example.json`, `v3_shadow_by_calibration.csv` |
| 3 (predictive performance) | `v3_pred_metrics_pooled.csv` |
| 4 (main comparison) | `v3_table_main.csv`, `v5_month_level.csv`, `v5_outcome_consistent.csv` |
| 5 (budget grid) | `v3_grid_table.csv` |
| A1 (development folds) | `v5_dev_table.csv` |
| A2 (calibration windows) | `v5_calibration_windows.csv` |
| A3 (sensitivity) | `v5_month_level.csv`, `v5_buffer.csv`, `v5_fill_idle.csv`, `v5_scenario.csv`, `v5_exclude_known_late.csv` |
| A4 (capacity use) | `v3_table_main.csv` |
| A5 (settings) | `v3_secondary_settings.csv`, `v5_long_window.csv`, `v5_per_policy_selection.csv` |
| A6 (mismatch) | `v3_robustness.csv`, `v5_scenario.csv`, `v5_combined_mismatch.csv`, `v5_conservative_planner.csv` |

## 4. Protocol

`config/framing_rule.json` records the evaluation protocol and carries the time stamp at which it was written (`written_at`), before any confirmatory-fold decision result was computed:
- the fold definitions;
- the base parameters;
- the pipeline-selection rule (development folds only);
- the primary comparison;
- the rule that decides the paper's framing.

Step 5 applies the rule and writes `results/v3_framing_decision.json`. The time stamp is part of the file and is not an independent registration. The analyses of step 9 were specified after the confirmatory comparison and are reported in the paper as sensitivity or diagnostic analyses.

## 5. Code layout

| Module | Content |
|---|---|
| `src/build_features.py` | Hand-off-time features. The outcome is revealed at min(delivery, promised date + 1 day); history rates use only outcomes revealed before hand-off; approval-after-hand-off anomalies are set to missing |
| `src/predictive_v3.py` | Walk-forward folds, outcome-independent label rule, logistic regression, random forest and LightGBM with own-model uncertainty, Platt or isotonic calibration, daily intercept update and EM prior adjustment |
| `src/decision_v3.py` | DAP (LP duals plus the buffered 0–1 program solved with HiGHS), priced value of review, Corollary 1 threshold, all baselines, simulator with separate planner and truth parameters (including the slack-dependent intervention effect and the anchored reviewer), execution rules (AI-first, reviewer-first, value-ranked, execution-time fill), moving-block bootstrap, Holm adjustment |
| `src/run_v3.py` | Parallel runner over folds |
| `src/common.py` | Paths and settings |
| `src/plotstyle.py` | Figure style and export (17.5 cm width, Okabe-Ito palette, no transparency) |

## 6. Reference results

`results_reference/` contains the result files reported in the manuscript, for comparison with a fresh run.

## 7. Seeds

Model seed 7. Reviewer-draw seed 11 + fold index (common random numbers across policies). Bootstrap seed 0; month-cluster bootstrap seed 0. Results are deterministic for a given package set. Different versions of scikit-learn, LightGBM or HiGHS may change the last decimal places.

## 8. Licence

Choose and add a licence file before publishing the repository (for example MIT for the code). The Olist data keep their CC BY-NC-SA 4.0 licence.

## 9. Revision history

- **Revision 1 (D3AI minor revision, December 2026).** `scripts/s08_figures.py` only: Figure 1 cites Equations (1a)–(1c); the Figure 3a label and the Figure 3b legend no longer overlap the data; the Figure 4b y-range is extended so the legend clears the July 2018 point; the Figure 5 legend gives the median shadow price to two decimals (11.45 BRL), as in Table 2 and the text; the Figure 6c title gives the unit of the review cost. No data, model, simulation or table output changed.
