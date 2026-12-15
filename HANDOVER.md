# Handover — AI Bubble Contagion Dashboard

_Last updated: 2026-12-15. Data through 2026-12-14._

## 1. Purpose

Test the thesis that AI-related equities move as one synchronized theme
(contagion, ETF concentration, speculative momentum), and turn that into
machine-learning signals:

- a **supervised classifier** that estimates the probability of a near-term
  semiconductor stress event, validated walk-forward, and
- an **unsupervised regime model** that labels market periods by their
  synchronization, volatility and trend.

It is a research and portfolio project. It is not a trading system or investment advice.

## 2. Current state

| Area | Status |
|---|---|
| Data pipeline (yfinance → returns → analysis) | Working, single command |
| Rule-based bubble score | Fixed: no look-ahead (expanding percentiles) |
| ML features + stress-event classifier | Working, walk-forward validated, **weak results** (see §6) |
| Market regime model (GMM) | Working, descriptive |
| Streamlit dashboard | Original sections + new ML sections; renders without errors |
| Tests | None |
| Git | **Nothing from this round is committed.** Last commit is `d54b361 Phase 1` |

Changes made in this round, all uncommitted:
- `src/paths.py`: every path is resolved from the repo root, so scripts and the dashboard run from any directory.
- `run_pipeline.py`: one command runs all 9 steps. Plots are saved to `figures/` instead of opening `plt.show()` windows.
- `bubble_score.py`: the look-ahead in the percentile ranks is removed.
- New ML modules: `src/features.py`, `src/drawdown_model.py` and `src/regime_model.py`.
- ML sections added to `dashboard/app.py`.
- `requirements.txt`: `joblib` added; the unused `vaderSentiment` removed.
- `.gitignore`: `figures/` and `models/` added.
- `README.md`: updated.

## 3. How to run

```bash
pip install -r requirements.txt
python run_pipeline.py                  # download prices + everything (~1–2 min)
python run_pipeline.py --skip-download  # reuse data/raw/stock_prices.csv (~12 s)
streamlit run dashboard/app.py
```

Each module also runs on its own: `python src/<module>.py`.

## 4. Architecture and data flow

```
data_collection.py ──► data/raw/stock_prices.csv  (11 tickers, 2020-01 → today; gitignored)
        │
        ├─► correlation_engine.py ──► processed/daily_returns.csv  (starts 2023-09: ARM listing + dropna)
        │       ├─► heatmap_analysis.py     ──► processed/correlation_matrix.csv, figures/
        │       ├─► rolling_correlation.py  ──► figures/
        │       ├─► event_analysis.py       ──► figures/ (NVDA +5% shock days)
        │       └─► bubble_score.py         ──► processed/bubble_scores.csv
        │
        └─► features.py (raw prices, 2020+, 9 tickers) ──► processed/ml_features.csv
                ├─► drawdown_model.py ──► processed/ml_predictions.csv, ml_metrics.json,
                │                          ml_feature_importance.csv, models/drawdown_*.joblib
                └─► regime_model.py   ──► processed/market_regimes.csv, models/regime_gmm.joblib

dashboard/app.py reads everything in data/processed/.
```

**Important:** the ML code reads the *raw prices*, not `daily_returns.csv`.
That file only starts in Sept 2023, because `dropna()` removes every day
before ARM listed. The ML universe leaves out ARM and PLTR (both listed
late) to keep the full history back to 2020. That is about 1,550 feature
rows instead of about 630.

## 5. ML design

### Features (`src/features.py`)
There are 18 features. Each one on date *t* uses only prices up to *t*.
- **Synchronization:** 30d correlations NVDA–AMD, SMH–SOXX, NVDA–SMH; 60d SMH–SPY;
  average pairwise 30d correlation of NVDA/AMD/AVGO/TSM; **absorption ratio**
  (the share of variance explained by the first principal component of 9 assets, 60d)
  and its 20-day change.
- **Momentum:** NVDA 5/20/60d log returns, SMH 20/60d, SMH vs SPY over 60d,
  SMH distance from its 200d MA, NVDA distance from its 50d MA.
- **Volatility/fragility:** SMH 20d volatility, 20d/60d volatility ratio, 60d beta to SPY.

### Target
`1` if SMH's lowest close over the next 20 trading days is at least 10%
below today's close. The base rate is about 19% overall, but it swings a lot by year:
2022 is 43%, 2023 is 0.4%, 2026 is 31%.

### Supervised models (`src/drawdown_model.py`)
- Logistic regression (standardized, C=0.1) and HistGradientBoosting
  (depth 3, 200 iterations, l2=1), compared against a **base-rate baseline**.
- **Walk-forward:** the first prediction comes after 504 training days (about 2 years).
  The models are retrained every 63 days on an expanding window. Training rows
  whose 20-day label window would overlap the test period are **purged**.
- Metrics: ROC AUC, PR AUC, Brier score, Brier skill vs the base rate, and the event
  rate in the top 20% of predictions.
- Permutation importance (drop in AUC) for gradient boosting, averaged over the test folds.
- The final models are refit on all labelled data and score the last 20 days,
  whose outcome isn't known yet (`split == "live"`).

### Regime model (`src/regime_model.py`)
A 3-component Gaussian mixture on the average semis correlation, absorption
ratio, SMH volatility and SMH 60d return. Each cluster is named from its profile:
the lowest-volatility one is "Calm / dispersed". Of the other two, the more
synchronized one is "Synchronized …" and the other is "High-volatility …",
with the suffix set by the average 60-day trend (rally / selloff / chop, band ±5%).

## 6. Results (honest)

Out-of-sample: 1,024 days, 2022-10-17 → 2026-11-13, actual event rate 16.1%.

| Model | ROC AUC | PR AUC | Brier | Brier skill vs base rate | Event rate in top 20% |
|---|---|---|---|---|---|
| Base rate | 0.245 | 0.117 | 0.142 | 0.000 | 3.2% |
| Logistic | 0.578 | 0.212 | 0.170 | **−0.199** | 20.0% |
| Gradient boosting | 0.609 | 0.202 | 0.171 | **−0.205** | 15.6% |

How to read this:
- Both models **rank** risky days a bit better than chance: AUC about 0.6, and PR AUC is
  roughly 1.3× the event rate.
- Both give **worse probabilities than just predicting the base rate** (negative
  Brier skill). The main cause is a regime shift. The first training windows
  (2020–22) are dominated by the 2022 bear market. In late 2022 the logistic model averaged
  68% predicted stress and gradient boosting 52%, while the real rate was 13%. In 2023 the
  models still averaged 11–19%, against a real rate of 0.4%.
- The baseline's AUC is below 0.5 because its rate moves against outcomes:
  it is highest right after 2022, when stress was lowest.
- **Latest reading (2026-12-14):** logistic **93%**, gradient boosting **4%**, base rate 19%.
  Current features are extreme: SMH 20d volatility is +4σ and NVDA's 60d return is −2.9σ.
  The logistic model extrapolates linearly far outside its training range, and the tree
  model can't extrapolate at all. **Neither number should be trusted.** The dashboard
  shows a warning for this.
- Top features (permutation importance): SMH 20d return, absorption ratio,
  SMH volatility, SMH–SPY correlation, SMH 60d return, NVDA–SMH correlation.
  That fits the contagion thesis, but the effect sizes are small.
- Regimes: Calm/dispersed has 1,109 days with a 12% next-20-day stress rate.
  Synchronized selloff has 259 days, mostly 2022, at 36%. High-volatility chop has
  180 days, mostly 2024–26, at 41%. The current regime is High-volatility chop.
- Rule-based bubble score on 2026-12-14: 39.3 ("Elevated synchronization").

**Decision taken:** hyperparameters and features were **not** tuned against the
walk-forward period. That would overfit the test set and hide the weakness above.

## 7. Limitations and known issues

1. **Small sample, few independent events.** About 1,500 labelled days, but stress
   episodes come in clusters, so there are only a handful of independent events.
   Expect noisy metrics.
2. **Overlapping labels.** Consecutive days share most of their 20-day window,
   so the metrics overstate the effective sample size.
3. **Calibration under regime shift.** This is the main reason for the negative Brier skill (see §6).
4. **The "best model" is picked using out-of-sample Brier**, which is mild selection
   on the test set. The gap is negligible here (0.170 vs 0.171).
5. **Single-asset target.** The target is SMH only. The −10% / 20-day threshold is arbitrary.
6. **The GMM is in-sample.** Past regime labels use the full history, so they are not
   a forecast. Cluster names come from a heuristic; check them again if the data changes.
7. **Survivorship and universe choice.** The tickers were hand-picked with hindsight
   (today's AI winners).
8. `daily_returns.csv` and the older dashboard sections still start in 2023-09 because of ARM.
9. On macOS, numpy's Accelerate backend emits spurious matmul RuntimeWarnings.
   They are filtered in `features.py` by message. Every output was checked and is finite.
10. Data comes from yfinance, which is unofficial and can rate-limit. The download
    step retries 3 times per ticker.
11. There are no automated tests.

## 8. Recommended next steps (in priority order)

1. **Fix calibration under regime shift:** try a rolling training window
   (for example the last 3 years) instead of expanding, and/or recalibrate in a nested
   time-series setup (`CalibratedClassifierCV` with `TimeSeriesSplit`, isotonic or sigmoid).
   Pick the setup with an *inner* validation split, not the walk-forward test.
2. **Add more history and more independent events:** extend to 2010+ using tickers
   that existed then (NVDA, AMD, AVGO, TSM, MSFT, SMH/SOXX, QQQ, SPY) to cover
   2011, 2015–16, 2018 and 2020 stress episodes.
3. **Make the target more robust:** report results across several thresholds and horizons
   (−5/−10/−15%, 10/20/40 days) and for an equal-weight semis basket, not only SMH.
4. **Report uncertainty:** block-bootstrap confidence intervals on AUC and Brier
   (bootstrapping by month or quarter blocks).
5. **Add tests:** check that features never use future data (shift prices after *t* and
   assert the feature at *t* is unchanged), check that the purge works, and smoke-test the pipeline.
6. **Add news/text sentiment features**, for example headline sentiment for NVDA/AI. This
   needs a dated news source to avoid look-ahead; `vaderSentiment` was removed because it was unused.
7. **Make the regime model point-in-time** by fitting it walk-forward, then test whether
   regime membership adds predictive value to the classifier.
8. **Housekeeping:** commit this round, untrack `.DS_Store` and `.idea/`, pin package
   versions, and decide whether `data/processed/` belongs in git.
