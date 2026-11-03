# G06_DAA.26-27 — INS 2019 age-bracket prediction (Macro F1)

Predict `AGE_RANGE` (16 five-year brackets) from the Portuguese National Health Survey 2019.
Metric: **unweighted Macro F1**.

```bash
python main.py                  # leak-free 5-fold CV report + ./submission.csv  (~20 min, 2 CPU)
python main.py --profile fast   # smoke test (~3 min)
python main.py --reuse          # reuse cached OOF/test predictions from ./artifacts
python -m tests.test_pipeline   # leakage / contract checks
```

Output: `submission.csv` (3,655 rows, columns `RowId,AGE_RANGE`) and `artifacts/cv_report.json`.

## Architecture

```
raw CSV ──► data/            loader + cleaning (structural "Não aplicável" kept, non-responses → NaN)
        ──► features/        (fit inside each CV fold)
              numeric.py     disguised numbers: "44.0", ">=7", "53 ou mais", HHMM, YYYYMM, ranges, BMI
              ordinal.py     ordered Portuguese scales → ranks (difficulty, frequency, agreement, …)
              structural.py  questionnaire-routing flags (age-gated modules)
              demographics.py life-stage, household working-age membership, reproductive history
              health.py      chronic count, functioning, PHQ-8, pain, medication, screening scores
        ──► encoders/        TargetOrderedEncoder: categories ranked by fold-train mean bracket
        ──► ensemble/cv.py   FoldCache: per-fold fit of pipeline+encoder, OOF + fold-avg test preds
        ──► models/          ordinal_model.py  cumulative-link (Frank & Hall) LightGBM / XGBoost
                             hierarchical.py   deterministic gate + per-group specialists
                             lightgbm_model.py softmax + L2 ordinal regressor
        ──► pipeline/        model_zoo.py (declarative ensemble), train.py (orchestration)
        ──► decision/        guarded.py: Macro-F1 decision rule chosen on honest OOF scores
                             expected_f1.py: label-free plug-in expected-Macro-F1 assignment
        ──► evaluation/      per-bracket report, ±k-bracket proximity diagnostics
```

## Key findings that drove the design

1. **Survey routing is an age oracle.** The functional-limitation module (`PC1*`, `HA1*`, `IN15`)
   is applicable *iff* `AGE_RANGE >= 9` (0 exceptions in 10,962 rows) and the reproductive-health
   module (`NT*`, `IN20–28`) only for women ≤ bracket 9.  "Não aplicável" is therefore kept as an
   informative category instead of being treated as missing, and module flags are explicit features.
2. **Household working-age membership.** `HH_ACT + HH_INACT` counts *working-age* members only.
   If every member aged 14+ is counted, the respondent is in brackets ≤ 10 (0 exceptions in 11–15);
   if none is counted, the respondent is ≥ 11 (or a minor).  Explicit features expose this.
3. **The target is ordinal and errors are ±1 bracket.**  A 16-way softmax treats bracket 7 as
   unrelated to 6 and 8.  The cumulative-link decomposition — 15 binary GBDTs for `P(y > t)`,
   `P(y=k) = P(y>k-1) − P(y>k)` — lets every threshold pool data from all brackets on each side,
   which particularly helps small brackets.  Same features, same budget:
   softmax LightGBM 0.470 → cumulative ordinal LightGBM 0.496–0.504 OOF Macro F1.
4. **Hierarchical topology.**  Because the gate in (1) is deterministic, a hierarchical variant
   trains one ordinal specialist for brackets 0–8 and one for 9–15 (level 1 = the gate).
   It is as accurate as the flat model and adds diversity to the ensemble.
5. **Decision rule for Macro F1.**  `argmax` maximises accuracy, not Macro F1.  The decision layer
   evaluates several rules on *honest* OOF predictions and keeps the best only if it beats argmax:
   * `expF1` — label-free plug-in maximisation of expected Macro F1 (no parameters; fixed-point
     of the multiclass "threshold = F*/2" rule).  Applied to the test batch directly.
   * `reg` / `reg+expF1` — Gaussian ordinal prior around an L2 regressor (β cross-fitted).
   * `bias` — 16 per-class biases by bootstrap-smoothed coordinate ascent (cross-fitted).
   Softmax models and stacking (logistic meta-learner) were tested and *hurt* Macro F1; they are
   kept in the model zoo for diagnostics only.

## Leakage prevention

* Nothing is fitted globally: `FoldCache` instantiates a fresh `FeaturePipeline` and
  `TargetOrderedEncoder` per fold and fits them on that fold's training rows only; the validation
  rows and the test set are only *transformed*.
* Base models use a fixed number of boosting rounds (no early stopping on the validation fold).
* Decision-rule parameters are learnt with cross-fitting on OOF predictions; the reported score of
  the selected rule never uses a row's own label.
* Test predictions are the average of the 5 fold models.

## Results (stratified 5-fold, honest OOF Macro F1, seed 2026)

| Step | OOF Macro F1 |
|---|---|
| Baseline: raw ordinal-coded LightGBM softmax, argmax (early-stopped on the val fold → optimistic) | 0.4675 |
| + fold-safe feature pipeline, target-ordered encoding, no val-fold early stopping | 0.4697 |
| + hierarchical gate (softmax specialists) | 0.4737 |
| Cumulative-link **ordinal** LightGBM (single model, tuned) | 0.500 – 0.504 |
| Ensemble of 6 ordinal views (flat ×3, hierarchical ×2, hierarchical XGBoost), argmax | 0.5012 |
| + expected-Macro-F1 plug-in decision (parameter-free) | 0.5075 |
| **+ ordinal regression prior (β cross-fitted) + expected-F1 decision — selected** | **0.5087** |

Per-fold scores (decision applied per fold): 0.506 / 0.508 / 0.511 / 0.498 / 0.517;
bootstrap 95% CI ≈ [0.497, 0.516].  89% of predictions are within ±1 bracket.

Tested and rejected (kept in the code for reproducibility): logistic-regression stacking
(0.465), probability averaging with softmax models (lowers the ordinal ensemble), XGBoost and
balanced-weight softmax (≈0.470), 10-fold CV (+0.001 for 2.25× cost), 16 free per-class biases
(overfit; their cross-fitted gain is smaller than the expected-F1 rule's).

Runtime: ~19 min on the 2-CPU container (`N_JOBS` env var controls threads).
