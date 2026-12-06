# Machine Failure Prediction for Predictive Maintenance

**Sri Veda Aryan Pallapu** · EAS 510: The Basics of AI · Fall 2026 · Project 2
Repository: <https://github.com/AryanPallapu/eas510-project2-aryanpallapu>

---

## Abstract

Equipment failures are rare, but missing one is expensive. This project asks how reliably
standard supervised classifiers can detect such failures from operational sensor data, and which
modeling decisions matter most: features, class-imbalance handling, hyperparameter tuning, or
the decision threshold. I study two public datasets independently. AI4I 2020 is a simulated
milling process (10,000 runs, 3.4% failures). APS Failure at Scania Trucks is real fleet data
(60,000 training and 16,000 test trucks, 170 anonymized features, 1.7–2.3% positives). Five
algorithms are compared, from Logistic Regression as a simple reference to Gradient Boosting. Each
is evaluated as a default baseline and then with imbalance strategies, randomized search and a
threshold chosen on out-of-fold training predictions. All preprocessing is fit inside
cross-validation folds, and each test set is scored once. The selected model on both datasets is
Gradient Boosting. On the AI4I test set it reaches F1 0.885 (recall 0.794, precision 1.000). On the
official APS test set it reaches a misclassification cost of 11,100 (recall 0.965), down from
48,790 for its default baseline. The largest gains came from physics-based features on AI4I
(CV PR-AUC 0.78 → 0.91) and from the cost-based threshold on APS, not from the choice of
algorithm. Oversampling and SMOTE improved ranking quality in only one of ten cases. The main
limitations: AI4I is synthetic and rule-generated, the APS negative class consists of trucks with
other failures, and the small number of test positives makes close model comparisons
statistically weak.

## 1. Introduction

Predictive maintenance tries to flag a machine before it fails, so that an inspection replaces an
unplanned breakdown. Framed as supervised learning, each observation is a snapshot of operating
data with a label saying whether a failure occurred. Two properties make the task harder than
ordinary classification. First, failures are rare, usually a few percent of observations or less,
so a model that never predicts a failure already looks accurate. Second, the two errors have very
different costs. A false alarm costs an inspection; a missed failure costs downtime, repairs and
sometimes safety.

**Question.** *How reliably can standard supervised classifiers detect rare equipment failures
from operational sensor data, and which modeling decisions (engineered features, class-imbalance
handling, hyperparameter tuning, or the decision threshold) improve detection the most?*

A useful answer needs three things: a reference model to compare against, an evaluation that
reflects the rarity and asymmetric cost of failures, and evidence that held up on data never
used for any modeling choice.

**Scope.** I use two public datasets that differ in nearly every respect: simulated vs real,
6 named sensors vs 170 anonymized counters, clean vs heavily missing. Each is a separate study
with its own pipeline run; the datasets are never pooled, and no model trained on one is applied
to the other. The comparison across them concerns how the same methodology behaves, not
whether models transfer. I limit the study to five standard scikit-learn classifiers and do not
develop a new algorithm.

## 2. Background and related work

**Imbalanced classification.** With a rare positive class, accuracy and ROC-AUC can look strong
while a model misses most failures. Precision, recall and their harmonic mean F1 describe
performance at a chosen operating point. The area under the precision-recall curve (PR-AUC,
computed as average precision) summarizes ranking quality with a focus on the positive class,
and its no-skill level equals the positive rate [6]. Common remedies for imbalance are class
weights, random oversampling of the minority class, and SMOTE, which creates synthetic minority
examples by interpolating between neighbors [4, 7]. An alternative that changes no training data
is to move the decision threshold away from 0.5.

**Cost-sensitive evaluation.** When error costs are known, the natural objective is expected
cost. The APS dataset comes with such a metric from the IDA 2016 Industrial Challenge: 10 per false
alarm and 500 per missed failure [3].

**The datasets in prior work.** AI4I 2020 was introduced by Matzka [1] to study explainable
predictive maintenance. Its documentation describes the threshold rules that generate each failure
mode, which makes it a useful testbed for checking whether models and explanations recover known
structure. The APS data was released for the IDA 2016 challenge. The top three published entries
scored costs of 9,920, 10,900 and 11,480 on the official test set [3].

**My contribution** is not a new method. It is a controlled, leakage-safe comparison that isolates
four modeling decisions on two contrasting datasets, includes negative results (imbalance
methods, imputation variants), and traces every reported number to a saved artifact.

## 3. Data

### 3.1 Sources and permissions

| | AI4I 2020 | APS Failure at Scania Trucks |
|---|---|---|
| Source | UCI ML Repository #601 [2], CC BY 4.0 | UCI ML Repository #421 [3], Scania CV AB, GPL v3 |
| Retrieved | 2026-11-16 via `data/download.py` | 2026-11-16 via `data/download.py` |
| One observation | one run of a milling machine (simulated) | one truck that had a failure (real fleet) |
| Rows | 10,000 | 60,000 train + 16,000 test (official split) |
| Raw inputs | product type (L/M/H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min] | 170 anonymized numeric features: 100 counters + 7 histograms × 10 bins |
| Target | `Machine failure` (any of 5 failure modes) | `pos` = failure of a specific APS component, `neg` = failure of another component |
| Positives | 339 (3.39%) | 1,000 (1.67%) train · 375 (2.34%) test |

The APS negative class does **not** mean healthy trucks. Every record describes a truck with some
failure, so the task is attributing a failure to the air-pressure system.

### 3.2 Cleaning and sample counts

No rows were removed from either dataset. Counts before and after cleaning are identical:
AI4I 10,000; APS 60,000 / 16,000. Cleaning acts on columns:

- **AI4I.** `UDI` and `Product ID` are identifiers and are dropped. The five failure-mode flags (TWF,
  HDF, PWF, OSF, RNF) define the target, so they are excluded from the inputs to prevent leakage
  and kept only for error analysis. Six raw inputs remain. Feature engineering adds three (§4.3),
  and one-hot encoding of the product type gives 11 model inputs. There are no missing values or
  duplicate rows.
- **APS.** Missing values are written as `na` and make up 8.3% of training cells. 99% of rows
  have at least one missing value (only 591 complete rows), so dropping rows is impossible. `cd_000`
  is constant and is dropped. Two features are added (§4.3), giving 171 model inputs.

### 3.3 What exploration revealed

Exploratory analysis is in `notebooks/01_ai4i_eda.ipynb` and `notebooks/03_aps_eda.ipynb`.

**AI4I follows its documented rules exactly.** All 115 heat-dissipation failures have a
process–air temperature gap below 8.6 K and speed below 1,380 rpm. All 95 power failures have
mechanical power outside 3.5–9 kW. Overstrain failures begin at tool wear × torque of about
11,000 / 12,000 / 13,000 Nm·min for types L / M / H. Torque and speed are strongly anti-correlated
(r = −0.875). There are small label quirks: 9 failures have no failure mode flagged, and 18 of the
19 random-failure (RNF) rows are labeled "no failure". Labels are used as published.

![Heat-dissipation failures cluster below an 8.6 K temperature gap and 1,380 rpm](results/full/figures/ai4i/06_temp_diff_vs_speed_hdf.png)

**APS has informative missingness and a hidden placeholder.** There are no −1 placeholder values
anywhere. Instead, 15.8% of `ac_000` values equal 2,130,706,432 (hexadecimal 0x7F000000) or two
neighboring codes, far above the largest genuine value (265,766). The failure rate is 0.16% in
those rows. Missingness also carries signal. Positive trucks average 29 missing values per row vs
14 for negatives, and rows missing `ac_000` fail at 13.9%. Values are extremely skewed (median
|skewness| 17.5), and many features are near-duplicates (137 pairs with |r| > 0.9).

![Missing values per row are higher for APS failures](results/full/figures/aps/03_missing_per_row.png)

### 3.4 Bundled sample vs full data

The repository bundles a sample (`data/sample/`) so that `python main.py` runs without downloads.
For AI4I the sample *is* the full dataset (0.5 MB, redistributable). For APS it is a stratified
random subsample of each official split (train 5% = 3,000 rows with 50 positives; test 10% =
1,600 rows with 38 positives; seed 42), built by `scripts/make_sample.py` with the original license
header kept. Sample runs check that the pipeline works. **All results in this report come from the
full data** (`results/full/`).

### 3.5 Limitations and biases of the data

AI4I is synthetic: its labels are deterministic functions of the same quantities the models see,
so strong results there show the models recover a simulator's rules, not real plant behaviour.
APS features are anonymized, so findings cannot be tied to physical components. The APS test set
has a higher positive rate (2.34%) than the training set (1.67%).

## 4. Methodology

### 4.1 Splitting and validation

- **AI4I** has no official split, so I use a stratified 80/20 hold-out (8,000 / 2,000 rows; 68 test
  failures; seed 42).
- **APS** keeps the official split (60,000 / 16,000), which also allows comparison with the
  challenge results.

All model selection uses stratified 5-fold cross-validation on the training split only (shuffled,
seed 42). Each test set is scored once, after every choice has been made.

### 4.2 Leakage safeguards

Each model is a single `imblearn` pipeline. Every learned step (column dropping, imputation,
scaling and resampling) is refit on each CV training fold and on the full training set at the
end, so no statistic is computed from validation or test rows. Oversampling never touches
validation or test data. The AI4I failure-mode columns never reach the model. Decision thresholds
are chosen on out-of-fold (OOF) predictions: each training row is scored by the fold model that
did not see it. These properties are checked by tests in `tests/test_pipelines.py`.

### 4.3 Preprocessing and features

- **AI4I:** three engineered features based on the documented failure mechanisms. They are
  temperature gap (process − air temperature), mechanical power (torque × rpm × 2π/60) and strain
  (tool wear × torque). Product type is one-hot encoded and numeric features are standardized.
  When oversampling is used it runs on raw rows first (SMOTENC treats `Type` as categorical), so
  the engineered features remain consistent with their formulas.
- **APS:** drop constant columns (learned on the training fold). Add a flag for the `ac_000`
  placeholder and set that value to missing. Add a per-row count of missing values. Then median
  imputation, log1p for the heavy-tailed counts, and standardization. The imputation choice was
  tested, not assumed (§5.1).

### 4.4 Baseline and comparisons

The **reference method** is each algorithm with default hyperparameters, no imbalance handling and a
0.5 threshold. Logistic Regression in this form is the simplest reference. The **comparisons**
change one kind of decision at a time:

1. **Algorithm:** Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Gradient
   Boosting. On APS, `HistGradientBoostingClassifier` is used because the classic implementation
   took 183 s per fit on two CPU cores, too slow to tune. The classic version is fit once, untuned,
   as a reference.
2. **Imbalance strategy:** none, class weights, random oversampling, SMOTE (default
   hyperparameters, 5-fold CV).
3. **Hyperparameters:** `RandomizedSearchCV` with each algorithm's best strategy, scored on average
   precision. Budgets per algorithm are in `config.py`. On APS, KNN and Random Forest used 8
   iterations with 3 folds because of compute limits.
4. **Decision threshold:** chosen on OOF predictions, maximizing F1 for AI4I and minimizing cost
   (10·FP + 500·FN) for APS, on a grid from 0.0005 to 0.995.
5. **Features (AI4I) and imputation (APS):** ablation and variant comparisons with 5-fold CV.

### 4.5 Metrics

Recall, precision, F1 and PR-AUC are reported for both datasets, plus the official cost for APS
(lower is better; for all other metrics higher is better). Accuracy and ROC-AUC are recorded in the
result files but not used for decisions, because both are dominated by the majority class.
Final model choice uses OOF results only: best OOF F1 for AI4I, lowest OOF cost for APS.

### 4.6 Configuration and reproducibility

Seeds, split settings, CV folds and search budgets are in `config.py`. `python main.py --full`
reproduces the full experiment, about 2.5 h on two CPU cores. `python main.py` runs the same
workflow on the bundled sample in about 2 minutes. Exact package versions are pinned in
`requirements.txt` (Python 3.13, Ubuntu 24.04, CPU only).

## 5. Results

All numbers come from `results/full/`. Test sets: AI4I 2,000 rows with 68 failures; APS
16,000 rows with 375 positives.

### 5.1 Preprocessing choices

**AI4I feature ablation** (5-fold CV on the training split, default hyperparameters,
`results/full/ai4i_feature_ablation.csv`):

| Model | OOF PR-AUC without engineered features | with | Change |
|---|---|---|---|
| Logistic Regression | 0.459 | 0.496 | +0.037 |
| Decision Tree | 0.483 | 0.688 | +0.205 |
| Random Forest | 0.760 | 0.895 | +0.135 |
| Gradient Boosting | 0.782 | 0.909 | +0.127 |

**APS imputation variants** (5-fold CV, `results/full/aps_imputation_comparison.csv`).
HistGradientBoosting OOF PR-AUC ranged only from 0.879 to 0.888 across six variants: mean,
median, median + flags, dropping columns over 70% missing, histogram totals, and native missing-value
handling. Logistic Regression ranged from 0.762 to 0.766. These gaps are smaller than the
fold-to-fold standard deviation (about 0.01–0.02), so none is a real improvement. I kept median
imputation with the flags because it is robust to skew, preserves the placeholder signal, and
gives every algorithm (and SMOTE) the same complete input. Adding histogram totals and dropping
sparse columns were the unsuccessful attempts here.

### 5.2 Imbalance strategies

OOF PR-AUC with default hyperparameters (`results/full/*_strategy_cv.csv`; KNN has no class-weight
option):

| Model | AI4I: none / class weight / oversampling / SMOTE | APS: none / class weight / oversampling / SMOTE |
|---|---|---|
| Logistic Regression | **0.496** / 0.455 / 0.455 / 0.451 | **0.819** / 0.762 / 0.763 / 0.754 |
| KNN | **0.515** / – / 0.393 / 0.362 | **0.650** / – / 0.585 / 0.521 |
| Decision Tree | **0.688** / 0.637 / 0.648 / 0.325 | **0.500** / 0.381 / 0.385 / 0.330 |
| Random Forest | **0.895** / 0.884 / 0.885 / 0.772 | **0.875** / 0.839 / 0.846 / 0.817 |
| Gradient Boosting | **0.909** / 0.901 / 0.902 / 0.850 | 0.871 / 0.840 / **0.896** / 0.889 |

In 9 of 10 algorithm–dataset pairs, every imbalance strategy lowered PR-AUC. The exception is
Gradient Boosting on APS with random oversampling (+0.025). The strategies did raise recall at the
default 0.5 threshold, for example AI4I Gradient Boosting 0.83 → 0.89 with class weights and APS
Logistic Regression 0.67 → 0.93, but at a large cost in precision.

![Imbalance strategies rarely improve PR-AUC on AI4I](results/full/figures/ai4i/08_imbalance_oof_pr_auc.png)

### 5.3 Baseline vs tuned models on the test sets

Baseline = defaults, no imbalance handling, threshold 0.5. Tuned = best imbalance strategy +
randomized search + threshold chosen on OOF predictions. ★ = selected on cross-validation before
the test set was scored.

**AI4I** (higher is better):

| Model | F1 baseline | F1 tuned | Recall tuned | Precision tuned | PR-AUC baseline | PR-AUC tuned |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.270 | 0.496 | 0.471 | 0.525 | 0.464 | 0.464 |
| KNN | 0.457 | 0.647 | 0.662 | 0.634 | 0.531 | 0.685 |
| Decision Tree | 0.797 | 0.846 | 0.765 | 0.945 | 0.642 | 0.870 |
| Random Forest | 0.871 | **0.889** | **0.824** | 0.966 | 0.886 | 0.898 |
| Gradient Boosting ★ | 0.885 | 0.885 | 0.794 | **1.000** | 0.901 | **0.905** |

**APS** (cost: lower is better; recall and PR-AUC: higher is better):

| Model | Cost baseline | Cost tuned | Recall baseline | Recall tuned | False alarms | Missed | PR-AUC tuned |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 54,890 | 14,570 | 0.709 | 0.955 | 607 | 17 | 0.865 |
| KNN | 82,810 | 15,230 | 0.560 | 0.939 | 373 | 23 | 0.877 |
| Decision Tree | 56,130 | 17,400 | 0.704 | 0.947 | 740 | 20 | 0.814 |
| Random Forest | 50,660 | **10,440** | 0.731 | **0.979** | 644 | **8** | 0.921 |
| Gradient Boosting ★ | 48,790 | 11,100 | 0.741 | 0.965 | 460 | 13 | **0.928** |

The untuned classic `GradientBoostingClassifier` reference scored a test PR-AUC of 0.870 and a cost of
58,290 at 0.5, after a 187 s fit, against 16 s for the tuned HistGradientBoosting model.

![Tuned models on the APS test set: ROC and precision-recall curves](results/full/figures/aps/13_roc_pr_curves.png)

### 5.4 The decision threshold

For the selected APS model, the threshold alone changes the cost from 27,460 at 0.5 (54 missed, 46
false alarms) to 11,100 at the OOF-chosen 0.0025 (13 missed, 460 false alarms). Recall rises from
0.856 to 0.965. On AI4I the F1-optimal thresholds sat between 0.19 and 0.58, so the threshold
mattered far less there.

![APS cost as a function of the threshold, OOF predictions](results/full/figures/aps/16_cost_vs_threshold.png)

### 5.5 Explainability

Three methods were compared: impurity importance (Random Forest, Gradient Boosting), permutation
importance on the test set (drop in average precision), and TreeSHAP on the selected model
(`results/full/*_feature_importance.csv`, `*_shap_mean_abs.csv`).

- **AI4I:** rotational speed (mean |SHAP| 0.349), tool wear (0.347) and temperature gap (0.343)
  lead, followed by power (0.137) and strain (0.115). Air and process temperature matter mainly
  through their difference.
- **APS:** the same small set leads under all methods: `aa_000`, `ck_000`, `ci_000`, `ag_002`,
  `bs_000`, `aq_000`, `bj_000`. The engineered `n_missing` ranks 46th of 171 by SHAP, and the
  placeholder flag ranks 69th.

![AI4I SHAP summary for the selected Gradient Boosting model](results/full/figures/ai4i/20_shap_summary.png)

### 5.6 Error analysis (AI4I)

Recall by failure mode on the test set, selected model: overstrain 15/15, power 12/12, heat
dissipation 25/28, **tool wear 0/9**, and 0/2 for failures with no mode flagged.

### 5.7 Iteration log: changes that did not work, or had to be fixed

- **SMOTE and oversampling** were expected to help with imbalance; they mostly lowered PR-AUC (§5.2).
- **Histogram totals and dropping sparse APS columns** gave no measurable gain (§5.1).
- **A Random Forest search including `max_features=0.3`** was abandoned on APS after it exceeded
  10 minutes per fit. The space was narrowed to `sqrt`/`log2`.
- **The first threshold grid (0.005–0.995 in steps of 0.005) was too coarse.** The cost-optimal APS
  thresholds sat exactly at its lower edge. I refined the grid to start at 0.0005 and re-selected
  thresholds from the saved OOF predictions, never from the test set. This lowered the selected
  model's OOF cost from 41,470 to 39,360.
- **Classic Gradient Boosting** was replaced for APS tuning because of its fit time.

## 6. Discussion

**Answering the question.** Tree ensembles are the strongest algorithms on both datasets, but the
algorithm was not the most important decision. On AI4I, three features derived from the
documented failure physics raised Gradient Boosting's CV PR-AUC by 0.13. That is more than tuning or any
imbalance method, and it turned a weak Decision Tree (0.48) into a reasonable one (0.69). On APS,
aligning the threshold with the cost of errors reduced the selected model's test cost by 60%
relative to the same model at 0.5. Tuning mattered mainly for unstable learners: KNN and Decision
Tree gained 0.17–0.23 PR-AUC, while the ensembles were near their ceiling at default settings.

**Why imbalance methods disappointed.** Resampling and class weights change where the decision
boundary sits, not how well the model ranks cases, so they move the operating point more than
they improve PR-AUC. Choosing the threshold on OOF predictions achieves the same shift
transparently. On AI4I, failures occupy sharp rule-defined regions, and SMOTE's interpolated
points often fall outside them, which explains why it hurt most there.

**Why Logistic Regression behaves so differently.** On APS, many log-scaled counters separate the
classes almost monotonically (34 features have a single-feature |AUC − 0.5| above 0.4), so a linear
model reaches PR-AUC 0.865. On AI4I the failure modes are interactions, such as low speed together with
a small temperature gap, which a single linear boundary cannot express (PR-AUC 0.464).

**Errors.** The AI4I recall ceiling (about 0.80–0.85) comes from the data. Tool-wear failures are
generated at a random wear time between 200 and 240 minutes, so the sensors show that a tool is in
the risky window but not when it will fail. Random failures are unpredictable by design. On APS,
the cost structure forces many false alarms: the selected model flags 822 of 16,000 test trucks
(5.1%) to catch 362 of 375 APS failures.

**Trade-offs.** The cost-optimal APS model accepts 460 false alarms to avoid each additional miss;
a fleet with a different cost ratio would choose a different threshold. On AI4I the selected model
has perfect precision on the test set but misses 14 failures. Random Forest trades two false alarms
for two fewer misses.

**What the results do not establish.**

- They do not show that one ensemble is better than the other. Random Forest beat the selected
  Gradient Boosting on APS test cost (10,440 vs 11,100). That gap is about one missed failure among
  375, and the AI4I differences are similar in size. I kept the model chosen by cross-validation,
  because switching after seeing test results would be selecting on the test set.
- They do not show performance on real milling machines (AI4I is simulated).
- They do not identify physical causes, since importances are associations and the APS features are anonymized.
- They do not show stability over time, because both datasets are treated as snapshots.

**Limitations of the evaluation.** Search budgets were reduced for APS KNN and Random Forest on a
2-core machine, so larger searches might change the ordering of the top two models. Thresholds
chosen from OOF predictions of five fold models are applied to a model refit on all training data, a
standard approximation. Probabilities are not calibrated. Some timings were measured while
other jobs shared the CPU.

**Lessons and next steps.** Domain features and a cost-aware threshold deserve attention before
model complexity. Negative results, such as imbalance methods and imputation variants, are worth
reporting because they prevent unnecessary complexity. Next steps:

- bootstrap confidence intervals for the close model comparisons;
- probability calibration;
- a larger Random Forest search on better hardware;
- time-aware validation on data with timestamps.

## 7. Conclusion

On two contrasting predictive-maintenance datasets, standard tree ensembles detected rare failures
well, and Gradient Boosting was selected on both: AI4I test F1 0.885, and APS test cost 11,100 at
96.5% recall. The decisions that improved detection most were domain feature engineering on AI4I
and a threshold matched to the cost of errors on APS. Resampling and SMOTE rarely helped. These
conclusions are limited by AI4I's synthetic nature, the APS fault-attribution framing, and test sets
too small to separate the two best models.

## 8. References

[1] S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," in
*Proc. Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020.

[2] "AI4I 2020 Predictive Maintenance Dataset," UCI Machine Learning Repository, 2020.
doi:10.24432/C5HS5C.

[3] Scania CV AB, "APS Failure at Scania Trucks," UCI Machine Learning Repository, dataset #421,
2016. https://archive.ics.uci.edu/dataset/421 (also listed as "IDA2016Challenge",
doi:10.24432/C5V60Q). IDA 2016 Industrial Challenge.

[4] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority
Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.

[5] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in
*Advances in Neural Information Processing Systems 30*, 2017.

[6] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When
Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, vol. 10, no. 3, e0118432, 2015.

[7] G. Lemaître, F. Nogueira, and C. K. Aridas, "Imbalanced-learn: A Python Toolbox to Tackle the
Curse of Imbalanced Datasets in Machine Learning," *JMLR*, vol. 18, no. 17, pp. 1–5, 2017.

[8] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12,
pp. 2825–2830, 2011.

[9] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, pp. 5–32, 2001.

[10] J. H. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine," *Annals of
Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

## 9. Contributions and AI Assistance
### My Contributions
- I defined the research question and selected the datasets.
- I wrote, reviewed, and tested the project code, including the main script, configuration, supporting scripts, and tests.
- I ran and debugged the experiments and verified the reported results against the saved outputs.
- I created the figures and notebooks.
- I reviewed and edited the final report.

### AI Assistance
- Claude helped push the project code to GitHub.
- Claude drafted the README, the interim update, and earlier versions of this report.
