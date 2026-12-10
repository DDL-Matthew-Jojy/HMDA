# What the metrics mean (and what they do not)

Scope: the v2 HMDA denial model is **decision support for retrospective portfolio
monitoring**. It ranks closed applications so a fair-lending or credit-risk reviewer can
work a queue from the top down. It is never an automated approve/deny system, never an
underwriting service, and no application outcome is set by a model score.

All figures below are the 2025 holdout for the tuned, Platt-calibrated LightGBM at the
selected threshold of **0.26**, reproducible from `pipeline/metrics.py` and narrated by
`pipeline/interpretation.py`. Holdout confusion matrix (rows = actual, columns = predicted):

|                      | predicted approved | predicted denied |
|----------------------|-------------------:|-----------------:|
| **actual approved**  |             22,276 |              545 |
| **actual denied**    |              1,243 |              936 |

25,000 applications, 2,179 of them denials (8.716%).

---

## 1. Headline metrics at a glance

| Metric | Value | What it measures | What it does **not** measure | Business reading |
|---|---|---|---|---|
| ROC-AUC | 0.7973 | Ranking: P(a random denial outscores a random approval) | Not accuracy, not "how many approvals were right", not sensitive to the threshold or to class imbalance | The model sorts the book correctly 79.7% of the time in pairwise terms |
| AUC-PR (average precision) | 0.5278 | Precision averaged over every queue depth | Not comparable across cohorts with different denial rates | How concentrated the 2,179 denials are at the top of the list |
| AUC-PR baseline | 0.0872 | What a random ranker scores (= prevalence) | Not a model property | The hit rate of pulling files at random |
| AUC-PR lift | 6.06x | AUC-PR / baseline | Not the lift at the depth you will actually staff (see §6) | Ranking is ~6x better than random file-pulling |
| Denial recall | 0.4296 | Share of real denials that are flagged | Not the share of flags that are denials | 936 of 2,179 denials enter review; 1,243 do not |
| Denial precision | 0.6320 | Share of flags that are real denials | Not "probability the model is right" | A reviewer opening a flagged file finds a genuine denial 63.2% of the time |
| Denial F1 | 0.5115 | Harmonic mean of the two above | Says nothing about the approved population | The balance score used to pick the threshold |
| Approval recall (specificity) | 0.9761 | Share of approvals left unflagged | Looks high for almost any threshold at this prevalence | 22,276 of 22,821 approvals correctly left alone |
| False positive rate | 0.0239 | Share of approvals that are flagged | Not the share of flags that are wrong (= 1 − precision) | 2.4% of approvals = 545 files of wasted review |
| False negative rate | 0.5704 | Share of denials left unflagged | Not the share of unflagged files that are denials | The blind spot: 57% of denials never reach review |
| Balanced accuracy | 0.7028 | Mean of denial and approval recall | Still assumes both error types cost the same | Accuracy as if denials and approvals were equally common |
| Accuracy | 0.9285 | Share of all predictions that match | **Nothing useful on its own here** — see §2 | Always-approve scores 0.9128; ignore accuracy |
| Brier score | 0.0556 | Mean squared error of the predicted probability | Not a discrimination measure | Scores can be read as risk, not just rank |
| Log loss | 0.2145 | Negative log-likelihood; punishes confident errors | No natural units, not a percentage | Early warning for over-confidence |
| Predicted denial rate | 0.0592 | Share of applications at or above the threshold | Not a forecast of the true denial rate | The workload dial: 1,481 files per 25,000 applications |

The machine-readable version of this table is `pipeline.interpretation.METRIC_GLOSSARY`,
which carries `what_it_measures`, `business_meaning`, `common_misreading` and
`why_it_matters_here` for every key `pipeline.metrics.evaluate()` emits.

---

## 2. Why ROC-AUC is not accuracy

ROC-AUC is a **ranking** statistic. Its exact interpretation:

> Draw one application that was actually denied and one that was actually approved,
> uniformly at random. ROC-AUC is the probability that the model gives the denied one the
> higher denial score (ties counting a half). At 0.7973, that happens about 80% of the time.

Three consequences that get lost when it is read as "80% right":

1. **It never counts decisions.** No threshold is applied, so no application is classified
   at all. ROC-AUC is computed over *every* threshold simultaneously.
2. **It does not move when the operating point moves.** Changing the threshold from 0.26 to
   0.50 changes recall, precision, the queue and accuracy. ROC-AUC is identical.
3. **It is insensitive to class imbalance.** Both axes — true positive rate and false
   positive rate — are normalised *within* class, so ROC-AUC would be unchanged if denials
   were 1% of the book or 50% of it. That is useful for comparing rankers across cohorts
   and useless for judging whether a queue is worth staffing.

### The worked counterexample

A model that always predicts "approved" on the 2025 holdout:

| | always-approve | our model @ 0.26 |
|---|---:|---:|
| Accuracy | **0.9128** | 0.9285 |
| Denial recall | **0.0** | 0.4296 |
| Denials entering review | **0 of 2,179** | 936 of 2,179 |
| Balanced accuracy | **0.5000** | 0.7028 |
| ROC-AUC | 0.5 (undefined ranking) | 0.7973 |

91.3% accuracy, zero business value, an empty review queue. Any accuracy figure near 0.913
is not evidence of a good model, and any figure below it is not evidence of a bad one. This
is why the v2 target was flipped so that *denial* is the positive class: the metrics then
describe the rare, decision-relevant class directly instead of the 91% majority.

---

## 3. Why AUC-PR is the headline here

Denial prevalence on the 2025 holdout is **8.716%**, so a random ranker scores an average
precision of **0.0872**. Our LightGBM scores **0.5278** — a **6.05x lift**. The logistic
baseline scores 0.4319 (4.96x); a paired bootstrap of the AUC-PR difference excludes zero.

**Why AUC-PR moves with prevalence and ROC-AUC does not.** Precision is
`TP / (TP + FP)`, and FP is drawn from the approved population. Make denials rarer and the
same ranking produces more false positives per true positive, so precision — and therefore
AUC-PR — falls. Recall and false positive rate are both normalised within their own class,
so ROC-AUC is untouched. AUC-PR is prevalence-dependent *by construction*, which is a
feature here, not a flaw: it is the metric that notices when the rare class stops being
findable.

**Why that makes it the right primary metric for a rare adverse outcome.** The business
question is "if I open the top N files, how many genuine denials do I find?" That is
precision at a depth, and AUC-PR is its average across depths. ROC-AUC can stay respectable
while the top of the list fills with approvals, because it is dominated by the vast approved
majority being ranked correctly. AUC-PR cannot.

Every AUC-PR in this project is reported with its prevalence baseline and lift
(`auc_pr_baseline`, `auc_pr_lift`), because an unanchored AUC-PR is unreadable.

---

## 4. Why denial recall matters for a lender

The two errors are not symmetric.

- **A missed denial (false negative)** is a denied application that scores below the
  threshold, never enters the review queue, and is therefore excluded from retrospective
  examination *by construction*. If something is wrong with how that file was handled — a
  fair-lending concern, a policy exception, a credit-risk pattern — nothing in the
  monitoring programme is looking at it. At threshold 0.26 this is **1,243 of 2,179
  denials (57.0%)**. That is the honest headline: the current operating point sees under
  half of the denial population.
- **A false flag (false positive)** is an approved application pulled into review that
  turns out to be fine. The cost is a reviewer's time — real, bounded and measurable. At
  threshold 0.26 this is **545 files**, 2.4% of the approved population.

Both sides stated honestly: the model's queue is **63.2% accurate** (good — 7.25x richer
than random sampling of the same 1,481 files, which would surface about 129 denials), and
its **coverage is poor** (43% of denials). Those are different sentences about the same
cut, and a reader needs both.

**The reviewer-capacity constraint is what stops this being a free choice.** Recall can
always be pushed to 1.0 by flagging everything, which is the same as having no model.
Recall is only meaningful alongside the queue size it costs, so coverage targets have to be
set against staffing: see the capacity table in §6 and the cost framing in §7.

---

## 5. How the threshold was picked

The rule lives in `pipeline.metrics.select_threshold` and is deliberately boring and
auditable:

1. **Fixed grid.** Thresholds 0.01 to 0.99 in steps of 0.01 (`THRESHOLD_GRID`). No
   optimiser, no continuous search — the grid is reproducible and the whole table is kept
   in the run output (`threshold_selection.table`).
2. **Objective.** Maximise **denial F1** (default) — the harmonic mean of denial recall and
   denial precision. `--threshold-rule balanced_accuracy` switches to the mean of denial and
   approval recall.
3. **Optional floor.** `--min-denial-recall` restricts the search to thresholds meeting a
   coverage requirement, which is how a fair-lending review would express "we must see at
   least X% of denials". If no threshold meets the floor, the unconstrained search is used
   rather than failing silently. No floor was imposed for the published run.
4. **Tie-break.** Ties take the **lowest** threshold, i.e. the more inclusive,
   higher-recall cut.
5. **Fitted on the 2024 VALIDATION split only.** Never on the 2025 holdout. The selected
   value was **0.26** for LightGBM and 0.23 for the logistic baseline, and the holdout is
   then scored at that fixed number.

**Why validation and never holdout.** A threshold chosen on the holdout would make the
holdout an in-sample estimate, and every number computed from it — recall, precision, queue
size, the fairness report, which all depend on the operating point — would be optimistic by
an unknown amount. Keeping the 2025 holdout untouched is what lets it be quoted as an
out-of-sample read.

**The honest caveat.** The 2024 validation split is doing several jobs: Optuna
hyper-parameter search, LightGBM early stopping, Platt calibration *and* threshold
selection. Validation metrics are therefore optimistic and should not be quoted as model
performance — the holdout numbers are the ones to use. The threshold is also a *business
dial*, not a model parameter: it can be moved without retraining, and §7 shows what moving
it buys and costs.

**What moving it does** (2025 holdout, generated by `interpretation.explain_threshold`):

| Threshold | Denial recall | Denial precision | Queue (% of applications) | Queue size |
|---:|---:|---:|---:|---:|
| 0.16 | 0.4901 | 0.4819 | 8.86% | 2,216 |
| 0.21 | 0.4511 | 0.5705 | 6.89% | 1,723 |
| **0.26** | **0.4296** | **0.6320** | **5.92%** | **1,481** |
| 0.31 | 0.4103 | 0.6737 | 5.31% | 1,327 |
| 0.36 | 0.3928 | 0.7175 | 4.77% | 1,193 |

Dropping to 0.16 buys 6 points of coverage for 1.5x the review workload.

---

## 6. Sizing a review queue (capacity table)

Thresholds are an awkward way to talk to a risk team; headcount is not. The capacity table
(`interpretation.review_capacity_table`) ranks the 2025 holdout by denial score and asks what
each review budget buys. It depends only on the ranking, not on the threshold.

Population 25,000; denials 2,179 (8.716% base rate).

| Capacity | Files reviewed | Score cutoff | Denials captured | Capture rate | Queue precision | Lift vs random |
|---|---:|---:|---:|---:|---:|---:|
| top 1%  |   250 | 0.9471 |   245 | 11.2% | 98.0% | 11.24x |
| top 2%  |   500 | 0.8837 |   479 | 22.0% | 95.8% | 10.99x |
| top 5%  | 1,250 | 0.3349 |   870 | 39.9% | 69.6% |  7.99x |
| top 10% | 2,500 | 0.1440 | 1,107 | 50.8% | 44.3% |  5.08x |

Read it as: *one reviewer-week at 250 files finds 245 genuine denials where random sampling
would have found 22.* Diminishing returns are explicit — the fifth percent of the book is
far less productive than the first, and going from 1,250 to 2,500 files buys 237 extra
denials at 44% precision.

---

## 7. Cost sensitivity: the ratio is a business input

Expected cost at a threshold is `cost_FN x misses + cost_FP x false flags`. The
cost-minimising threshold for a stated ratio (`interpretation.cost_sensitivity`, 2025
holdout):

| Missed denial : wasted review | Optimal threshold | Denial recall | Queue precision | Files flagged | Denials missed | Cost / 1,000 applications |
|---|---:|---:|---:|---:|---:|---:|
| 1:1  | 0.61 |  30.7% | 87.1% |    767 | 1,511 |  64.4 |
| 2:1  | 0.36 |  39.3% | 71.8% |  1,193 | 1,323 | 119.3 |
| 3:1  | 0.27 |  42.6% | 64.2% |  1,448 | 1,250 | 170.8 |
| 5:1  | 0.16 |  49.0% | 48.2% |  2,216 | 1,111 | 268.1 |
| 10:1 | 0.11 |  56.4% | 34.1% |  3,605 |   950 | 475.0 |
| 20:1 | 0.05 |  78.5% | 15.7% | 10,924 |   469 | 743.8 |
| 50:1 | 0.01 | 100.0% |  8.8% | 24,874 |     1 | 909.8 |

**The cost ratio is a business input the model cannot supply.** Nothing in HMDA data says
what a denial that never entered fair-lending review costs relative to a reviewer hour spent
on a file that turned out to be fine. That judgement belongs to credit risk and compliance,
and it should be set deliberately and recorded.

**The default rule assumes one by accident.** Maximising denial F1 weights recall and
precision equally. On this cohort the resulting threshold of 0.26 sits between the 2:1 and
3:1 cost-optimal points — the closest ratio is about **2.7:1**, which selects 0.27 — i.e.
the published operating point implicitly says one missed denial is worth roughly three
wasted reviews. If the lender's view is 10:1, the
threshold belongs at 0.11 and the queue at ~3,600 files; if it is 1:1, at 0.61 and ~770
files. Stating the implied ratio out loud is the point.

---

## 8. Calibration

Both models are **Platt-calibrated on the 2024 validation split** (`models.PlattCalibrated`):
a logistic regression is fitted on the base model's scores so the output can be read as a
probability. Platt scaling is monotone, so ROC-AUC and AUC-PR are unchanged — only the
probability scale moves.

| Model | Brier before | Brier after |
|---|---:|---:|
| Logistic baseline | 0.1804 | **0.0618** |
| LightGBM | 0.0755 | **0.0556** |

**Why this matters beyond a nicer number.** Calibrated scores mean "0.30" corresponds to
roughly a 30% historical denial rate rather than being an arbitrary ranking index. Three
things depend on that:

1. **Per-group calibration comparisons are only meaningful on calibrated scores.** The
   fairness report compares each group's mean predicted risk against its observed denial
   rate (White 1.13, Black or African American 0.85, American Indian or Alaska Native 0.63 —
   the model *under*-predicts risk for the groups with the highest observed denial rates).
   On uncalibrated scores that ratio would mostly measure the global miscalibration, not a
   per-group difference.
2. **The threshold becomes interpretable.** "Flag everything above 0.26" means "flag
   everything we estimate has at least a 26% chance of having been denied".
3. **Cost-optimal thresholds have a theoretical anchor.** With well-calibrated
   probabilities the cost-minimising cut is `cost_FP / (cost_FP + cost_FN)`, which is
   reported alongside the empirical optimum in the cost table for comparison.

A low Brier score is not on its own evidence of a useful model: predicting the 0.087 base
rate for every application scores about 0.080 here while separating nothing. Always read
calibration with AUC-PR.

---

## 9. What this model is for

Decision support for **retrospective portfolio monitoring** — a ranked queue of closed
applications for human review. Not an approve/deny system, not underwriting, not a
pre-screen. Protected attributes (race, ethnicity, sex, age) are excluded from the feature
set under ECOA / Regulation B and retained only for fair-lending monitoring; a proxy probe
is run precisely because exclusion is not the same as absence (the model's own features
recover "Black or African American" at 0.772 ROC-AUC). The metrics above describe how well
the queue is prioritised. They say nothing about whether any individual decision was
correct, and they must not be presented as if they did.

---

### Reproducing these statements

```python
from pipeline import interpretation as I, metrics as M

result = M.evaluate(y_holdout, score_holdout, threshold)
print(I.explain_evaluation(result, period='2025')['narrative'])
print(I.render_capacity_table(I.review_capacity_table(y_holdout, score_holdout)))
print(I.render_cost_table(I.cost_sensitivity(y_holdout, score_holdout,
                                             cost_false_negative=10.0,
                                             reference_threshold=threshold)))
```

`I.build_interpretation(...)` returns all of it as one JSON-serialisable block for the run
artifacts and the model card; `I.render_interpretation(...)` prints it.
