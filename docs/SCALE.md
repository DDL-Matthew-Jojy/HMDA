# Scaling beyond pandas

This document answers one question: *what breaks, and in what order, if this
pipeline is pointed at the whole HMDA Loan/Application Register instead of a
125,000-row sample?*

It is a plan, not a report. Nothing below has been executed at scale — see
[What we have not tested](#what-we-have-not-tested) before quoting any of it.

## pandas is the right answer at the current size

| Measurement | Value | How it was obtained |
|---|---|---|
| Cohort | 125,000 rows × 28 raw columns (25,000 rows/year, 2021–2025) | `/mnt/artifacts/hmda-v2-staging/raw/hmda_*.parquet` |
| On disk | 3.0 MB of Parquet, all five years | `du -sh` |
| In pandas, raw | 177 MB (all 26 non-year columns arrive as `object`) | `DataFrame.memory_usage(deep=True)` |
| In pandas, cleaned | 66.5 MB, 124,999 × 26 | same, after `pipeline.cleaning.clean_all` |
| `clean_all()` for five years | 2.3 s single-core (~54,000 rows/s) | wall clock |
| LightGBM refit at best params | ~6 s | training logs |
| One Optuna trial | ~12 s | `reports/*/run.json` → `search.history[].seconds` |
| Full study (40 trials, patience 15) | ~5–8 min, and it is the dominant cost | `search.elapsed_seconds` |

At 3 MB, introducing Spark would add a cluster, a serialisation boundary and a
second dialect of the cleaning code in exchange for making a 2.3-second step
slower. Single-node pandas is correct here and should stay. The interesting
question is which of these numbers stops being true at real scale, and the
answer is not the one people usually assume — it is memory, not compute.

## What real scale looks like

The public HMDA snapshot LAR runs on the order of **15–26 million records per
filing year**, varying with origination volume (the 2021 refinance peak is the
high-water mark; 2023 is far lower). The published CSV ZIPs are multi-GB each,
and the full file carries roughly 99 columns rather than the 28 this project
keeps. Confirm the exact counts against the
[CFPB snapshot publication](https://ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset)
before using them in anything load-bearing; `docs/HMDA_SOURCE.md` records that
the archive URLs returned HTTP 403 from this workspace, so no full-year file was
ever retrieved here.

Linear extrapolation from the measurements above, for one 20M-row year:

| Quantity | 125k sample | 20M rows, 28 columns | 20M rows × 5 years |
|---|---|---|---|
| pandas memory, raw `object` dtypes (~1.42 KB/row) | 177 MB | ~28 GB | ~140 GB |
| pandas memory, cleaned frame (~532 B/row) | 66.5 MB | ~10.6 GB | ~53 GB |
| `clean_all()` single core | 2.3 s | ~6 min | ~31 min |
| One Optuna trial (train split = 3 years) | 12 s | — | ~2.7 h |
| 40-trial study, serial | ~8 min | — | ~4.5 days |

Three things fall out of that table.

**Memory is the first wall, and it arrives early.** The `object`-dtype raw frame
is a ~59× inflation over the Parquet on disk. A single filing year, loaded the
way `pipeline.cleaning.load_raw` loads it today, does not fit a 32 GB node. This
is the only hard failure in the list; everything else is slow rather than
impossible.

**Cleaning is not the bottleneck even at full scale.** Half an hour of
single-core work for five full years is annoying, not disqualifying. Anyone who
reaches for Spark to make `clean()` faster has misread the problem; Spark earns
its place here by letting the data never be resident in one process, not by
being faster per row.

**The Optuna study is the wall-clock bottleneck, and it gets worse
superlinearly in practice.** Serial 40-trial tuning on a full-scale training
split is a multi-day job. That is the one place where distribution buys real
time.

### The per-year sampling step

`workflows/hmda_input.sample_archive` already behaves correctly at scale and
mostly does not need rewriting:

* it streams the CSV out of the ZIP in 100,000-row chunks and never materialises
  the year;
* `usecols=lambda c: c in KEEP` prunes ~99 columns to 28 **at parse time**, which
  is where column pruning is worth the most;
* it keeps a fixed-seed "lowest uniform random priority" sample via `nsmallest`,
  so the retained set is a genuine random sample of the full eligible stream,
  not the first 25,000 rows.

What does need attention:

* **DEFLATE is not splittable.** A ZIP member must be decompressed serially by
  one reader. No cluster can parallelise this step; it is the reason stage 1
  below is "decompress once, write Parquet, then parallelise everything else".
* **The byte budgets are sized for samples, not years.** `max_uncompressed` is
  20 GB and `ingest(max_download_bytes=...)` defaults to 2 GB. A full-year ZIP
  plausibly exceeds the download budget, and its uncompressed member may approach
  the 20 GB guard. Both are deliberate safety rails; raising them should be an
  explicit, reviewed change, not a surprise at runtime.
* **`sample = pd.concat([sample, selected])` then `nsmallest` per chunk** is
  O(chunks × sample size). At 200 chunks/year it is fine; at 10,000 chunks it is
  measurable. A bounded heap, or `nsmallest` only every N chunks, fixes it.

### The join-free cleaning

`pipeline.cleaning.clean()` is almost entirely row-wise, which is the single
most important fact for porting it. Per row it does: sentinel-aware string→float
coercion, fixed-range masking, two engineered ratios, six missingness
indicators, an "exempt" flag across four columns, three categorical
normalisations, and the protected-attribute passthrough. There is no join, no
groupby, and no window. It is embarrassingly parallel over rows.

The exceptions — the parts that are *not* row-wise — are listed in stage 2 below,
because they are exactly the parts that cost real work to move.

## Staged plan

Each stage has a trigger. Do not do stage *n+1* until stage *n*'s trigger fires.

### Stage 1 — Partitioned Parquet, column pruning, categorical dtypes, chunked reads

**Trigger:** the cohort stops being a sample. Any run over more than ~2M rows.

**Changes:**

* **Partition by `activity_year`, then `state_code`.** This is not a generic
  choice; it matches the two filters this code actually applies.
  `pipeline.cleaning.split()` partitions on `source_year` (train 2021–2023,
  validation 2024, holdout 2025), so year partitioning turns the temporal split
  from a boolean mask over the whole frame into a directory selection — the
  holdout year is never read during training, which also makes the leakage
  property structural rather than conventional. `state_code` is a live model
  feature and the natural slice for state-level fair-lending review. Five years ×
  ~56 state codes ≈ 280 partitions; at 20M rows/year that is ~350k rows per
  partition, which is a sensible Parquet file size rather than the small-file
  problem finer partitioning would create.
* **Prune columns at read.** `pipeline.config.FEATURES` is 19 columns and the
  full LAR is ~99. `pd.read_parquet(..., columns=[...])` on a columnar file reads
  only what is asked for; the 28-column projection already in `KEEP` should be
  pushed into the Parquet read, not applied after.
* **Declare dtypes.** The 59× memory inflation is almost entirely `object`
  strings. `state_code`, `loan_type`, `total_units` and `dti_band` are
  low-cardinality and belong in `category`; the numerics are `float32`-safe
  (loan amounts are HMDA midpoint-rounded, so the precision is not real). This
  alone should cut the raw-frame footprint by roughly an order of magnitude and
  may be enough to keep a single year single-node.
* **Chunk the reads.** `load_raw` currently returns whole-year frames. With
  partitioning in place it can yield per-partition frames, and `clean()` applies
  unchanged to each.

**Cost:** days, not weeks. No modelling code changes. `clean()` is untouched.

**What it buys:** removes the memory wall for one year; makes stages 2–5
optional rather than forced.

### Stage 2 — Spark on Domino for ingest / clean / aggregate

**Trigger:** the cleaned multi-year frame no longer fits comfortably on one
node — roughly when stage 1's dtype savings stop covering five full years, or
when the ingest needs to be restartable and observable rather than a 30-minute
serial script.

**Ports directly** (Spark SQL column expressions, no shuffle, one pass):

* sentinel handling (`_to_numeric`) → `when(lower(trim(col)).isin(SENTINELS), null)`
* fixed-range masking (`_clip_to_range`) → `when(col < low or col > high, null)`.
  Worth stressing: these bounds come from the `VALID_RANGES` **constants** in
  `pipeline/config.py`, not from the data. That makes the step a pure row-wise
  map. Had it been quantile-based winsorisation, it would have required a global
  pass and a broadcast, and the clean/train boundary would have become a place
  where test-set statistics could leak into training. It is worth keeping it
  constant-based for that reason alone.
* the engineered ratios, all six missingness indicators, the `reporter_claimed_exempt`
  flag, the categorical `fillna('Missing')`, the age banding, the
  `action_taken ∈ {1,2,3}` filter and the `denied` label — all row-wise.

**Does not port directly:**

* **`_parse_dti`.** The band/exact DTI column is parsed by a sequence of
  `Series.mask` calls whose *order* is load-bearing: exact values are folded into
  bands only where a band label has not already been assigned
  (`.mask(inside & band.isna(), label)`), and `'>60%'` is special-cased. In Spark
  this becomes one nested `when(...).otherwise(...)` chain, and getting the
  precedence wrong silently reassigns rows between bands rather than erroring.
  This is the one rewrite that needs a **differential test**: run both
  implementations over the same 125,000-row sample and assert the `dti_band` and
  `dti_pct` columns are identical, row for row. Treat that test as the
  acceptance criterion for the port.
* **`drop_duplicates()`.** A full shuffle across the dataset. Free at 125k rows;
  at 100M rows it is an exchange over 28 columns and it interacts badly with
  partitioning (duplicates that straddle state partitions). HMDA public records
  are privacy-modified and have no natural primary key, so there is no cheap
  substitute. Options: drop within partition and accept the changed semantics,
  or drop the step and record the duplicate *count* instead of removing rows.
  Either way, the cleaning manifest must say which was done.
* **The PSI drift gate** in `jobs/preflight_check.py` uses `np.quantile` over the
  full training column to build its bin edges. In Spark that becomes
  `approxQuantile(relativeError=...)`, which changes the bin edges and therefore
  the PSI values. Pin `relativeError`, re-baseline against the exact
  implementation on the sample, and record the chosen value — otherwise
  `DRIFT_TOLERANCE = 0.25` quietly means something different than it did.
* **The bootstrap confidence intervals** in `pipeline/metrics.py` and
  `pipeline/fairness.py` resample the holdout 400–1000 times in memory. At a
  20M-row holdout that is not viable as written. Two honest options: keep the
  holdout at a fixed stratified size (defensible — the holdout exists to
  estimate performance, not to be exhaustive) or move to a Poisson bootstrap
  that can be expressed as a Spark aggregation. The first is simpler and is what
  we would do.

**Cost estimate:** a parallel `pipeline/cleaning_spark.py` of comparable size to
the existing 281 lines, plus the differential test harness, plus re-baselining
the drift gate. Call it a week of work and a week of making the numbers agree —
and be suspicious of any estimate that omits the second week.

**Boundary:** Spark ends at the cleaned, partitioned Parquet. Training reads
Parquet. Nothing downstream of cleaning learns about Spark.

### Stage 3 — Ray on Domino for the Optuna study

**Trigger:** immediately once the training split is large enough that a single
trial exceeds a few minutes. This is the highest-value distribution in the whole
plan because the study, not the fit, is the wall clock.

Optuna already supports distributed trials; the change is mechanical and small:

1. Replace the in-memory study with shared storage:
   `optuna.create_study(storage=optuna.storages.RDBStorage(url), study_name='hmda-lightgbm-denial', load_if_exists=True, sampler=..., pruner=...)`.
   A Postgres instance is the usual backend; the study becomes a durable,
   inspectable object rather than a process-local one.
2. Run N Ray tasks that each call `study.optimize(objective, n_trials=k)` against
   that storage. The sampler and `MedianPruner` coordinate through the database,
   so mid-trial pruning keeps working across workers.
3. Put the training matrices in the Ray object store once (`ray.put`) or read
   them from the mounted Dataset in each worker, rather than pickling them per
   trial.

Honest caveats, because this is where distributed tuning usually disappoints:

* **TPE is sequential by assumption.** It fits a model of past trials to propose
  the next one; with high parallelism, many trials are proposed from the same
  stale state and TPE degrades toward random search. Parallelism of ~8–16 keeps
  most of the benefit. `--sampler random` parallelises perfectly and is the
  honest comparison to run.
* **`NoImprovementStopper` becomes approximate.** `study.stop()` under
  concurrency stops scheduling but does not kill in-flight trials, so the
  patience rule overshoots by roughly the worker count.
* The per-trial LightGBM early stopping is unaffected — it is internal to a trial.

**What it buys, numerically:** the ~4.5-day serial study above becomes roughly
7 hours at 16 workers, minus the TPE degradation. That is the difference between
"we retune when we must" and "retuning is part of the run".

### Stage 4 — Distributed LightGBM training

**Trigger:** when the binned training matrix no longer fits one node's memory.

**It is not warranted, and the arithmetic says so.** LightGBM bins features into
at most 255 buckets and stores the binned dataset as roughly one byte per
value. The feature contract is 19 columns. At full HMDA scale with three
training years — call it 60M rows — the binned dataset is about
60M × 19 × 1 B ≈ **1.1 GB**. Even the pre-binning float representation is
60M × 8 numerics × 8 B ≈ 3.8 GB plus the categoricals. Both fit a single
large-memory node with room to spare.

So: do not distribute training. Distributing it would add an allreduce per split
decision, make the result sensitive to data partitioning, and buy nothing. If a
future feature contract grows to hundreds of columns, or the cohort filters are
dropped so the row count multiplies, revisit — `lightgbm.dask` or the Ray
integration are the paths — but today, and at 100× today, one node is correct.

### Stage 5 — Databricks when the data already lives in a lakehouse

**Trigger:** the organisation already holds HMDA (or its internal equivalent) as
a governed table. Then the question is not "how do we process this" but "where
does the boundary go".

**Our answer:**

* **Unity Catalog is the source of record** for the raw and cleaned tables. The
  stage-2 Spark cleaning runs as a Databricks job and writes a cleaned Delta
  table, partitioned as in stage 1.
* **Domino reads a pinned Delta version**, not "latest" — either through a
  Domino Data Source or the Databricks SQL connector. The Delta version number
  is the analogue of today's `input_sha256` in the cleaning manifest, and it
  goes into `run.json` the same way.
* **Domino owns everything downstream**: training, the Optuna study, SHAP, the
  fairness audit, MLflow tracking, the Model Registry version, the model card,
  the Flow lineage and the promotion gate. These are the governance artifacts; a
  regulator asking "how was this model built and who approved it" is asking
  about this half.
* **The handoff is not trusted.** `assert_no_leakage` runs again on the frame
  Domino actually receives. An upstream table being *named* "cleaned" is not
  evidence that the leakage policy was applied to it, and the guard costs
  microseconds.

The split is clean because the pipeline already has a seam at cleaned Parquet.
If that seam did not exist, this would be a rewrite instead of a configuration.

## What does not change at any scale

This is the point worth making loudest: **the governance surface is
scale-invariant.**

| Artifact | Why scale does not touch it |
|---|---|
| The leakage policy (`LEAKY_COLUMNS`, `LEAKY_PREFIXES`, `assert_no_leakage`) | A set-membership test over *column names*. Cost is O(columns), not O(rows) — identical at 125k rows and 125M. |
| The feature contract (19 features: 8 numeric, 7 indicator, 4 categorical) | A list in `pipeline/config.py`. Spark, Ray and Databricks all consume the same list. |
| Protected-attribute exclusion (ECOA / Reg B) | Race, ethnicity, sex and age stay out of the feature matrix and are retained for monitoring only. A bigger cluster does not change what is lawful to model on. |
| The target definition (`denied = 1 ⟺ action_taken == 3`) | A mapping over one column. |
| The temporal split (train 2021–23 / validate 2024 / holdout 2025) | Partition-by-year makes it *cheaper* at scale, not harder. |
| Metric definitions (`pipeline/metrics.py`) — ROC-AUC, AUC-PR, denial recall/precision, Brier, the threshold rule | Mathematical definitions. Only the *estimator* of the confidence interval changes (stage 2). |
| The fairness decomposition (`pipeline/fairness.py`) — adverse impact ratio against the White reference group, four-fifths rule, group calibration, the proxy probe | Group-level aggregations. More rows means tighter intervals and more groups clearing the minimum-count floor, which makes the audit *better*, not different. |
| The promotion gate's checks (`flows/stages/promotion_gate.py`) | Operates on summary numbers, not rows. |

A reviewer who understood the governance story at 125,000 rows understands it at
125 million. That is deliberate: everything that defines what the model is
allowed to see lives in one 140-line config file, and nothing in the scaling
plan touches it.

## What we have not tested

Stated plainly, because the rest of this document is projection:

* **No full-year HMDA file has ever been read here.** The CFPB archive URLs
  returned HTTP 403 from this workspace (`docs/HMDA_SOURCE.md`). Every row count
  and file size for the full LAR is quoted from the public documentation, not
  measured.
* **No Spark cluster and no Ray cluster was provisioned.** The Spark port, the
  `approxQuantile` drift re-baselining and the distributed Optuna study are
  designs, not runs.
* **No partitioned Parquet layout was written.** The partition-count and
  file-size estimates are arithmetic.
* **Every throughput number above is a linear extrapolation** from a single-core
  run on a 125,000-row sample. Real behaviour will be worse than linear in at
  least two places we can name — Parquet read amplification once partitions are
  small, and TPE degradation under parallelism — and we have not quantified
  either.
* **The `_parse_dti` Spark equivalence has not been differentially tested**,
  which is the single highest-risk item in the plan: it fails silently rather
  than loudly.
* **The RDBStorage-backed Optuna study has not been run** even at current scale,
  so the claim that the pruner coordinates correctly across workers is from the
  Optuna documentation, not from our own evidence.

The cheapest way to retire most of this uncertainty is a one-year full-file run:
download one filing year, do stage 1 only, and measure. That single experiment
replaces half the numbers above with facts.
