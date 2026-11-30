# BCG-X-Data-Science-Virtual-Internship
Data science job simulation completed through BCG X and Forage
<div align="center">

# ⚡ PowerCo — Customer Churn Analysis

**Junior Data Scientist case · EDA → Feature Engineering → Modelling → Business verdict**

![Status](https://img.shields.io/badge/status-complete-brightgreen)
![Python](https://img.shields.io/badge/python-3.x-blue)
![Stack](https://img.shields.io/badge/stack-pandas%20%7C%20scikit--learn%20%7C%20seaborn-orange)
![Model](https://img.shields.io/badge/model-RandomForest-purple)

> **This README is interactive:** use the clickable contents below, expand the ▸ sections,
> and jump straight into any notebook or dataset. Nothing here is decoration — every number
> links back to something you can open and check.

</div>

---

## 🧭 Click to explore

| | Section | What you'll find |
|---|---|---|
| 1 | [⚡ 60-second brief](#-60-second-brief) | The answer before the details |
| 2 | [🗺️ Project pipeline](#-project-pipeline) | One picture of the whole workflow |
| 3 | [📂 File map](#-file-map) | Every file, with a link and a purpose |
| 4 | [🔬 Analysis, step by step](#-analysis-step-by-step) | **Expandable** notebook-by-notebook walkthrough |
| 5 | [📊 Model scorecard](#-model-scorecard) | Metrics, thresholds, confusion matrix, drivers |
| 6 | [💼 Business verdict](#-business-verdict) | Situation → complication → recommendation |
| 7 | [🛠️ Run it yourself](#-run-it-yourself) | Setup + copy-paste commands |
| 8 | [⚠️ Caveats](#-caveats--assumptions) | What to challenge in an interview |
| 9 | [✅ Self-check](#-self-check) | **Expandable** Q&A to test your understanding |

---

## ⚡ 60-second brief

<div align="center">

| 👥 Customers | 🚨 Churned | 📈 Churn rate | 🧬 Model features | 🎯 Test ROC-AUC | 🚀 Top-20% shortlist catches |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **14,606** | **1,419** | **9.7%** | **61** | **0.7065** | **47% of churners** |

</div>

> **Verdict in one line:** the model is **good enough to rank risk, not to decide autonomously**.
> At the default 0.5 cutoff it catches only 6 of 355 test churners (recall 1.7%); at a
> business-tuned cutoff of **0.128** it flags ~20% of customers and catches **47%** of churners.
> Use it to prioritise a *pilot* retention campaign — not to send blanket discounts.

<details>
<summary>▸ Why accuracy is the wrong headline metric here (click)</summary>

If we predicted "nobody churns", we would be right **90.3%** of the time — because only 9.7%
of customers actually churn. Our model scores **90.4% accuracy**, i.e. essentially the same as
doing nothing, while identifying almost no churners. That is why the analysis leads with
**ROC-AUC**, **PR-AUC**, **recall** and **F1** instead.

</details>

---

## 🗺️ Project pipeline

```mermaid
flowchart TD
    A["client_data.csv<br/>14,606 rows · 26 cols<br/>one row per client"] --> C
    B["price_data.csv<br/>193,002 rows · 8 cols<br/>12 monthly snapshots per client"] -->|"aggregate: 12 months → 1 client<br/>variance &amp; trend features"| C
    C["clean_data_after_eda.csv<br/>44 cols · merged, cleaned"] --> D
    D["FeatureEngineering<br/>drop redundant · parse dates · encode categories · build eng_* features"] --> E
    E["data_for_predictions.csv<br/>61 predictors + churn label"] --> F
    F["ModelAndEvaluation<br/>stratified 75/25 split<br/>RandomForest + 5-fold GridSearchCV"] --> G
    G["Risk score per customer"] --> H{"threshold?"}
    H -->|"0.5 default"| I["6 churners caught · precision 1.0 · recall 1.7%"]
    H -->|"0.128 tuned"| J["725 flagged (19.9%) · recall 47% · F1 0.311"]
    J --> K["💼 Pilot: target top 20% with cheap, measured offers"]
```

---

## 📂 File map

| File | Role | Open it |
|---|---|---|
| `client_data (1).csv` | Raw client table: contracts, consumption, margins, churn label | [📄 open](<./client_data (1).csv>) |
| `price_data (1).csv` | Raw monthly prices (12 months of 2015) | [📄 open](<./price_data (1).csv>) |
| `clean_data_after_eda (2).csv` | Cleaned & merged client-level table (14,606 × 44) | [📄 open](<./clean_data_after_eda (2).csv>) |
| `data_for_predictions (3).csv` | Final modelling matrix (14,606 × 63, incl. id/churn/index) | [📄 open](<./data_for_predictions (3).csv>) |
| `PowerCo_EDA.ipynb` | Task 2 — data understanding & visualisation | [📓 open](<./PowerCo_EDA.ipynb>) |
| `PowerCo_FeatureEngineering.ipynb` | Task 3 — cleaning, feature design, join logic | [📓 open](<./PowerCo_FeatureEngineering.ipynb>) |
| `PowerCo_ModelAndEvaluation.ipynb` | Task 4 — Random Forest, metrics, threshold, importance | [📓 open](<./PowerCo_ModelAndEvaluation.ipynb>) |
| `PowerCo_Executive_Summary.pptx` | Client-facing story deck | [📊 open](<./PowerCo_Executive_Summary.pptx>) |
| `PowerCo_Executive_Summary.pdf` | Read-only version of the deck | [📕 open](<./PowerCo_Executive_Summary.pdf>) |
| `Executive Summary Template.pptx` | Original template used for the deck | [📎 open](<./Executive Summary Template.pptx>) |

---

## 🔬 Analysis, step by step

<details>
<summary>1️⃣ EDA — "get to know the data" · <code>PowerCo_EDA.ipynb</code></summary>

**Four steps:** import packages → load data → descriptive statistics → visualisation.

**What we found**

| Check | Result |
|---|---|
| Client table | 14,606 unique clients, 26 columns, no duplicate ids |
| Price table | 193,002 rows, 16,096 ids, 12 months in 2015 |
| Join issue | 1,490 price-only ids have no client record → aggregate then left-join on `id` |
| Churn | 1,419 churners = 9.7% → imbalanced target |
| Hidden missing | `'MISSING'` string in `channel_sales` (3,725) and `origin_up` (64) — *not* real nulls to pandas |
| Dates | `date_activ`, `date_end`, `date_modif_prod`, `date_renewal` are text → need `pd.to_datetime` |
| Shape | consumption & margin columns are strongly right-skewed |

**Charts used (and why):**

- stacked bar → overall churn split; bar → churn by gas contract and sales channel
- histogram → skewed numeric distributions by churn
- line → average price movement across the 12 monthly dates
- heatmap → redundant numeric pairs before feature engineering

> ⚠️ No data-description document was supplied. Column meanings in the notebook are inferred
> from dtypes, value ranges and standard PowerCo case conventions — flag this explicitly.

</details>

<details>
<summary>2️⃣ Feature engineering — "make the data learnable" · <code>PowerCo_FeatureEngineering.ipynb</code></summary>

Four questions, four answers:

**❓ Can we remove columns?** Yes — `id` (identifier), `margin_gross_pow_ele` (0.9999 correlated
with net margin), and 6 total-price columns that are exactly `var + fix`. Hidden `'MISSING'`
strings become real `NaN`/own category. No constant columns were found.

**❓ Can we expand using existing columns?** Yes — dates become year / month / day / day-of-year
plus business durations relative to the snapshot date **2016-01-29**: `tenure_days`,
`days_since_modif`, `days_to_renewal`, `days_to_end`. `has_gas` → 0/1; hashed categories → one-hot.

**❓ Can we combine columns?** Yes — prefixed `eng_`-style features: actual minus forecast
consumption, recent-vs-average usage, net margin per unit consumed, peak premium, 6m-vs-year
price volatility, and `log1p` transforms for skewed columns. Checked via churn correlation and a
5-fold logistic-regression AUC before/after (a sanity check, *not* final model selection).

**❓ Can we combine the datasets?** Yes — aggregate 12 monthly price rows per client into
variance features (`var_year_*`, `var_6m_*`) and left-join on the hashed key `id`.

> 🔍 Caveat: rebuilt `var_year_*` columns match to floating-point precision, but 26 clients differ
> slightly on 6-month variances because they have only 10–11 price records.

</details>

<details>
<summary>3️⃣ Modelling — "train honestly" · <code>PowerCo_ModelAndEvaluation.ipynb</code></summary>

- **Split:** 75% train / 25% test (10,954 / 3,652), **stratified** to preserve the 9.7% churn rate.
- **Model:** Random Forest — handles non-linearity, needs no scaling, but is less interpretable.
- **Tuning:** GridSearchCV, **5-fold stratified CV**, scoring = ROC-AUC, on training data only.
  Grid: `n_estimators=[500]`, `max_depth=[10, None]`, `min_samples_leaf=[1, 10]`,
  `class_weight=[None, "balanced"]`.
- **Winner:** `{'class_weight': None, 'max_depth': 10, 'min_samples_leaf': 1, 'n_estimators': 500}`
  → CV ROC-AUC **0.6864**. The test set stayed untouched until final evaluation.
- **Output:** churn probability per customer → choose a threshold that matches retention budget.

</details>

---

## 📊 Model scorecard

| Metric | Default threshold (0.5) | Business-tuned (0.128) | Why it matters |
|---|---:|---:|---|
| Accuracy | 0.9044 | — | Baseline "never churn" = 0.9028 → not informative |
| Precision (churn) | 1.0000 | 0.2317 | Wasted retention budget on loyal customers |
| Recall (churn) | 0.0169 | **0.4732** | Share of churners we actually catch |
| F1 (churn) | 0.0332 | **0.3111** | Balanced precision/recall summary |
| ROC-AUC | **0.7065** | — | Ranking quality across all thresholds |
| PR-AUC (AP) | **0.2566** | — | 2.6× the 9.7% base rate on the minority class |
| Customers flagged | 6 / 3,652 | 725 / 3,652 (19.9%) | Size of the outreach shortlist |

**Confusion matrix at 0.5:** TN 3,297 · FP 0 · FN 349 · TP 6.

<details>
<summary>▸ Top 15 drivers of the predictions (Random Forest importance)</summary>

| # | Feature | Importance | # | Feature | Importance |
|---:|---|---:|---:|---|---:|
| 1 | `margin_net_pow_ele` | 0.0546 | 9 | `pow_max` | 0.0304 |
| 2 | `margin_gross_pow_ele` | 0.0536 | 10 | `cons_last_month` | 0.0296 |
| 3 | `forecast_meter_rent_12m` | 0.0425 | 11 | `var_year_price_off_peak` | 0.0290 |
| 4 | `net_margin` | 0.0417 | 12 | `off_peak_mid_peak_var_mean_diff` | 0.0265 |
| 5 | `cons_12m` | 0.0410 | 13 | `months_modif_prod` | 0.0262 |
| 6 | `forecast_cons_12m` | 0.0341 | 14 | `off_peak_peak_var_mean_diff` | 0.0259 |
| 7 | `months_activ` | 0.0334 | 15 | `offpeak_diff_dec_january_energy` | 0.0246 |
| 8 | `var_year_price_off_peak_var` | 0.0307 | | | |

**Business reading:** thin margins, short tenure, low/recent consumption and price changes are
the strongest signals. Importance ≠ causation — use it to design tests, not to justify automatic
price hikes.

</details>

<details>
<summary>▸ How to read ROC-AUC vs PR-AUC (click)</summary>

- **ROC-AUC 0.707** → a random churner scores higher than a random retained customer ~71% of the time.
- **PR-AUC 0.257** → with 9.7% prevalence, random ranking would give ~0.097; we get ~2.6× lift.
- With a rare positive class, PR-AUC is usually the more honest headline. ROC-AUC can look
  flattering because the huge negative class dominates the curve.

</details>

---

## 💼 Business verdict

> **SITUATION** — 14,606 SME customers, 1,419 churned (9.7%). Client records plus 12 months of
> pricing became a clean 61-feature dataset.
>
> **COMPLICATION** — churn is only observed after exit. A naive 90%-accurate model catches just
> 1.7% of churners. Short tenure, thin margin and price changes carry the signal.
>
> **QUESTION** — can churn be predicted well enough to act before customers leave?
>
> **ANSWER / RECOMMENDATION** — score customers monthly and target the **top 20% highest-risk**:
> that captures **47% of churners** (ROC-AUC 0.71, PR-AUC 0.26 vs 9.7% base rate). Run a pilot with
> cheap, measured offers; a 25% save rate implies ~**12% less churn (~170 accounts)**. Keep a
> control group — roughly 3 of 4 flagged customers would not have churned.

<details>
<summary>▸ What "good enough" does NOT mean</summary>

- ❌ Not an automated cancel/price/discount engine.
- ❌ Not a claim that high importance features *cause* churn.
- ✅ A ranked shortlist for a controlled retention experiment, with measurable uplift.

</details>

---

## 🛠️ Run it yourself

**Requirements:** Python 3.x, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, Jupyter.

```powershell
# 1. From this folder, install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 2. Launch the notebooks (keep the CSVs next to them)
jupyter notebook

# 3. Suggested reading order
#    PowerCo_EDA.ipynb → PowerCo_FeatureEngineering.ipynb → PowerCo_ModelAndEvaluation.ipynb
```

<details>
<summary>▸ Copy-paste snippet: rebuild the tuned-threshold shortlist</summary>

```python
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

df = pd.read_csv("./data_for_predictions (3).csv").drop(columns=["Unnamed: 0"])
y, X = df["churn"], df.drop(columns=["id", "churn"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    {"n_estimators": [500], "max_depth": [10, None],
     "min_samples_leaf": [1, 10], "class_weight": [None, "balanced"]},
    scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42),
    n_jobs=-1,
).fit(X_train, y_train)

model = search.best_estimator_
prob = model.predict_proba(X_test)[:, 1]

precision, recall, thresholds = metrics.precision_recall_curve(y_test, prob)
f1 = 2 * precision * recall / (precision + recall + 1e-9)
cutoff = thresholds[f1[:-1].argmax()]

shortlist = (X_test.assign(churn_prob=prob)
             .query("churn_prob >= @cutoff")
             .sort_values("churn_prob", ascending=False))
print(f"Cutoff {cutoff:.3f} → {len(shortlist):,} flagged of {len(X_test):,}")
```

</details>

---

## ⚠️ Caveats & assumptions

<details>
<summary>▸ Four things to disclose before presenting</summary>

1. **No official data description** was provided; column interpretations are inferred.
2. **Churn labels arrive after exit** — any retrospective model needs a prospective pilot to
   prove it works in time to intervene.
3. **26 clients** have incomplete 6-month price histories, causing tiny variance mismatches when
   rebuilding the cleaned file.
4. **Feature importance is not causality** and the model is a risk *ranker*; ~77% of flagged
   customers would not churn, so outreach must be cheap and tested against a holdout.

</details>

---

## ✅ Self-check

<details>
<summary>❓ Q1 — Why stratify the train/test split?</summary>

Because churn is only 9.7%. Stratification keeps the same class proportion in both sets so the
evaluation isn't distorted by an unlucky split.

</details>

<details>
<summary>❓ Q2 — Why is 90.4% accuracy not a win?</summary>

The "always retain" baseline already scores 90.3%. Accuracy barely moves, while recall is 1.7% —
the model finds almost none of the customers we care about.

</details>

<details>
<summary>❓ Q3 — Why lower the threshold from 0.5 to 0.128?</summary>

A missed churner costs more than an unnecessary cheap offer. Lowering the cutoff trades precision
for recall: 47% of churners caught by flagging ~20% of customers. The exact cutoff should follow
the retention budget and offer cost.

</details>

<details>
<summary>❓ Q4 — Why aggregate price_data before joining?</summary>

It has 12 rows per client (monthly). Joining it directly would multiply client rows by 12 and
leak future information. Aggregating to one row per client (variance/trend) keeps the grain clean.

</details>

---

<div align="center">

**Next step:** turn the ranked shortlist into a controlled retention pilot with a holdout group,
then measure save-rate uplift — not just model AUC.

[⬆ Back to top](#-powerco--customer-churn-analysis)

</div>
