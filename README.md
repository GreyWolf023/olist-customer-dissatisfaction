# Predicting Customer Dissatisfaction & Segmenting Orders (Olist E-Commerce)

An end-to-end data mining and machine learning case study analysing **95,823 delivered orders** from the Brazilian Olist marketplace (`2016–2018`) to answer two operational questions:
1. **Risk Prediction (Supervised):** Can order, delivery, product, payment, and location features identify orders likely to receive a dissatisfied review (`1–2 stars`)?
2. **Order Segmentation (Unsupervised):** What natural order segments exist, and how does customer dissatisfaction differ across them?

> **Project Context & Attribution:** Completed as an MSc Information Technology group project (*Data Mining and Machine Learning on Real-World Data*) at the **University of the West of Scotland (UWS)**.  
> **My Role (Maduakonam Emeka Alexander):** Led **Interpretation, Business Recommendations, Limitations, Ethics/Bias Analysis, and Reporting (Task 5)**—separating empirical evidence from interpretation, verifying reported numbers against Python outputs, and translating model metrics into operational triage decisions.  
> **Teammates:** Olawale Olaniyi Abdul (Data Preparation & Pipeline), Joy Omoduwa Igene (EDA, Visualisation & Classification), Adedoyin Esther Adesokan (K-Means Clustering & Orange Cross-Check), Iheoma Peace Nwanosike (Quality Assurance & Verification).  
> *(Shared publicly for portfolio demonstration; student identifiers removed.)*

---

## Executive Summary & Key Findings

- **Dataset Scale & Class Imbalance:** Across 9 relational tables (`99,441` raw orders), cleaning and deduplication produced **95,823** delivered, reviewed orders (`12.8%` dissatisfied / `1–2 stars`; `87.2%` satisfied / `3–5 stars`).
- **Strongest Signal — Delivery Lateness:** Dissatisfaction rises from **9.0%** (7+ days early) and **10.2%** (<7 days early) to **36.1%** (up to 7 days late) and **78.4%** (7+ days late).
- **Hidden Secondary Driver — Multi-Item Complexity:** Unsupervised K-means segmentation (`k = 4`) uncovered a segment of **multi-item, high-freight orders** (`7.3%` of orders) that arrive **97% on time** yet experience the **highest dissatisfaction rate (26.2%)**—pointing to split-shipment, packaging, or item-level issues unrelated to lateness.
- **Triage Over Naive Rules:** On a held-out test set (`19,165` orders), a class-weighted **Random Forest** achieved **ROC-AUC 0.758** and **F1 0.433** (`53.7%` recall; flagging `18.9%` of orders at **2.8x** the `12.8%` base rate), outperforming a simple *"flag every late order"* rule (`Recall 0.336`, `F1 0.413`, `ROC-AUC 0.647`) in risk ranking and coverage.

---

## Visual Highlights

| Delivery Timeliness vs Dissatisfaction | Dissatisfaction by Order Segment (`k = 4`) |
|---|---|
| ![Dissatisfaction rate by delivery timeliness](figures/2_rate_by_lateness.png) | ![Dissatisfaction rate by order cluster](figures/7_cluster_dissatisfaction.png) |

| Top 10 Random Forest Feature Importances | ROC Curves (Held-Out Test Set) |
|---|---|
| ![Top 10 feature importances](figures/10_feature_importance.png) | ![ROC curves](figures/9_roc_curves.png) |

| Random Forest Confusion Matrix (Test Set) | Product Categories (Lowest vs Highest) |
|---|---|
| ![Confusion matrix](figures/8_confusion_matrix.png) | ![Dissatisfaction by product category](figures/4_rate_by_category.png) |

*(Additional plots—class balance, delivery time density, feature correlations, elbow/silhouette curves, and Orange validation outputs—are available in [`figures/`](figures/).)*

---

## Dataset & Leakage-Free Pipeline

- **Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (`CC BY-NC-SA 4.0`). See [`data/README.md`](data/README.md) for setup instructions.
- **Tables Integrated:** `orders`, `customers`, `order_items`, `order_payments`, `order_reviews`, `products`, `sellers`, `geolocation`, and `category_translation`.
- **Key Data Cleaning Decisions:**
  - Collapsed `261,831` duplicate geolocation rows (`26.2%` of `1,000,163`) to `19,015` unique zip-code prefixes via mean coordinates.
  - Retained only the latest review per order (`551` repeated `order_id` records) and excluded undelivered/unreviewed orders (`768` without reviews, `2,965` without delivery dates, `1` without payment record).
  - Kept `610` products missing category metadata under `"unknown"` (which showed `16.7%` dissatisfaction).
- **Preventing Leakage:** Stratified `80/20` train/test split (`76,658` / `19,165`, `random_state=42`) performed *before* median weight imputation, numeric standardisation, and one-hot encoding, all fitted inside 5-fold stratified cross-validation pipelines.

---

## Model Results (Held-Out Test Set, `n = 19,165`)

| Approach | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline: Always "Satisfied" | 0.872 | 0.000 | 0.000 | 0.000 | 0.500 |
| Baseline: Random (Class Ratio) | 0.776 | 0.124 | 0.123 | 0.124 | 0.497 |
| Rule: Flag Every Late Order | — | 0.536 | 0.336 | 0.413 | 0.647 |
| Logistic Regression (Weighted) | 0.806 | 0.338 | 0.536 | 0.415 | 0.750 |
| **Random Forest (Weighted)** | **0.820** | **0.363** | **0.537** | **0.433** | **0.758** |

- **Cross-Tool Validation:** Results were independently replicated in **Orange Data Mining** ([`workflows/olist_orange_workflow.ows`](workflows/olist_orange_workflow.ows); Logistic Regression `ROC-AUC 0.750 / F1 0.415`; Random Forest `ROC-AUC 0.759 / F1 0.443`), confirming findings were not tool-specific.
- **Operational Cost Trade-Off:** Because roughly 6 in 10 Random Forest alerts are false alarms (`2,310` false positives vs `1,317` true positives), the model should trigger **low-cost proactive support** (such as delay notifications or check-ins), not expensive interventions.

![Orange cross-check workflow](figures/11_orange_workflow.png)

---

## Order Segmentation (`k = 4`, Target Excluded)

| Segment | Orders (Share) | Price | Freight | Delivery Days | Late % | Avg Items | Dissatisfied % |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cluster 0:** Slow & often late | 22,632 (23.6%) | 88.34 | 18.27 | 19.9 | 29% | 1.03 | **23.7%** |
| **Cluster 1:** Fast, low-value | 47,453 (49.5%) | 56.90 | 14.58 | 7.6 | 1% | 1.02 | **6.8%** |
| **Cluster 2:** High-value, instalments | 18,757 (19.6%) | 189.90 | 23.31 | 10.8 | 3% | 1.06 | **9.9%** |
| **Cluster 3:** Multi-item, high freight | 6,981 (7.3%) | 148.79 | 36.95 | 10.1 | 3% | 2.57 | **26.2%** |

*(Silhouette score `0.223` indicates overlapping, descriptive clusters—useful for operational profiling rather than rigid customer boundaries.)*

---

## Evidence → Interpretation → Actionable Recommendations

| Evidence | Interpretation | Recommended Action |
|---|---|---|
| Dissatisfaction jumps from `9.0%` (7+ days early) to `78.4%` (7+ days late); delivery features carry ~75% of RF importance | Delivery delay is strongly associated with dissatisfaction (association, not causal proof) | Trigger proactive delay alerts; review ETA accuracy and carrier SLAs on slow routes |
| Multi-item/high-freight cluster (`7.3%`) is `97%` on time yet has the highest dissatisfaction (`26.2%`) | Order complexity creates a second failure mode independent of late delivery | Audit multi-item fulfilment (split shipments, packaging, missing items, tracking clarity) |
| `office_furniture` (`21.8%`), `"unknown"` listings (`16.7%`), RJ (`18.3%`), and MA (`19.9%`) exceed average | Bulky freight, poor listing completeness, or regional logistics gaps may drive risk | Improve seller listing completeness checks; target regional carrier support (never penalise regions) |

---

## Limitations, Ethics & Next Steps

- **Post-Delivery Timing:** Features like `delivery_days` and `delay_days` are known only at delivery; a **pre-delivery early-warning model** using purchase-time features (seller history, distance, weight, ETA) is the natural next iteration.
- **Fairness & Privacy:** Customer state (`RJ`, `MA`, `SP`) can act as a socio-economic proxy—predictions must drive support, never service penalties. Free-text review comments were excluded to protect privacy.
- **Future Work:** Temporal validation (train earlier months, test later months), split-shipment flags for multi-item orders, gradient boosting with threshold optimisation tied to intervention costs.

---

## Repository Structure

```text
olist-customer-dissatisfaction/
├── README.md
├── .gitignore
├── data/
│   └── README.md                         # Instructions & Kaggle dataset link (raw CSVs excluded)
├── notebooks/
│   └── Olist_dm_analysis.ipynb           # Full EDA, CV pipelines, RF/LR benchmarks, K-means & plots
├── workflows/
│   └── olist_orange_workflow.ows         # 11-node Orange workflow for independent cross-validation
└── figures/                              # 10 Python matplotlib plots + 4 Orange validation outputs
```
