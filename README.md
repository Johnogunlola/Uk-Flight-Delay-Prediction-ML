# Uk-Flight-Delay-Prediction-ML
ML framework comparing LightGBM, XGBoost, CatBoost, Random Forest and Logistic Regression to predict UK airport delays (2019–2024), with SHAP explainability and an ATM decision-support framework.

![Python](https://img.shields.io/badge/python-3.x-blue)
![Models](https://img.shields.io/badge/models-LightGBM%20%7C%20XGBoost%20%7C%20CatBoost%20%7C%20RF%20%7C%20LR-orange)
![Explainability](https://img.shields.io/badge/explainability-SHAP-purple)
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11773603-00629B)](https://ieeexplore.ieee.org/abstract/document/11773603)
![License](https://img.shields.io/badge/license-MIT-green)

> A machine learning framework that predicts UK airport delays and cancellations from monthly CAA punctuality data (2019–2024), compares five models under leakage-safe, time-aware validation, and uses SHAP to turn predictions into actionable decisions for airlines, air traffic controllers and airport operators. The best model, LightGBM, reaches 96.9% accuracy on the binary delay task.

**Published paper:** [AI-Driven Flight Delay Prediction: A Strategic Framework for Mitigation and Prevention in Air Traffic Management](https://ieeexplore.ieee.org/abstract/document/11773603) (IEEE Xplore)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Proposed ATM Decision-Support Framework](#proposed-atm-decision-support-framework)
- [Conclusion](#conclusion)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Flight delays and cancellations hurt operational efficiency, passenger satisfaction and airline finances. They drive crew overtime, aircraft repositioning costs and passenger compensation, and they reduce the resilience of air traffic management (ATM) systems. Advances in machine learning make early delay forecasting possible, but adoption is held back by limited model interpretability, difficulty integrating with existing ATM systems, and poor generalisability.

**What this project does.**

- Benchmarks five ML models (LightGBM, XGBoost, Random Forest, CatBoost, Logistic Regression) on UK airport data from 2019 to 2024.
- Covers an unusual period of disruption: the COVID-19 collapse in traffic (2020–2021) and the post-pandemic recovery.
- Runs both **binary** (delayed vs. not delayed) and **multi-class** classification tasks.
- Uses **SHAP** to explain which operational signals drive predictions.
- Proposes a **closed-loop decision-support framework** that links predictions and explanations to actions for ATM stakeholders.

**Who it is for.** Airlines (scheduling, passenger communication), air traffic controllers (traffic flow and slot coordination), airport operators (gates, staffing, resources) and policymakers considering AI adoption in ATM.

**Tech stack.** Python, scikit-learn, LightGBM, XGBoost, CatBoost, SHAP, pandas, NumPy, Matplotlib.

<img width="964" height="479" alt="image" src="https://github.com/user-attachments/assets/5ad7e194-0a72-4040-9049-520b1f97540d" />

*Total flights per year in the UK (2019–2024). Volumes fall sharply in 2020–2021 and recover from 2022.*

---

## Objectives

**Aim:** evaluate how effective AI models are at predicting and mitigating flight delays in the context of air traffic management.

1. Identify the primary causes of flight delays and their impact on ATM.
2. Review existing methods and AI models for flight delay prediction.
3. Assess the predictive accuracy of LightGBM, XGBoost, Random Forest, CatBoost and Logistic Regression.
4. Develop a strategic framework that integrates AI-driven predictions into decision-making and operational strategies.

**Contributions**

- A time-based validation comparison of five ML models, quantifying performance trade-offs for operational delay analytics.
- SHAP explainability to identify stable delay drivers and support transparency for adoption.
- An ATM-oriented framework linking predictions and explanations to actionable interventions and monitoring across stakeholders.

---

## Data Sources

| Item | Details |
|---|---|
| **Source** | UK Civil Aviation Authority (CAA), [UK flight punctuality statistics 2024](https://www.caa.co.uk/data-and-analysis/uk-aviation-market/flight-punctuality/uk-flight-punctuality-statistics/2024/) |
| **Granularity** | One record per airport per month |
| **Coverage** | UK airports, 2019–2024 |
| **Data accessed** | 22 May 2025 |
| **Licence / terms** | Check the CAA's terms of use before redistributing the raw data |

**Key variables** (aggregated indicators):

- Operated flights, cancelled flights, unmatched flights
- Average delay (minutes), which defines the prediction targets
- Delay-band shares, i.e. the percentage of flights arriving early, 0–15, 16–30, 31–60, 61–120, 121–180, 181–360 and more than 360 minutes late
- Cancellation and unmatched-flight percentages
- Reporting airport and reporting period

<img width="974" height="714" alt="image" src="https://github.com/user-attachments/assets/e729cc82-0012-43c3-84fa-5e22f7aaaa5b" />

**Data preparation**

- Rows missing target-defining values (e.g. average delay) are removed to give one clean modelling table used in every experiment.
- Missing predictor values are imputed using parameters fit on the training partition only (median for numeric, mode for categorical).
- Fields derived from future months, such as "previous-year-month" columns, are dropped.
- A `TotalFlights` feature is constructed: `Operated + Cancelled + Unmatched`.
- Categorical identifiers such as airport are encoded with encoders fit on training categories only. Unseen categories map to an "unknown" code.

**Limitations of the data**

- Monthly airport-level aggregates hide flight-level detail, so results are not directly comparable with per-flight studies.
- Weather, geopolitical and airline-specific variables are not included in this version.

---

## Methodology

### 1. Prediction tasks

**Binary delay classification.** A month is labelled delayed if its average delay exceeds 15 minutes:

$$
y_t =
\begin{cases}
1, & \text{AvgDelay}_t > 15 \\
0, & \text{AvgDelay}_t \le 15
\end{cases}
$$

**Multi-class classification.**

- *Delay severity (used for the reported results):* four ordered classes by average delay: Class 0 (≤ 0 min), Class 1 (1–30 min), Class 2 (31–120 min), Class 3 (> 120 min).
- *Operational status (defined in the methodology):* three classes, On-time / Delayed / Cancelled, where cancellation takes priority over delay.

### 2. Leakage prevention

Aggregated punctuality data can leak the answer, because some predictors (e.g. delay-band percentages) are computed from the same month's outcomes. To support genuine forecasting, a **one-step-ahead rule** is enforced: predictors for month *t* may only use information from months ≤ *t − 1*.

$$
z_t^{(1)} = z_{t-1} \qquad\qquad \bar{z}_t^{(k)} = \frac{1}{k}\sum_{i=1}^{k} z_{t-i}
$$

Only lag-1 and rolling-mean forms are allowed for metrics that reflect same-month outcomes. All preprocessing is a deterministic pipeline re-applied identically inside each temporal split.

### 3. Temporal validation

Random splitting is avoided because it places future months in the training set and inflates performance.

| Partition | Period |
|---|---|
| Training | 2019–2022 |
| Validation | 2023 |
| Test | 2024 |

Stability is also assessed with 5-fold blocked / expanding-window time-series cross-validation. Each fold trains on all months up to a cutoff and validates on the following block.

### 4. Models

| Model | Role |
|---|---|
| **LightGBM** | Gradient-boosted trees, prioritising scalability and fast training and inference |
| **XGBoost** | Gradient-boosted trees with a regularised objective for better generalisation |
| **CatBoost** | Boosting with ordered target statistics, which handles categorical variables well |
| **Random Forest** | Robust, noise-tolerant benchmark with intuitive feature importance |
| **Logistic Regression** | Interpretable linear baseline to contextualise the gains from ensembles |

### 5. Class imbalance

- The binary task is moderately balanced, so no aggressive resampling is used.
- For the multi-class task, class weights are computed on the training set only and passed to models that support them.
- A SMOTE sensitivity analysis is run only inside training folds, so no synthetic samples leak into validation or test data.

### 6. Explainability

SHAP provides global importance (mean absolute SHAP values) and class-conditional views (beeswarm plots) of how feature effects change with the operational state.

---

## Evaluation Metrics

| Metric | Why it is used |
|---|---|
| **Accuracy** | Overall correctness |
| **Precision** | Share of predicted positives that are correct |
| **Recall** | Share of actual positives that are recovered |
| **F1-score** | Harmonic mean of precision and recall |
| **AUC-ROC** (One-vs-Rest for multi-class) | Threshold-independent discrimination |
| **Macro-averaged precision / recall / F1** | Each class is scored separately then averaged equally, so the majority class does not dominate |
| **CV mean ± std and 95% CI** | Confirms rankings are stable rather than an artefact of the fold choice |

All metrics are computed on the held-out, chronologically later test period. The 95% confidence interval uses the Student-t critical value:

$$
\text{CI}_{95\%} = \bar{M} \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt{n}}
$$

---

## Results

### Binary classification (delayed vs. not delayed)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | CV Mean | CV Std |
|---|---|---|---|---|---|---|---|
| **LightGBM** | **0.969** | 0.965 | 0.960 | 0.962 | 0.997 | 0.968 | 0.001 |
| CatBoost | 0.969 | 0.966 | 0.958 | 0.962 | 0.997 | 0.968 | 0.001 |
| XGBoost | 0.968 | 0.966 | 0.958 | 0.962 | 0.997 | 0.968 | 0.001 |
| Random Forest | 0.967 | 0.964 | 0.958 | 0.961 | 0.996 | 0.968 | 0.001 |

<img width="1017" height="597" alt="image" src="https://github.com/user-attachments/assets/8ea4dfa2-7206-415c-acc4-a95fc09ab146" />

### Multi-class classification (delay severity)

| Model | Accuracy | Precision (M) | Recall (M) | F1 (M) | AUC (OvR) |
|---|---|---|---|---|---|
| **LightGBM** | **0.9421** | 0.9415 | 0.9398 | 0.9406 | 0.9942 |
| CatBoost | 0.9418 | 0.9410 | 0.9392 | 0.9400 | 0.9940 |
| XGBoost | 0.9415 | 0.9407 | 0.9389 | 0.9397 | 0.9939 |
| Random Forest | 0.9389 | 0.9382 | 0.9361 | 0.9371 | 0.9928 |

*(M) = macro-averaged. The result tables report the four tree-based models; Logistic Regression is used as the linear baseline.*

![Model performance comparison](images/fig9_model_performance.png)

### Comparison with prior work

| Study | Approach | Reported performance |
|---|---|---|
| Chaudhuri et al. (SESAR Innovation Days, 2024) | Attention-based deep learning on real-time trajectories | ~91% accuracy, 0.96 AUC |
| Afrane et al. (IDEAS 2025) | Deep learning / network-aware ensembles | Up to 91.8% accuracy, 96.8% AUC |
| **This work** | Gradient-boosted trees on airport-month aggregates | ~96.8–96.9% accuracy, ~0.996–0.997 AUC |

These figures are not like-for-like. Monthly airport-level aggregates are less noisy and easier to separate than per-flight outcomes.

---

## Key Insights

### Descriptive findings

1. **Delays rose permanently after COVID-19.** Median delay fell to about 8 minutes in 2020 as traffic collapsed, then jumped to about 20 minutes by 2022 and stayed higher afterwards.
2. **Most delays are short to moderate.** The largest share of flights (about 9.5%) falls in the 16–30 minute late band.
3. **Summer, not winter, is worst.** Average delay peaks in summer (17.1 min) versus winter (13.3 min), spring (12.4 min) and autumn (13.0 min). This points to peak-season capacity constraints rather than weather as the main driver.
4. **Busier airports are more delayed.** Average delay percentage is 59.1% for high-traffic airports (> 400,000 flights per year), 56.5% for medium-traffic and 42.0% for low-traffic (< 100,000 flights).
5. **Volume is not destiny.** Heathrow keeps moderate delays despite very high throughput, which suggests operational efficiency and capacity management matter as much as raw volume.
6. **Airport hot spots.** Gatwick has the highest average delay among the top ten (about 17.5 min). Bristol, Birmingham, Luton and Gatwick show the highest delay rates (about 0.65–0.68).

![Delay distribution by season](images/fig6_delay_by_season.png)

### Model findings

7. **Ensembles are consistently strong and closely matched.** LightGBM is best overall on both tasks, with CatBoost and XGBoost essentially tied. Cross-validation standard deviations are around 0.001, so the ranking is stable.
8. **Cancellation intensity and delay composition are the top signals.** SHAP ranks cancellation percentage as the most influential feature, followed by the delay-band variables (short and medium delays).
9. **Feature effects change by class.** High cancellation rates push predictions toward long-delay outcomes, while the 16–30 minute band matters most in the short-to-medium transition.

<img width="782" height="527" alt="image" src="https://github.com/user-attachments/assets/6a4604ca-cba2-4c77-b0ee-0bef4a513035" />


---

## Proposed ATM Decision-Support Framework

The framework is a closed loop that turns predictions into stakeholder actions and learns from outcomes.

<img width="663" height="652" alt="Fig 15 2" src="https://github.com/user-attachments/assets/db3c2851-8bfd-428a-824b-e7ec281f963b" />


| Layer | Contents |
|---|---|
| **1. Data input** | Historical flight and traffic volumes, weather conditions, seasonal indicators, delay minutes and cancellations |
| **2. AI prediction system** | Ensemble ML models combined with SHAP explainability |
| **3. Prediction outputs** | Flight-status classification, delay-duration estimates, probability / risk scores |
| **4a. Airlines** | Crew scheduling optimisation, flight re-routing, passenger communication |
| **4b. Air traffic control / ATM** | Traffic flow management, slot coordination, traffic re-routing |
| **4c. Airport operators** | Gate assignments, resource planning, staffing optimisation |
| **5. Feedback loop** | Real-time outcomes feed back into the data layer for monitoring, drift detection and periodic retraining |

---

## Conclusion

**Summary.** Ensemble models, led by LightGBM, predict UK airport delays accurately across a period that includes the COVID-19 shock and recovery. Pairing them with SHAP gives explanations that operational teams can act on, and the proposed framework connects those predictions to concrete decisions for airlines, air traffic control and airport operators.

**Limitations**

- The near-ceiling AUC values should be read alongside feature-availability constraints. Any forecasting deployment must use only lagged and rolling features (see [Leakage prevention](#2-leakage-prevention)) so that scores reflect true forward predictability rather than same-month outcome information.
- Results come from monthly, airport-level aggregates, not individual flights.
- The framework has been evaluated offline only, not in a live ATM environment.

**Future work**

- Add real-time weather updates, geopolitical factors and airline-specific operational constraints to improve generalisability.
- Move from offline evaluation to live implementation in operational ATM settings.
- Support standardised regulatory frameworks that encourage ethical deployment of AI in ATM.

---

## Getting Started

> Update the commands and file names below to match your actual repository.

```bash
# Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

Core dependencies: `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `shap`, `imbalanced-learn`, `matplotlib`, `seaborn`, `jupyter`.

**Data:** download the CAA punctuality statistics (link in [Data Sources](#data-sources)) and place the files in `data/raw/`.

**Run:**

```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## Repository Structure

> Suggested layout. Adjust to match your repository.

```
<repo-name>/
├── data/
│   ├── raw/              # CAA punctuality files (not committed if licence restricts)
│   └── processed/        # Cleaned airport-month table
├── notebooks/            # EDA, modelling and SHAP analysis
├── src/                  # Preprocessing, feature engineering, training, evaluation
├── images/               # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you use this work, please cite the paper:

```
J. O. Ogunlola, O. A. Ojo, A. O. Akande, D. N. Samuel, and A. E. Adesola,
"AI-Driven Flight Delay Prediction: A Strategic Framework for Mitigation and
Prevention in Air Traffic Management," [Conference/Journal name], [Year].
[Online]. Available: https://ieeexplore.ieee.org/abstract/document/11773603
```

```bibtex
@inproceedings{ogunlola_flight_delay_atm,
  author    = {Ogunlola, John Olalere and Ojo, Olayinka Anthony and Akande, Afeez Oluwaseun and Samuel, Daniel Ndifreke and Adesola, Adedeji Edward},
  title     = {{AI-Driven Flight Delay Prediction: A Strategic Framework for Mitigation and Prevention in Air Traffic Management}},
  booktitle = {[Conference name]},
  year      = {[Year]},
  doi       = {[DOI]},
  url       = {https://ieeexplore.ieee.org/abstract/document/11773603}
}
```

---

## Authors

Research and Doctoral College, University of Greater Manchester, Bolton, United Kingdom.

| Author | ORCID |
|---|---|
| John Olalere Ogunlola | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Olayinka Anthony Ojo | [0000-0003-3209-549X](https://orcid.org/0000-0003-3209-549X) |
| Afeez Oluwaseun Akande | [0009-0004-7412-4222](https://orcid.org/0009-0004-7412-4222) |
| Daniel Ndifreke Samuel | [0009-0001-2271-6590](https://orcid.org/0009-0001-2271-6590) |
| Adedeji Edward Adesola | [0009-0001-8666-8292](https://orcid.org/0009-0001-8666-8292) |

**Contact:** open an issue on this repository, or email the lead author at johnogunlola@ieee.org.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details. The underlying CAA data is subject to the CAA's own terms of use.

---

## Acknowledgements

- UK Civil Aviation Authority for the punctuality statistics.
- The authors of LightGBM, XGBoost, CatBoost, scikit-learn and SHAP.
- Research and Doctoral College, University of Greater Manchester.
