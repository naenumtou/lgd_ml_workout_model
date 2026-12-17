# IFRS 9 LGD Models Framework via Advance Workout Approach

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![statsmodels](https://img.shields.io/badge/statsmodels-Statistical%20Modeling-red?style=for-the-badge)
![lifelines](https://img.shields.io/badge/lifelines-Behaviour%20Modeling-orange?style=for-the-badge&logo=pypi&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-3775a9?style=for-the-badge&logo=plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository implements a **Workout-based Loss Given Default (LGD)** model aligned with IFRS 9 Expected Credit Loss (ECL) requirements. The framework estimates **unbias LGD, forward-looking LGD and Residual LGD** by modeling recovery behavior, cashflow timing, resolution pathways, and macroeconomic relationships throughout the post-default lifecycle. It is designed for Stage 1, Stage 2, and Stage 3 impairment calculations and supports transparent, auditable, and production ready credit risk modeling suitable for regulatory and financial reporting purposes.

<p align="center">
<img width="1983" height="793" alt="การพัฒนาแบบจำลอง IFRS 9 LGD Model แบบ Workout period ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/58112a29-7b07-4a0e-bcb7-3232f193611e" />
</p>

## Overview
This project implements a Workout-based Loss Given Default (LGD) model designed to support IFRS 9 Expected Credit Loss (ECL) calculation. The framework estimates Unbias, Forward-looking LGD and Residual LGD by modeling post-default recovery behavior, recovery timing, resolution pathways, and discounted recovery cashflows throughout the collection lifecycle. By tracking how recoveries evolve over time since default and incorporating macroeconomic drivers, the approach provides a transparent and interpretable framework aligned with IFRS 9 requirements for forward-looking credit risk estimation.

The implementation emphasizes:
- Workout level transparency for auditability and model governance
- Cashflow based recovery estimation using discounted recovery cashflows and effective interest rates (EIR)
- Behavioral recovery modeling through separate modeling of:
  - Time to resolution model
  - Resolution type model
  - Cashflow recieve probability model and
  - Recovery amount model
- Forward-looking of macroeconomics integration using statistically selection
- Vectorized numerical computation for efficiency and scalability
- Flexible probability weighted recovery aggregation across multiple resolution pathways
- Residual LGD estimation for Stage 3 accounts based on remaining expected recoveries conditional on time already spent in default

The resulting LGD term structures can be directly used in Stage 1, Stage 2, and Stage 3 IFRS 9 ECL calculation. The project is intended to serve as a practical reference implementation for credit risk practitioners, model developers, and validators rather than a black-box model. All calculations, assumptions, and recovery mechanics are explicitly designed to support validation, backtesting, monitoring, and model explainability.

## Project Structure
```
lgd_ml_workout_model/
├── model/                                   #Trained models (pkl.)
│   ├── unbias_aft_model.pkl
│   ├── unbias_res_type_model.pkl
│   ├── unbias_res_type_encoder.pkl
│   ├── unbias_cf_hazard_model.pkl
│   ├── unbias_cf_amount_model.pkl
│   ├── fwl_aft_model.pkl
│   ├── fwl_res_type_model.pkl
│   ├── fwl_res_type_encoder.pkl
│   ├── fwl_cf_hazard_model.pkl
│   └── fwl_cf_amount_model.pkl
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_unbias_lgd.ipynb
│   ├── 03_fwl_lgd.ipynb
│   └── 04_residual_lgd.ipynb
├── src/
│   ├── data_io.py                           #Read and write data in Cloudflare R2
│   ├── data_prep.py
│   ├── lgd_builder.py
│   ├── fwl_model.py
│   ├── residual_curve.py
│   └── plot_function.py
├── data/
│   └── processed/                           #Small files only
│       ├── mev_transformed.parquet
│       ├── mev_sign_transformed.parquet
│       └── residual_lgd.parquet             #Residual LGD by default status, resolution type and month
├── images/                                  #Figures of this README
├── requirements.txt
└── README.md
```

### Data Storage
Row-level data is stored in the Cloudflare R2 bucket `ds-data`, not in this repository. The notebooks read and write it with `get_connection()`, `load_data()` and `save_data()` from `src/data_io.py`.

<div align="center">

| R2 dataset | Notebook | Description |
|:---:|:---:|:---:|
| `raw/loan_transaction` | input | Monthly snapshot per contract |
| `raw/recovery_transaction` | input | Monthly recovery cashflow per contract |
| `processed/default_transaction` | 01 | Default population, 1 row per account |
| `processed/default_recovery` | 01 | Monthly recovery panel of default accounts |
| `processed/default_unbias_lgd` | 02 | Unbias LGD per account |
| `processed/default_fwl_lgd` | 03 | Forward-looking LGD per account |

</div>

## Project Details
### 0. Data Preparation
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 LGD Model แบบ Workout period ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/245d23e5-ee68-4562-ade0-a82071921940" />
</p>

This framework transforms raw account-level default and recovery data into a structured analytical dataset for IFRS 9 LGD modeling. The process is divided into two major components; **1) Default Population** and **2) Monthly Recovery Panel**. Together, these steps create a clean, standardized, and model-ready dataset that supports survival analysis, recovery estimation, cashflow modeling, and residual LGD computation.

The methodology is designed to ensure consistency across default events, remove ambiguous observations, and preserve the chronological behavior of recovery cashflows over time. It also standardizes the treatment of resolved and ongoing collections to support unbiased recovery analysis and forward-looking LGD estimation.

#### 0.1 Default Population
The Default Population Engine constructs the master default account dataset used throughout the LGD modeling framework. The objective is to identify the first valid default event per account, determine the latest resolution status, and calculate the time to resolution metric required for recovery modeling.

**Key Processes**

<p align="center">
<img width="1210" height="740" alt="Default timeline examples: resolved and unsolved cases" src="images/data_timeline_examples.png" />
</p>

**Business Logic**
- All calculations are by `first_contract_id`, so a rewritten contract and its successor are one account.
- `ead` is the outstanding at the default month. On terminal rows (202, 204, 205) the outstanding is 0, so the terminated amount is used.
- `eir` is converted from percent to decimal. Missing or zero EIR is replaced by the average EIR of the default population.
- The resolution date is the month end of the closing date (status 0) or of the latest of the termination and closing dates (202, 204, 205), extended to the last non-zero recovery month.
- Collection cases (202, 204, 205) whose last non-zero recovery is in the last month of data are still collecting: they are unsolved (censored at the last month) and keep their resolution type.
- Accounts that leave the data while still active (100) with no closing or terminal row are censored at their last observed month (`censor_date`).
- Accounts already in default at their first observed month are excluded, because the actual default date cannot be confirmed.
- Time to resolution is capped at a minimum of one month for modeling stability.
- Each account can only contribute one default observation to the modeling population.

<p align="center">
<img width="481" height="504" alt="Default accounts by resolution type" src="images/data_resolution_type.png" />
</p>

#### 0.2 Monthly Recovery Panel
The Monthly Recovery Panel converts account-level default observations into a monthly longitudinal recovery panel. This panel captures the full recovery timeline for each account and enables month-by-month recovery analysis. The process creates a continuous monthly observation structure from default date until resolution or latest observable period. Actual cashflows are then mapped into this timeline to support recovery probability and recovery amount modeling.

**Business Logic**
- Month 0 represents the default month and cannot contain recovery cashflows.
- Missing monthly recoveries are treated as zero recovery observations.
- Unsolved accounts remain observable until their censor date.
- Resolved accounts terminate at the actual resolution month.
- Negative recoveries of an account (costs) are deducted equally from its positive months. If the account's total recovery is negative, all its cashflows are set to 0, so LGD = 100%, and `net_negative` = 1.

<p align="center">
<img width="989" height="590" alt="Recovery by resolution type" src="images/data_recovery_by_type.png" />
</p>

### 1. Unbias LGD
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 LGD Model แบบ Workout period ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/4146f938-d142-4249-83c2-9dce093159e2" />
</p>

#### 1.1 Resolved Cases
**Actual LGD Calculation for resolved accounts:** This first process computes **Actual LGD** for fully resolved default cases under the IFRS 9 Framework using a discounted cashflow recovery approach and deduct direct cost. The implementation follows a workout based LGD Methodology, where realized post default recoveries are discounted back to present value (PV) using the account level Effective Interest Rate (EIR). The LGD is finally calculated as the remaining loss relative to EAD. The LGD results of seperated resolved cases are shown below: 

```
[INFO]: Actual LGD for resolved cases
=== Result ===
Resolution type   0 - LGD: 2.24%
Resolution type 202 - LGD: 59.22%
Resolution type 204 - LGD: 67.21%
Resolution type 205 - LGD: 90.82%
```

#### 1.2 Unsolved Cases
**Estimated LGD Calculation for unsolved accounts:** The unsolved workout LGD Framework decomposes the post default recovery process into multiple behavioral sub-models. Each model estimates a different dimension of the recovery lifecycle, allowing the framework to capture both the timing and severity of recoveries under IFRS 9 Requirements.

**Time-to-Resolution Model:** A survival analysis using Weibull Accelerated Failure Time (AFT), this model estimates how long a defaulted account is expected to remain unresolved before reaching a final recovery outcome. The framework applies a Weibull AFT Model using both resolved and unresolved default accounts. Unsolved accounts are treated as right-censored observations, allowing the model to estimate expected remaining recovery duration even when the recovery process is still ongoing. For an unsolved account, the median remaining time is predicted conditional on the months it has already been in default, and added to those months.

<p align="center">
<img width="989" height="590" alt="Time to resolution for unsolved cases" src="images/unbias_time_to_resolution.png" />
</p>

**Resolution Type Model:** A Multinomial Logistic Classification, this model estimates the probability of each recovery resolution pathway for unsolved accounts. Only resolved accounts with default status 100 are used during training, because the final recovery outcome is observable and this is the group the model predicts. Unsolved collection cases (202, 204, 205) already know their type, so their probability is 100% for that type. No class weighting is used, so the predicted probabilities follow the observed type frequencies.

<p align="center">
<img width="989" height="590" alt="Predicted resolution types for unsolved cases" src="images/unbias_resolution_type.png" />
</p>

**Cashflow Receive Model:** A Logistic Hazard Model for Recovery Occurrence, this model estimates the probability that a recovery cashflow will occur at each month since default. The framework treats recovery timing as a monthly event process and applies a binary logistic classification model. 

<p align="center">
<img width="989" height="592" alt="Predicted cashflow receive probability" src="images/unbias_cf_receive.png" />
</p>

**Cashflow Amount Model:** A Recovery Severity Regression Model, this model estimates the expected recovery amount conditional on a recovery event occurring. The framework uses regression modeling separately by resolution type to capture different recovery severity patterns.

<p align="center">
<img width="989" height="590" alt="Predicted cashflow amount rate" src="images/unbias_cf_amount.png" />
</p>

#### 1.3 Unbias Result

The final unsolved workout LGD estimate combines all model components together:
1. Time-to-Resolution Model estimates recovery horizon
2. Resolution Type Model estimates recovery pathway probabilities
3. Cashflow Receipt Model estimates monthly recovery timing
4. Cashflow Amount Model estimates recovery severity

The final portfolio workout LGD is a combination of resolved and unsolved cases. For unsolved cases, months already observed use the actual cashflow (including months with zero recovery) and the model estimate is used only after the censor date. The result can be segmented into default status and resolved status as shown below:

```
======================================================================
Unbias LGD Model
======================================================================
Total default accounts        : 24,617
    Resolved cases            : 19,997
    Unsolved cases            : 4,620
======================================================================
Resolved portfolio LGD        : 61.19%
    Resolution type 0         : 2.24%
    Resolution type 202       : 59.22%
    Resolution type 204       : 67.21%
    Resolution type 205       : 90.82%
======================================================================
Unsolved portfolio LGD        : 57.45%
    Resolution type 0         : 35.42%
    Resolution type 202       : 53.21%
    Resolution type 204       : 61.45%
    Resolution type 205       : 76.58%
======================================================================
Unbias portfolio LGD          : 60.47%
    Default status 100        Resolution type 0          : 2.42%
    Default status 100        Resolution type 202        : 48.16%
    Default status 100        Resolution type 204        : 65.77%
    Default status 100        Resolution type 205        : 38.35%
    Default status 202        Resolution type 202        : 60.36%
    Default status 204        Resolution type 204        : 75.17%
    Default status 205        Resolution type 205        : 98.49%
```

> Note: Default status 100 with resolution type 205 (77 accounts, 0.3% of EAD) has LGD close to either 0% or 100%. Defaults in 2014–2015 have almost no recovery, while defaults from 2016 mostly receive one large round amount, often above EAD, which looks like an insurance claim. The data is used as is.

### 2. Forward-looking LGD
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 LGD Model แบบ Workout period ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/9875a6af-5090-4766-beb2-e067c3ed9d23" />
</p>

The forward-looking model adds macroeconomic variables (MEV) to the base models. The MEV(s) are selected in four steps: a relationship test for each sub-model, a composite score ranking, a multicollinearity screen and an out-of-time validation.

#### 2.1 MEV Relationship Tests
**Cluster-robust tests:** Each MEV(s) is standardized and added one at a time to the base features of the same model form as each sub-model. Because MEV(s) only vary by month, the standard errors are cluster-robust by month; row-level standard errors would give p-values that are far too small.
- **Time to resolution:** Weibull AFT with censoring (resolved and unsolved accounts), MEV(s) at the default date.
- **Resolution type:** multinomial logit on resolved accounts with default status 100. The MEV(s) coefficients of all types are tested together with a Wald test.
- **Cashflow occurrence:** logit on the monthly panel of resolved accounts, MEV(s) at the cashflow month.
- **Cashflow amount:** OLS on $\log(\text{amount} / \text{EAD})$ for positive cashflows, MEV(s) at the cashflow month.

The AFT and logit models use an own Newton-Raphson fit (checked against lifelines and statsmodels), so all 840 MEV(s) are tested in about 5 minutes.

#### 2.2 Composite Score
**Ranking:** The test statistics with p-value below 0.05 are combined into one composite score per MEV(s), and the MEV(s) are ranked by this score.

```
========================================
MEV(s) Significant Score
========================================
GDP_MA12M_LAG12M    : 92.30
BROMO_LAG9M         : 92.17
BROMO_MA9M_LAG6M    : 92.05
BROMO_MA6M_LAG6M    : 91.85
BROMO_MA12M_LAG6M   : 91.80
BROMO_MA9M_LAG9M    : 91.68
GDP_MA12M_LAG9M     : 91.68
BROMO_MA12M_LAG9M   : 91.64
BROMO_MA3M_LAG9M    : 91.35
GDP_MA12M_LAG6M     : 91.23
```

#### 2.3 Multicollinearity Screen
**VIF screen:** Going down the ranking, an MEV(s) is kept only if every MEV(s) in the kept set has VIF ≤ 5 over the modeling period (2014-01 to 2019-11).

#### 2.4 Out-of-time Validation
**Out-of-time test:** The models are trained on defaults up to 2017-12 and tested on defaults in 2018–2019. For each sub-model, the base model and the base model plus one MEV(s) are compared: log-likelihood and concordance (time to resolution), log-loss (resolution type and cashflow occurrence) and RMSE (cashflow amount).

<div align="center">

| MEV(s) | C-index gain | Type log-loss gain | Cashflow log-loss gain | Amount RMSE gain | Parts improved |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `PII_MA12M_LAG6M` | 0.1700 | 0.0620 | 0.0020 | 0.1610 | 4 |
| `MLR_C_LAG12M` | 0.0120 | 0.0270 | 0.0030 | 0.0340 | 4 |
| `GDP_MA12M_LAG12M` | 0.1660 | 0.0550 | -0.0010 | 0.1550 | 3 |

</div>

#### 2.5 Forward-looking Result
**Selected MEV(s):** `PII_MA12M_LAG6M` and `MLR_C_LAG12M`.
- `PII_MA12M_LAG6M` is selected instead of the top-ranked `GDP_MA12M_LAG12M`. The two are highly correlated (0.91), so only one can be used. Out of time, PII improves all 4 sub-models and is better than GDP in each of them, while GDP makes cashflow occurrence worse than the base model.
- `MLR_C_LAG12M` has low correlation with PII (-0.64) and improves all 4 sub-models out of time, with the best cashflow occurrence log-loss.

The model results are compared without (left) and with (right) MEV(s) effects.

<p align="center">
<img width="1978" height="590" alt="Time to resolution: unbias vs forward-looking" src="images/compare_time_to_resolution.png" />
</p>

<p align="center">
<img width="1978" height="590" alt="Resolution type: unbias vs forward-looking" src="images/compare_resolution_type.png" />
</p>

<p align="center">
<img width="1978" height="592" alt="Cashflow receive: unbias vs forward-looking" src="images/compare_cf_receive.png" />
</p>

<p align="center">
<img width="1978" height="590" alt="Cashflow amount: unbias vs forward-looking" src="images/compare_cf_amount.png" />
</p>

The LGD computation processes are the same as unbias model but incorporated the MEV(s) effects and changed the output from the model. MEV(s) after the last available month are held at their last value.

```
======================================================================
FWL LGD Model
======================================================================
Total default accounts        : 24,617
    Resolved cases            : 19,997
    Unsolved cases            : 4,620
======================================================================
Resolved portfolio LGD        : 61.19%
    Resolution type 0         : 2.24%
    Resolution type 202       : 59.22%
    Resolution type 204       : 67.21%
    Resolution type 205       : 90.82%
======================================================================
Unsolved portfolio LGD        : 58.61%
    Resolution type 0         : 46.93%
    Resolution type 202       : 53.50%
    Resolution type 204       : 63.47%
    Resolution type 205       : 78.16%
======================================================================
FWL portfolio LGD             : 60.70%
    Default status 100        Resolution type 0          : 2.83%
    Default status 100        Resolution type 202        : 48.21%
    Default status 100        Resolution type 204        : 66.24%
    Default status 100        Resolution type 205        : 38.38%
    Default status 202        Resolution type 202        : 60.41%
    Default status 204        Resolution type 204        : 75.25%
    Default status 205        Resolution type 205        : 98.54%
```

### 3. Residual LGD
<p align="center">
<img width="1536" height="1024" alt="การพัฒนาแบบจำลอง IFRS 9 LGD Model แบบ Workout period ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/a7a46938-cdca-4a97-b66c-6c1225ac9d81" />
</p>
For customers classified under Stage 3, partial recovery after default is expected. Consequently, the current outstanding balance differs from the balance at the time of default. In the LGD framework for Stage 1 and Stage 2 exposures, LGD is measured as the proportion of loss relative to the exposure at default (EAD). In contrast, for Stage 3 exposures, LGD is defined as the proportion of loss relative to the current outstanding balance.

Therefore, incorporating observed post default recovery patterns to estimate the residual LGD. The residual LGD is computed as follows:

```math
\text{Residual LGD} = 1 - \frac{\text{Expected Recovery}}{\text{Remaining EAD}}
```

where;
- $\text{Remaining EAD}_t = 1 - \text{Recovery}_t$
- $\text{Expected Recovery}_t = \text{Full Recovery} - \text{Recovery}_t$

The cashflows are the actual cashflows of resolved accounts and the FWL estimated cashflows of unsolved accounts, weighted by the resolution type probabilities. Cumulative recovery of each account is capped at its EAD, so the residual LGD at month 0 equals the FWL LGD by default status and resolution type. The result of residual LGD(s) by post default pathway are shown below: 

<p align="center">
<img width="989" height="590" alt="Residual LGD by default status and resolution type" src="images/residual_lgd.png" />
</p>

## License
MIT · Built for learning purposes
