# Netflix Customer Churn & Engagement Analytics

## Project Overview
This repository contains an end-to-end data science project focused on predicting customer churn for a subscription-based streaming service. The project follows initial business understanding and exploratory data analysis to predictive modeling and business intelligence reporting.

## 1. Business Understanding

### The Business Context
In the highly competitive streaming market, keeping subscribers is the key to steady profits. For platforms like Netflix, the business model depends on getting the most value out of each customer over time. Because the market is crowded and competition is strong, getting a new customer is much more expensive than keeping an existing one. As a result, the main business problem is customer churn - the number of users who cancel their subscriptions. Losing a subscriber means losing not only a single monthly payment, but also all the money they would bring in the future.

### The Core Objective
The main aim of this project is to change from a reactive to a proactive strategy. Instead of acting only after a customer cancels, the company needs to predict which users are most likely to leave. By looking at past data to find these people early, the company can take effective and affordable actions - such as offering special deals, personalized movie suggestions, or loyalty discounts. This helps to keep them on the platform before they decide to quit.

### Theoretical Foundation: The Expected Value Framework
Dealing with churn is not just about finding trends in data, it requires connecting data with financial results. According to the Expected Value theory in business, decisions should be based on the financial costs and benefits of different results, rather than just trying to predict things perfectly. When predicting churn, making a mistake has very different financial consequences.

A "False Positive" happens when we mistakenly think a loyal customer might leave and give them a discount. This only causes a small drop in profit. On the other hand, a "False Negative" means we fail to notice a customer who really wants to cancel. This results in the complete loss of the user and their future payments. Therefore, the goal is not to be 100% accurate overall. Instead, the focus is on successfully finding the people who actually want to leave, while making sure the cost of saving them remains profitable for the company.

## 2. Exploratory Data Analysis

The exploratory analysis of the 5,000-customer dataset is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). The full write-up, with all charts, statistical tests and interpretation, is in the project report: [`netflix_churn_raport.pdf`](netflix_churn_raport.pdf) (Section 2). Only the main conclusions are listed here.

**Main findings**
- **Engagement and recency drive churn.** Churned users watch far less and have been inactive much longer than active users. Churn jumps from 26% to 75% once a customer is inactive for more than 30 days.
- **Plan, payment method and number of profiles matter.** Basic subscribers, Crypto and Gift Card payers, and accounts with 1-3 profiles churn the most.
- **Demographics do not matter.** Age, gender, region, device and favourite genre show no significant relationship with churn.

**Data quality notes**
- `avg_watch_time_per_day` is derived from `watch_hours` and `last_login_days`, so it will be excluded or tested separately to avoid leakage.
- The 50/50 class balance and near-deterministic patterns suggest the dataset is synthetic.

## 3. Data Preprocessing

The data preparation and feature engineering pipeline is implemented in [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb). All transformations are structured to prevent data leakage and produce clean, numeric feature matrices for modeling.

**Key preprocessing steps**
- **Feature selection.** Dropped `customer_id`, redundant columns (`subscription_type`, `avg_watch_time_per_day`), and non-predictive demographics and preferences (`age`, `gender`, `region`, `device`, `favorite_genre`).
- **Feature engineering.** Created four domain-driven features based on EDA findings: `log_watch_hours` (`log1p` transform of right-skewed viewing hours), `inactive_30d` (`last_login_days > 30`), `profiles_4plus` (`number_of_profiles >= 4`), and `risky_payment` (`Crypto` or `Gift Card`).
- **Leak-free split & transformation.** Applied a stratified 80/20 train-test split (`4,000` train / `1,000` test rows) **before** fitting a `ColumnTransformer` on `X_train` (`RobustScaler` for continuous features, `OneHotEncoder(drop="first")` for `payment_method`, and `passthrough` for binary flags).
- **Processed outputs.** Exported ready-to-model datasets (`4,000 x 12` and `1,000 x 12`) to `data/processed/`.

## 4. Modeling

Model training and selection are in [`notebooks/03_modeling.ipynb`](notebooks/03_modeling.ipynb). All models use the 12 processed features from `data/processed/` (`random_state=42`).

**Baseline models**

Three interpretable baselines with hand-picked hyperparameters are first compared on the 1,000-customer test set:

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 | Missed churners (FN) | Needless offers (FP) |
|---|---|---|---|---|---|---|---|
| Decision Tree (depth 5, `min_samples_leaf=20`) | 0.934 | 0.986 | 0.960 | 0.907 | 0.933 | 47 | 19 |
| Logistic Regression (`max_iter=1000`) | 0.920 | 0.978 | 0.921 | 0.921 | 0.921 | 40 | 40 |
| Decision Tree (depth 3, `min_samples_leaf=20`) | 0.908 | 0.940 | 0.870 | 0.960 | 0.913 | 20 | 72 |

These baselines explain the churn drivers well, but they were compared on the test set, which makes the winner's score optimistic, and even the best one still misclassifies 66 of 1,000 customers.

**Final model selection**

- **Criterion.** The final model is the one that misclassifies the fewest customers (highest accuracy, false positives and false negatives weighted equally). This is a deliberate simplification of the Expected Value framework above; once real customer values and retention costs are known, accuracy can be replaced by a cost-based score.
- **Procedure.** Logistic Regression, Decision Tree and Random Forest are tuned with `GridSearchCV` and 5-fold stratified cross-validation on the training set only. The test set is used once, for the selected model.

| Model (tuned) | Best hyperparameters | CV accuracy | Expected errors per 1,000 |
|---|---|---|---|
| **Random Forest** (300 trees) | `max_depth=None`, `min_samples_leaf=1` | **0.9838 ± 0.0045** | **16** |
| Decision Tree | `max_depth=10`, `min_samples_leaf=1` | 0.9800 ± 0.0031 | 20 |
| Logistic Regression | `C=0.1` | 0.9092 ± 0.0110 | 91 |

**Results on the test set**

| Model | Accuracy | ROC-AUC | Errors (FP + FN) |
|---|---|---|---|
| **Random Forest (final)** | **0.987** | **0.9995** | **13 (5 + 8)** |
| Decision Tree (depth 5) | 0.934 | 0.986 | 66 (19 + 47) |
| Logistic Regression | 0.920 | 0.978 | 80 (40 + 40) |
| Decision Tree (depth 3) | 0.908 | 0.940 | 92 (72 + 20) |

**Main findings**
- **Random Forest is the final model.** It reduces the number of misclassified test customers from 66 (best baseline) to 13, and the test result agrees with the cross-validation estimate (about 16 errors per 1,000), so it is not an artefact of selecting on the test set. Its margin over the tuned single tree in CV is small (0.9838 vs 0.9800), but averaging 300 trees makes it more stable.
- **Tuning the decision threshold does not help.** The best threshold found by `TunedThresholdClassifierCV` (0.495) improves CV accuracy only from 0.9838 to 0.9845, less than one standard deviation, so the default 0.5 is kept.
- **The drivers agree with the EDA.** Viewing time (`log_watch_hours`, `watch_hours`) and inactivity (`inactive_30d`, `last_login_days`) are the most important features in the baseline models. In the logistic regression, inactivity and risky payment methods raise churn risk, while more viewing, higher-priced plans (`monthly_fee`) and 4+ profiles lower it. The shallow trees and the logistic regression remain the main tools for explaining churn, because the random forest cannot be read as a short set of rules.
- **Caveat.** Near-perfect accuracy reflects the near-deterministic, synthetic nature of the dataset and should not be expected on real churn data.

**Saved models** (`models/`): `best_model.joblib` (final model), `logistic_regression.joblib`, `decision_tree_3_depth.joblib`, `decision_tree_5_depth.joblib`.

## 5. Predictions on New Data

The final model is applied to 1,000 new, unlabelled customers in [`notebooks/04_testing_new_data.ipynb`](notebooks/04_testing_new_data.ipynb). The notebook repeats the same feature selection and `add_features` step, applies the fitted `preprocessor.joblib` with `transform()` only, and scores the customers with all four saved models.

- **Random Forest predicts 514 churners and 486 active subscribers (51.4%)**, close to the ~50.3% churn share of the historical data. The baselines predict 48.4% (depth-5 tree), 52.7% (logistic regression) and 56.6% (depth-3 tree).
- The predictions are appended as the `churned` column to the original table and exported to `data/to_predict/netflix_customer_churn_predicted.csv`.
- The new data has no labels, so these figures describe the predictions only and cannot be used to measure accuracy.
