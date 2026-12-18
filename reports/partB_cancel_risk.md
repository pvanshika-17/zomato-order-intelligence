# Part B Stage 2 - Cancellation-risk classifier

Produced by `PYTHONPATH=. python scripts/partB_cancel.py`, on the Part A split and the Stage 1 feature pipeline (`build_features` first, `drop='first'` for logistic regression, full one-hot for trees). No choice uses the test set.


## 1. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.

| set | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8,942 | 626 | 0.0654 |
| test | 2,235 | 157 | 0.0656 |

A 'never cancelled' dummy classifier reaches **0.9344** test accuracy while catching zero cancellations. The precision-recall AUC of a no-skill classifier equals the positive rate: **0.0656**.

Accuracy is dominated by the 93% majority class, so a useless model looks excellent; ROC-AUC also looks flattering because its false-positive rate is divided by the huge number of negatives. Precision-recall AUC focuses on the rare positives and on how many flags are wrong, which is exactly what the operations team pays for, so it is the headline metric.


## 2. Leakage audit with evidence

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches a test ROC-AUC of **0.9978** - suspiciously perfect. Both columns are recorded after the outcome: every cancelled order gets `refund_issued = 1`, and a delivery time only exists once the order has been delivered. Neither is available at order time, so both are removed; everything below uses the leak-free set.

Leakage register for the cancellation model (extends Stage 1):

| column | decision | reason |
|---|---|---|
| order_id, customer_id | excluded | identifiers |
| cancelled | excluded (target) | label |
| refund_issued | excluded | set after the cancellation; equals 1 for every cancelled order (demonstrated above) |
| delivery_time_min | excluded | only known after delivery; a cancelled order never has a real delivery time |
| prep_time_min | excluded | actual kitchen time is measured after the order is placed - same decision as Stage 1; avg_prep_min used instead |
| rider_load | kept | known to dispatch at order time - same decision as Stage 1 |
| is_value_outlier | excluded | Part A audit flag, not part of a live order |


## 3. Logistic regression

Default settings (`max_iter` raised to 2000 only so the solver converges). At threshold 0.5:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2,228 | 7 |
| actual 1 | 144 | 13 |

| model | precision | recall | f1 | pr_auc | roc_auc |
|---|---|---|---|---|---|
| logistic default | 0.6500 | 0.0828 | 0.1469 | 0.3268 | 0.8076 |
| logistic class_weight=balanced | 0.1664 | 0.7389 | 0.2717 | 0.3209 | 0.8093 |

Hand check from the confusion-matrix cells: precision = TP/(TP+FP) = 13/20 = 0.6500, recall = TP/(TP+FN) = 13/157 = 0.0828, F1 = 2PR/(P+R) = 0.1469; all equal the scikit-learn values (asserted to 1e-12).

Class predictions vs predicted probabilities for five test orders: `predict()` applies a fixed 0.5 cut, which almost never fires for a 6.5% event, whereas `predict_proba()` keeps the ranking information we need for threshold tuning.

| order_id | actual | predict() class | predict_proba() P(cancel) |
|---|---|---|---|
| 101,619 | 1 | 1 | 0.5496 |
| 110,796 | 1 | 0 | 0.3205 |
| 100,376 | 0 | 0 | 0.0212 |
| 105,045 | 0 | 0 | 0.2236 |
| 105,272 | 0 | 0 | 0.0100 |

Balanced class weights confusion matrix at 0.5:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1,654 | 581 |
| actual 1 | 41 | 116 |

Class weighting trades precision for a large gain in recall: the model now flags many more orders, most of which would have completed.


## 4. Resampling inside the validation loop - five approaches

Stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`, identical folds for all approaches). `scale_pos_weight` = negatives/positives = 14.284. Metrics at the default 0.5 cut for precision/recall/F1.

SMOTE pipeline structure (`imblearn.pipeline.Pipeline`): `features (FunctionTransformer) -> prep (ColumnTransformer) -> sampler (SMOTE) -> model (LogisticRegression)`. The sampler only runs in `fit`, i.e. on the training folds; the validation fold and the test set pass through `predict` without being resampled.

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_fold_std |
|---|---|---|---|---|---|---|
| (e) XGBoost, scale_pos_weight | 0.1733 | 0.6150 | 0.2703 | 0.2628 | 0.7753 | 0.0276 |
| (a) logistic, default | 0.5152 | 0.0543 | 0.0977 | 0.2607 | 0.7792 | 0.0329 |
| (d) random forest, class_weight=balanced | 0.2459 | 0.4154 | 0.3082 | 0.2512 | 0.7713 | 0.0331 |
| (b) logistic, class_weight=balanced | 0.1529 | 0.6870 | 0.2501 | 0.2511 | 0.7768 | 0.0324 |
| (c) logistic + SMOTE (train folds only) | 0.1510 | 0.6790 | 0.2470 | 0.2480 | 0.7735 | 0.0318 |

Best by mean CV precision-recall AUC: **(e) XGBoost, scale_pos_weight**. The gap to the runner-up (0.0021) is smaller than one fold standard deviation (0.0276), so this is a near-tie and the ranking could flip on another split; we still pick by the stated criterion.


## 5. Interpretable tree and pruning

| tree | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|
| unpruned (depth 21) | 1.0000 | 0.0794 | 0.9206 |
| pruned {'model__max_depth': 4, 'model__min_samples_leaf': 50} (chosen by CV PR-AUC) | 0.2033 | 0.2041 | -0.0008 |

The unpruned tree memorises the training set (train PR-AUC near 1) and generalises badly; pruning closes most of the train-test gap and improves the test figure.

Root Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = 0.065426 -> **0.1222916096**; library `tree_.impurity[0]` = 0.1222916096 (asserted equal to 1e-9).

Pruned tree rules (depth <= 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```


## 6. Threshold tuning by business cost

Expected cost per 1,000 orders = 1000 x (120 x FN + 15 x FP) / n. Out-of-fold probabilities of **(e) XGBoost, scale_pos_weight** on the training set (same 5 folds); thresholds 0.05 to 0.95 in steps of 0.01. Selected sweep rows:

| threshold | cost_per_1000 |
|---|---|
| 0.0500 | 13,131.2709 |
| 0.1000 | 11,707.7759 |
| 0.1500 | 10,332.8804 |
| 0.2000 | 9,114.7575 |
| 0.2500 | 8,178.8253 |
| 0.3000 | 7,377.7174 |
| 0.3500 | 6,863.5033 |
| 0.4000 | 6,448.0560 |
| 0.4500 | 6,106.2918 |
| 0.5000 | 5,900.9197 |
| 0.5500 | 5,860.1589 |
| 0.6000 | 5,761.3921 |
| 0.6100 | 5,714.3604 |
| 0.6500 | 5,825.6689 |
| 0.7000 | 5,900.9197 |
| 0.7500 | 6,125.1045 |
| 0.8000 | 6,474.7074 |
| 0.8500 | 6,965.4055 |
| 0.9000 | 7,460.8069 |
| 0.9500 | 7,819.8161 |

Lowest training-OOF cost at threshold **0.61** (saved in `models/cancel_threshold.json`). This fixed threshold is then applied to the test set:

| threshold | TP | FP | FN | TN | recall | precision | cost_per_1000_orders_INR |
|---|---|---|---|---|---|---|---|
| 0.6100 | 89 | 292 | 68 | 1,943 | 0.5669 | 0.2336 | 5,242.4749 |
| 0.5000 | 101 | 477 | 56 | 1,758 | 0.6433 | 0.1747 | 5,800.5853 |

For reference on the test set: flagging nobody costs INR 7,876 per 1,000 orders, flagging everybody INR 14,015. A missed cancellation costs 8x a confirmation call, so for *calibrated* probabilities the break-even threshold would be 15/(120+15) = 0.11. The XGBoost scores are not calibrated: `scale_pos_weight` re-weights positives about 14x and pushes every probability upwards, so the cost-optimal cut on this score scale is 0.61. That is why the threshold must be tuned on the model's own out-of-fold scores, never copied from theory. Test PR-AUC of the final model: 0.3066 (ROC-AUC 0.7903).


## 7. Explanation with SHAP (XGBoost, TreeExplainer)

Global importance - top five features by mean |SHAP| on the test set (log-odds units):

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.4955 |
| num__distance_km | 0.4750 |
| num__order_value_inr | 0.4519 |
| cat__payment_mode_cod | 0.4333 |
| num__promo_used | 0.2616 |

Local explanations (raw output = log-odds margin from `predict(X, output_margin=True)`; base + sum(SHAP) asserted equal to it within 1e-4):

| order | order_id | P(cancel) | base_value | contrib_1 | contrib_2 | contrib_3 | base+sum(shap) | raw_margin |
|---|---|---|---|---|---|---|---|---|
| highest risk | 106,784 | 0.9605 | 0.0623 | num__distance_km +0.985 | cat__payment_mode_cod +0.687 | num__rider_load +0.490 | 3.1904 | 3.1904 |
| median risk | 108,621 | 0.2711 | 0.0623 | num__order_value_inr -0.534 | num__distance_km -0.382 | num__rider_load +0.369 | -0.9893 | -0.9893 |
| lowest risk | 100,533 | 0.0055 | 0.0623 | num__order_value_inr -1.852 | num__rider_load -1.104 | num__distance_km -0.830 | -5.1908 | -5.1908 |

- **highest risk** (order 106784, P(cancel) = 0.960; cod, weather unknown, 10.77 km, rider load 4.0, INR 1,328): the main drivers are distance_km (raises risk), payment_mode_cod (raises risk), rider_load (raises risk).

- **median risk** (order 108621, P(cancel) = 0.271; upi, rain, nan km, rider load 3.0, INR 459): the main drivers are order_value_inr (lowers risk), distance_km (lowers risk), rider_load (raises risk).

- **lowest risk** (order 100533, P(cancel) = 0.006; card, clear, 1.93 km, rider load 0.0, INR 124): the main drivers are order_value_inr (lowers risk), rider_load (lowers risk), distance_km (lowers risk).


## 8. Saved artefacts

`models/cancel_pipeline.joblib` (71.4 KB, SHA-256 `57efbcd7638ef0a7da26e5b5fdae00a6b1fadb17f600c77183d4298f51934d85`) = `build_features` -> preprocessing -> XGBoost, scale_pos_weight, refit on the full training set. `models/cancel_threshold.json` holds threshold 0.61. Never load model files from untrusted sources.
