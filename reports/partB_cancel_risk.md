# Part B Stage 2 - Cancellation-risk classifier

Every number here comes from `PYTHONPATH=. python scripts/partB_cancel.py`. I reuse the Part A split and the same feature pipeline as Stage 1 (`build_features` first; `drop='first'` encoding for logistic regression, full one-hot for trees). As before, the test set is never used to make a choice.


## 1. Framing and imbalance diagnostics

The positive class is `cancelled = 1`, an order that gets cancelled before delivery. The model scores each order the moment it is placed, so operations can call or message shaky customers before a rider is sent out.

| set | not_cancelled (0) | cancelled (1) | positive_rate |
|---|---|---|---|
| train | 8,942 | 626 | 0.0654 |
| test | 2,235 | 157 | 0.0656 |

Only about 1 order in 15 is cancelled, and that makes the usual metrics misleading. A lazy model that always says 'not cancelled' scores **0.9344** accuracy while catching zero cancellations. A model that guesses at random gets a precision-recall AUC equal to the cancellation rate, **0.0656**. That is the floor any real model has to beat.

Accuracy looks great for a useless model because 93% of orders are fine anyway. ROC-AUC also flatters the model, because its false-positive rate is divided by the huge number of normal orders. Precision-recall AUC looks only at how well we find the rare cancellations and how many of our flags are wrong, which is exactly what the operations team pays for. So it is my main metric.


## 2. Leakage audit with evidence

To show why some columns must go, I first trained a plain logistic regression **including** `refund_issued` and `delivery_time_min`. Its test ROC-AUC is **0.9978**, almost perfect, which is a red flag. Both columns are only filled in *after* the outcome: every cancelled order gets `refund_issued = 1`, and a delivery time exists only once the food has been delivered. At order time we know neither, so the model was simply reading the answer. I removed both, and everything below uses the leak-free features.

Leakage register for this model (it extends the Stage 1 register):

| column | decision | reason |
|---|---|---|
| order_id, customer_id | excluded | identifiers |
| cancelled | excluded (target) | this is what we are predicting |
| refund_issued | excluded | set after the cancellation; it is 1 for every cancelled order (shown above) |
| delivery_time_min | excluded | only known after delivery; a cancelled order never has a real delivery time |
| prep_time_min | excluded | the real kitchen time is measured after the order is placed; same decision as Stage 1, avg_prep_min used instead |
| rider_load | kept | dispatch knows it when the order comes in; same decision as Stage 1 |
| is_value_outlier | excluded | my Part A audit flag, not part of a live order |


## 3. Logistic regression

First, a logistic regression with default settings (I only raised `max_iter` to 2000 so the solver finishes). Confusion matrix at the usual 0.5 cut-off:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 2,228 | 7 |
| actual 1 | 144 | 13 |

| model | precision | recall | f1 | pr_auc | roc_auc |
|---|---|---|---|---|---|
| logistic default | 0.6500 | 0.0828 | 0.1469 | 0.3268 | 0.8076 |
| logistic class_weight=balanced | 0.1664 | 0.7389 | 0.2717 | 0.3209 | 0.8093 |

To be sure I understand the metrics, I recomputed them by hand from the four cells. Precision = TP/(TP+FP) = 13/20 = 0.6500; recall = TP/(TP+FN) = 13/157 = 0.0828; F1 = 2PR/(P+R) = 0.1469. All three match scikit-learn exactly (checked with an assert).

The default model is very cautious: at 0.5 it flags almost nobody, so it catches only a handful of cancellations. The table below shows why. `predict()` applies a fixed 0.5 cut, which a 6.5% event rarely crosses, while `predict_proba()` keeps the actual risk scores. Those scores are what I need to choose a better cut-off later.

| order_id | actual | predict() class | predict_proba() P(cancel) |
|---|---|---|---|
| 101,619 | 1 | 1 | 0.5496 |
| 110,796 | 1 | 0 | 0.3205 |
| 100,376 | 0 | 0 | 0.0212 |
| 105,045 | 0 | 0 | 0.2236 |
| 105,272 | 0 | 0 | 0.0100 |

Next, the same model with balanced class weights, so each cancellation counts about 14 times as much as a normal order during training:

|  | pred 0 | pred 1 |
|---|---|---|
| actual 0 | 1,654 | 581 |
| actual 1 | 41 | 116 |

Recall jumps, because it now catches most cancellations, but precision drops: most flagged orders would have been fine. That trade-off is the central question of this stage, and section 6 settles it with real rupee costs.


## 4. Resampling inside the validation loop - five approaches

I compared five ways of handling the imbalance with stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`), using exactly the same folds for all five so the comparison is fair. For XGBoost, `scale_pos_weight` = negatives/positives = 14.284. Precision, recall and F1 are measured at the default 0.5 cut.

SMOTE needs care. If you oversample before splitting, synthetic copies of a fold's cancellations leak into its own validation data and the score looks better than it really is. I avoided that by putting SMOTE inside an `imblearn` pipeline: `features (FunctionTransformer) -> prep (ColumnTransformer) -> sampler (SMOTE) -> model (LogisticRegression)`. The sampler only runs during `fit`, on the training folds; the validation fold and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | roc_auc | pr_auc_fold_std |
|---|---|---|---|---|---|---|
| (e) XGBoost, scale_pos_weight | 0.1733 | 0.6150 | 0.2703 | 0.2628 | 0.7753 | 0.0276 |
| (a) logistic, default | 0.5152 | 0.0543 | 0.0977 | 0.2607 | 0.7792 | 0.0329 |
| (d) random forest, class_weight=balanced | 0.2459 | 0.4154 | 0.3082 | 0.2512 | 0.7713 | 0.0331 |
| (b) logistic, class_weight=balanced | 0.1529 | 0.6870 | 0.2501 | 0.2511 | 0.7768 | 0.0324 |
| (c) logistic + SMOTE (train folds only) | 0.1510 | 0.6790 | 0.2470 | 0.2480 | 0.7735 | 0.0318 |

By the stated rule (highest mean CV precision-recall AUC), the winner is **(e) XGBoost, scale_pos_weight**. Honestly, though, it is a near-tie: the gap to second place (0.0021) is smaller than the fold-to-fold variation (0.0276), so another random split could swap them. I still pick by the rule I set beforehand, rather than switching rules after seeing the results.


## 5. Interpretable tree and pruning

| tree | train_pr_auc | test_pr_auc | gap |
|---|---|---|---|
| unpruned (depth 21) | 1.0000 | 0.0794 | 0.9206 |
| pruned {'model__max_depth': 4, 'model__min_samples_leaf': 50} (chosen by CV PR-AUC) | 0.2033 | 0.2041 | -0.0008 |

The unpruned tree is a textbook case of overfitting. It memorises the training set perfectly (train PR-AUC 1.0) but does badly on new orders. Limiting depth and leaf size (chosen by CV, not by the test set) almost closes the train-test gap and gives a much better test score.

I also checked the root node's Gini impurity by hand: 1 - (p0^2 + p1^2), with a cancellation share p1 = 0.065426, gives **0.1222916096**. The library reports 0.1222916096, identical to 1e-9 (asserted).

The pruned tree's rules can be read like a checklist (depth <= 4):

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

Here is where the business comes in. A missed cancellation wastes a rider trip (INR 120); a false alarm costs one confirmation call (INR 15). So the expected cost per 1,000 orders is 1000 x (120 x missed + 15 x false alarms) / orders.

I took **(e) XGBoost, scale_pos_weight**'s out-of-fold risk scores on the training set (same 5 folds) and tried every cut-off from 0.05 to 0.95 in steps of 0.01. A few rows of that sweep:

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

The cheapest cut-off is **0.61**, saved in `models/cancel_threshold.json`. Only after fixing it did I apply it to the test set, next to the default 0.5:

| threshold | TP | FP | FN | TN | recall | precision | cost_per_1000_orders_INR |
|---|---|---|---|---|---|---|---|
| 0.6100 | 89 | 292 | 68 | 1,943 | 0.5669 | 0.2336 | 5,242.4749 |
| 0.5000 | 101 | 477 | 56 | 1,758 | 0.6433 | 0.1747 | 5,800.5853 |

For comparison on the test set: flagging nobody costs INR 7,876 per 1,000 orders, and flagging everyone costs INR 14,015. A missed cancellation costs 8 times a call, so with perfectly calibrated probabilities theory says the cut-off should be 15/(120+15) = 0.11. But the XGBoost scores are not calibrated: `scale_pos_weight` makes the model treat each cancellation as about 14 orders, which pushes all scores upwards. On this score scale the cheapest cut-off is 0.61. That is why I tuned the threshold on the model's own scores instead of copying a formula. Final test PR-AUC: 0.3066 (ROC-AUC 0.7903).


## 7. Explanation with SHAP (XGBoost, TreeExplainer)

SHAP splits each prediction into contributions from each feature. Globally, these five features matter most (mean |SHAP| on the test set, in log-odds units):

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.4955 |
| num__distance_km | 0.4750 |
| num__order_value_inr | 0.4519 |
| cat__payment_mode_cod | 0.4333 |
| num__promo_used | 0.2616 |

Three individual orders: the riskiest, one in the middle, and the safest. For each, the starting point (base value) plus all the feature contributions adds up exactly to the model's raw output, the log-odds from `predict(X, output_margin=True)`. I asserted this to within 1e-4.

| order | order_id | P(cancel) | base_value | contrib_1 | contrib_2 | contrib_3 | base+sum(shap) | raw_margin |
|---|---|---|---|---|---|---|---|---|
| highest risk | 106,784 | 0.9605 | 0.0623 | num__distance_km +0.985 | cat__payment_mode_cod +0.687 | num__rider_load +0.490 | 3.1904 | 3.1904 |
| median risk | 108,621 | 0.2711 | 0.0623 | num__order_value_inr -0.534 | num__distance_km -0.382 | num__rider_load +0.369 | -0.9893 | -0.9893 |
| lowest risk | 100,533 | 0.0055 | 0.0623 | num__order_value_inr -1.852 | num__rider_load -1.104 | num__distance_km -0.830 | -5.1908 | -5.1908 |

What an operations manager would read:

- **Highest risk** (order 106784, risk score 0.960; COD, weather unknown, 10.77 km, rider already has 4 orders, INR 1,328): the delivery distance pushes the risk up; cash on delivery pushes the risk up; the rider's current load pushes the risk up.

- **Median risk** (order 108621, risk score 0.271; UPI, rain, distance not recorded, rider already has 3 orders, INR 459): the basket value pulls the risk down; the delivery distance pulls the risk down; the rider's current load pushes the risk up.

- **Lowest risk** (order 100533, risk score 0.006; CARD, clear, 1.93 km, rider already has 0 orders, INR 124): the basket value pulls the risk down; the rider's current load pulls the risk down; the delivery distance pulls the risk down.


## 8. Saved artefacts

`models/cancel_pipeline.joblib` (71.4 KB, SHA-256 `57efbcd7638ef0a7da26e5b5fdae00a6b1fadb17f600c77183d4298f51934d85`) contains the whole chain `build_features` -> preprocessing -> XGBoost, scale_pos_weight, refitted on the full training set. `models/cancel_threshold.json` holds the cut-off 0.61. As with the ETA model, never load a model file from an untrusted source.
