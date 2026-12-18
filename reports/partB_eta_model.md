# Part B Stage 1 - Delivery-time (ETA) regression

Produced by `PYTHONPATH=. python scripts/partB_eta.py`. Data: `data/train.csv` (9,568 rows) and `data/test.csv` (2,392 rows) from Part A. Protocol: every choice (k, penalties, hyper-parameters, model family) is made with 5-fold CV on the training set (KFold, shuffle, seed 42) or the single ETA validation split; the test set is scored once for the chosen model.


## 1. Problem framing

| item | value |
|---|---|
| Business brief | Show customers a delivery time they can trust |
| ML problem | Supervised regression: predict `delivery_time_min` (minutes from order to delivery) for each order at checkout |
| Success metric | RMSE in minutes (penalises large misses, which hurt trust most); MAE and R-squared reported alongside |
| Baseline | predict the training-set mean (53.92 min) for every order |
| Baseline test RMSE (reporting figure) | 14.750 min |
| Success criterion | final test RMSE <= 70% of baseline, i.e. <= 10.325 min (a 30% reduction) |
| Result (FINAL row of experiment log) | test RMSE 5.580 min = 62.2% below baseline -> **MEETS** the target |


## 2. Features, pipeline and leakage register

`src/features.py::build_features(df, freq_counts)` (a) left-joins `restaurants.csv` (cuisine, rating, avg_prep_min, price_tier); (b) extracts the hour and `is_peak` (19-21 inclusive) from `order_ts`; (c) encodes the hour as `hour_sin`, `hour_cos`; (d) frequency-encodes `restaurant_id` as `rest_freq` by looking it up in `freq_counts` (absent id -> 0); (e) adds the interaction `distance_x_rain = distance_km x 1[rain or heavy_rain]` and the binned `distance_band` (0-2, 2-5, 5-10, 10+ km).

It is the first step of every saved pipeline as `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, followed by a `ColumnTransformer` (median imputation + `StandardScaler` for numeric; most-frequent imputation + `OneHotEncoder(handle_unknown='ignore')` for categorical; `drop='first'` for linear/Ridge/Lasso/ElasticNet, full one-hot for trees and kNN). All statistics are learned inside `fit`, i.e. on training folds only. `freq_counts` is computed once from the whole training set: it uses no target, so it cannot leak the label, and it is frozen inside the pickled pipeline so serving never recomputes it from request data.

Full-rank check (linear family): `np.linalg.matrix_rank(column_stack([ones, X]))` = **31**, `X.shape[1] + 1` = **31** -> full column rank.

Leakage register (columns of `orders.csv` that are not model inputs):

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; carries no causal information, would let a model memorise rows |
| customer_id | excluded | identifier (personal data); high-cardinality, no generalisation |
| restaurant_id | transformed | used only through the joined restaurant attributes and the training frequency count |
| delivery_time_min | excluded (target) | the quantity being predicted |
| cancelled | excluded | outcome recorded after the order; unknown when the ETA is shown |
| refund_issued | excluded | recorded after the outcome (equals 1 for every cancellation) - pure leakage |
| prep_time_min | excluded | the actual kitchen time is only measured once the food is ready, i.e. after the estimate is shown; the restaurant's historical `avg_prep_min` is used instead |
| rider_load | kept | number of orders already assigned to the rider is known to the dispatch system at checkout |
| is_value_outlier | excluded | Part A audit flag, a deterministic function of order_value_inr; not part of a live request |


## 3. Linear regression and k-nearest neighbours

Mean 5-fold CV RMSE for every odd k (exhaustive grid search, features scaled):

| k | mean_cv_rmse | std_cv_rmse |
|---|---|---|
| 3 | 7.9805 | 0.2272 |
| 5 | 7.5682 | 0.2218 |
| 7 | 7.3787 | 0.2217 |
| 9 | 7.3032 | 0.2233 |
| 11 | 7.2870 | 0.2180 |
| 13 | 7.2701 | 0.1989 |
| 15 | 7.2639 | 0.2013 |
| 17 | 7.2660 | 0.1970 |
| 19 | 7.2777 | 0.2058 |
| 21 | 7.2945 | 0.2172 |
| 23 | 7.3156 | 0.2263 |
| 25 | 7.3404 | 0.2391 |
| 27 | 7.3571 | 0.2305 |
| 29 | 7.3665 | 0.2282 |
| 31 | 7.3834 | 0.2278 |

Chosen k = **15** (lowest mean CV RMSE).

Three largest linear-regression coefficients (numeric features are standardised, so a numeric coefficient is minutes per one standard deviation; a dummy coefficient is the difference in minutes from the dropped baseline category):

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.029 | +14.03 min relative to baseline category weather = clear |
| num__distance_km | 11.538 | +11.54 min per 1 SD increase |
| cat__weather_rain | 5.960 | +5.96 min relative to baseline category weather = clear |

The dropped (baseline) categories are the alphabetically first levels: city Bengaluru, weather clear, payment card, cuisine Biryani, distance band 0-2km.


## 4. Regularisation

| model | chosen | cv_rmse | zero_coefs | n_coefs |
|---|---|---|---|---|
| ridge | {"alpha": 1.0} | 5.4164 | 0 | 30 |
| lasso | {"alpha": 0.01} | 5.4138 | 10 | 30 |
| elasticnet | {"alpha": 0.0031622776601683794, "l1_ratio": 0.8} | 5.4155 | 3 | 30 |

CV RMSE along the alpha grid (13 log-spaced values, 1e-4 to 100):

| alpha | ridge_cv_rmse | lasso_cv_rmse |
|---|---|---|
| 0.0001 | 5.4164 | 5.4163 |
| 0.0003 | 5.4164 | 5.4162 |
| 0.0010 | 5.4164 | 5.4157 |
| 0.0032 | 5.4164 | 5.4144 |
| 0.0100 | 5.4164 | 5.4138 |
| 0.0316 | 5.4164 | 5.4179 |
| 0.1000 | 5.4164 | 5.4606 |
| 0.3162 | 5.4164 | 5.7786 |
| 1.0000 | 5.4164 | 6.4877 |
| 3.1623 | 5.4164 | 8.6740 |
| 10.0000 | 5.4175 | 13.5031 |
| 31.6228 | 5.4267 | 14.5551 |
| 100.0000 | 5.4808 | 14.5551 |

At its chosen alpha, Lasso sets **10** coefficients exactly to zero: `num__items`, `num__rating`, `num__hour_sin`, `num__rest_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed dummy means that category is no different from its baseline; a zeroed numeric feature adds nothing beyond the others (the generator's delivery time does not depend on items, payment mode or city, and Lasso recovers exactly that).

Why Lasso can and Ridge cannot: the L1 penalty |w| has a corner at zero, so for a small enough gradient the optimum sits exactly at w = 0; the L2 penalty w-squared is smooth with zero slope at 0, so it only shrinks coefficients towards zero and never lands on it.


## 5. Tree ensembles

| item | value |
|---|---|
| Random forest | 200 trees, min_samples_leaf=10, max_features=0.5, fitted on the 80% part of the training set |
| Out-of-bag R-squared | 0.8368 |
| R-squared on the ETA validation split (20%) | 0.8350 |
| Test R-squared (reporting figure only) | 0.8328 |
| XGBoost early stopping | lr 0.05, depth 4, patience 50 on the ETA validation split -> best iteration **156** |

OOB and validation R-squared are close, so the out-of-bag estimate is a trustworthy free validation for the forest.

Top-5 random-forest importances by two methods:

| rank | impurity_feature | impurity | permutation_feature | permutation_rmse_increase |
|---|---|---|---|---|
| 1 | num__distance_km | 0.4491 | num__distance_km | 6.7377 |
| 2 | num__avg_prep_min | 0.1238 | num__avg_prep_min | 2.7353 |
| 3 | cat__distance_band_5-10km | 0.0739 | num__distance_x_rain | 0.8404 |
| 4 | cat__distance_band_10km+ | 0.0712 | num__rider_load | 0.5982 |
| 5 | num__distance_x_rain | 0.0670 | num__is_peak | 0.4993 |

They can disagree because impurity importance is computed on training data and inflates continuous, high-cardinality features that offer many split points, while permutation importance measures the actual loss of accuracy on held-out data and shares credit between correlated features.


## 6. Validation protocol, tuning and experiment log

Exhaustive grid search: kNN over k in {3,5,...,31} (and the regularisation grids). Randomised search: XGBoost, 24 sampled configurations, 5-fold CV. `early_stopping_rounds` is used only in the single validation-split fit above, never inside a cross-validated estimator. `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

Randomised search, top 5 configurations:

| rank | cv_rmse | params |
|---|---|---|
| 1 | 5.5286 | {"colsample_bytree": 0.5115, "learning_rate": 0.0482, "max_depth": 3.0, "min_child_weight": 16.0, "n_estimators": 339.0, "reg_lambda": 0.1518, "subsample": 0.8474} |
| 2 | 5.5331 | {"colsample_bytree": 0.9316, "learning_rate": 0.0647, "max_depth": 3.0, "min_child_weight": 1.0, "n_estimators": 197.0, "reg_lambda": 0.5516, "subsample": 0.8675} |
| 3 | 5.5425 | {"colsample_bytree": 0.6763, "learning_rate": 0.0249, "max_depth": 4.0, "min_child_weight": 9.0, "n_estimators": 467.0, "reg_lambda": 0.2781, "subsample": 0.6479} |
| 4 | 5.5564 | {"colsample_bytree": 0.618, "learning_rate": 0.0215, "max_depth": 4.0, "min_child_weight": 9.0, "n_estimators": 356.0, "reg_lambda": 0.7163, "subsample": 0.6102} |
| 5 | 5.5579 | {"colsample_bytree": 0.9609, "learning_rate": 0.013, "max_depth": 5.0, "min_child_weight": 8.0, "n_estimators": 487.0, "reg_lambda": 1.2006, "subsample": 0.8347} |

Experiment log (`experiments/experiment_log.csv`; test columns filled only in the FINAL row):

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|
| R01 | mean_baseline | 14.5551 | 0.2913 | 14.3093 |  |  |  | predicts training mean |
| R02 | linear_regression | 5.4164 | 0.1691 | 5.4133 |  |  |  | OLS, drop='first' |
| R03 | knn_k15 | 7.2639 | 0.2013 | 7.1577 |  |  |  | k chosen by exhaustive 5-fold grid search over odd k 3..31 |
| R04 | ridge | 5.4164 | 0.1692 | 5.4127 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R05 | lasso | 5.4138 | 0.1691 | 5.4078 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R06 | elasticnet | 5.4155 | 0.1691 | 5.4088 |  |  |  | penalty chosen by 5-fold CV over logspace(-4,2,13) |
| R07 | random_forest | 5.8809 | 0.1748 | 5.8112 |  |  |  | 200 trees, min_samples_leaf=10, max_features=0.5 (size-constrained) |
| R08 | xgboost_default | 5.5746 | 0.1744 | 5.5508 |  |  |  | 300 trees, lr 0.05, depth 4 |
| R09 | xgboost_early_stop_iters | 5.5595 | 0.1752 | 5.5264 |  |  |  | n_estimators = best_iteration+1 (157) from early stopping on the ETA validation split |
| R10 | xgboost_random_top1 | 5.5286 | 0.1797 | 5.4983 |  |  |  | randomised search (24 configs), rank 1 |
| R11 | xgboost_random_top2 | 5.5331 | 0.1830 | 5.5073 |  |  |  | randomised search (24 configs), rank 2 |
| R12 | xgboost_random_top3 | 5.5425 | 0.1769 | 5.5349 |  |  |  | randomised search (24 configs), rank 3 |
| FINAL | lasso | 5.4138 | 0.1691 | 5.4078 | 5.5805 | 4.1490 | 0.8568 | chosen by lowest cv_rmse_mean among 11 runs; refit on full training set; test used once |

Chosen model: **lasso** (lowest mean CV RMSE, 5.4138). It is refit on the full training set and scored once on test: RMSE **5.580**, MAE **4.149**, R-squared **0.8568**.


## 7. Residual and segment analysis (test set)

Residual (actual - predicted): mean **0.009** min, standard deviation **5.582** min.

| city | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.281 | 0.018 | 5.286 |
| Delhi | 450 | 5.479 | 0.165 | 5.483 |
| Hyderabad | 426 | 5.430 | -0.063 | 5.436 |
| Mumbai | 525 | 5.425 | 0.195 | 5.427 |
| Pune | 473 | 6.258 | -0.290 | 6.258 |

Distance bands: short < 3 km, medium 3 to < 7 km, long >= 7 km (raw test `distance_km`; rows with missing distance are reported separately).

| band | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| short (<3 km) | 943 | 4.346 | 0.063 | 4.348 |
| medium (3-7 km) | 1,027 | 4.957 | -0.252 | 4.953 |
| long (>=7 km) | 331 | 6.311 | 0.250 | 6.316 |
| distance missing | 91 | 14.165 | 1.516 | 14.162 |

The spread of errors **widens with distance** (residual SD 4.35 -> 4.95 -> 6.32 min). Longer trips carry more traffic uncertainty, so the estimate should be presented as a range whose width grows with distance (e.g. 'arrives in 45-55 min' for short trips, a wider window for long ones) rather than as a single exact minute.

In business language: a typical estimate is off by about **4.1 minutes** (MAE), and RMSE 5.6 min, versus 14.7 min if we quoted the average to everyone.

Limitations: the model does not see the actual kitchen time or live traffic, so it is least reliable for long-distance orders and for orders whose distance is missing (RMSE 14.17 min, because the median distance is imputed). It is trained on four months of synthetic data and must be re-validated before use on new cities or seasons.


## 8. Artefact

`models/eta_pipeline.joblib` saved with `joblib.dump(..., compress=3)`: **3.6 KB** (< 25 MB). SHA-256: `f1fbab1f00a01c74b316efe12d5f27d677d6237bb8e9d43b389e091f0e16d652`. It was reloaded and used to predict the first five rows of `data/test.csv`: 50.09, 58.96, 57.55, 37.32, 58.09 min.

**Security note:** a joblib/pickle file can execute arbitrary code when loaded. Never load a model file from an untrusted source; verify the SHA-256 above before loading.
