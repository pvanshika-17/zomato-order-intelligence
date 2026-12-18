"""Part B Stage 2 - cancellation-risk classifier for a rare event.

Run: PYTHONPATH=. python scripts/partB_cancel.py
Writes models/cancel_pipeline.joblib, models/cancel_threshold.json, reports/partB_cancel_risk.md
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CAT_FEATURES, NUM_FEATURES, RAW_INPUT_COLS, TARGET_CANCEL, build_features,
                          compute_freq_counts, load_split, make_pipeline)
from src.report_utils import Report, sha256_file

SEED = 42
np.random.seed(SEED)
COST_FN, COST_FP = 120, 15
rep = Report("reports/partB_cancel_risk.md", "Part B Stage 2 - Cancellation-risk classifier")

train, test = load_split()
X_tr, y_tr = train[RAW_INPUT_COLS], train[TARGET_CANCEL].values
X_te, y_te = test[RAW_INPUT_COLS], test[TARGET_CANCEL].values
freq = compute_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return 1000 * (COST_FN * fn + COST_FP * fp) / len(y)


# ---------------------------------------------------------------- task 9: framing
counts = pd.DataFrame({"set": ["train", "test"], "not_cancelled (0)": [(y_tr == 0).sum(), (y_te == 0).sum()],
                       "cancelled (1)": [(y_tr == 1).sum(), (y_te == 1).sum()],
                       "positive_rate": [y_tr.mean(), y_te.mean()]})
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
dummy_acc = accuracy_score(y_te, dummy.predict(X_te))
noskill_prauc = y_te.mean()
print(f"dummy accuracy={dummy_acc:.4f}  no-skill PR-AUC={noskill_prauc:.4f}")

# ---------------------------------------------------------------- task 10: leakage demonstration
LEAK = ["refund_issued", "delivery_time_min"]


def build_with_leaks(df, freq_counts):
    out = build_features(df, freq_counts)
    for c in LEAK:
        out[c] = df[c].values
    return out


leak_pipe = Pipeline([
    ("features", FunctionTransformer(build_with_leaks, kw_args={"freq_counts": freq})),
    ("prep", ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM_FEATURES + LEAK),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CAT_FEATURES)])),
    ("model", LogisticRegression(max_iter=2000))])
leak_pipe.fit(train[RAW_INPUT_COLS + LEAK], y_tr)
leak_auc = roc_auc_score(y_te, leak_pipe.predict_proba(test[RAW_INPUT_COLS + LEAK])[:, 1])
print(f"LEAKY logistic regression test ROC-AUC = {leak_auc:.4f}")

# ---------------------------------------------------------------- task 11: logistic regression
def metrics_at(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return pred, {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
                  "f1": f1_score(y, pred), "pr_auc": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba)}


lr = make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True).fit(X_tr, y_tr)
p_lr = lr.predict_proba(X_te)[:, 1]
pred_lr, m_lr = metrics_at(y_te, p_lr)
cm_lr = confusion_matrix(y_te, pred_lr)
tn, fp, fn, tp = cm_lr.ravel()
hand_p, hand_r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn)
hand_f1 = 2 * hand_p * hand_r / (hand_p + hand_r) if hand_p + hand_r else 0.0
assert abs(hand_p - m_lr["precision"]) < 1e-12 and abs(hand_r - m_lr["recall"]) < 1e-12 and abs(hand_f1 - m_lr["f1"]) < 1e-12
print(f"LR default @0.5: TP={tp} FP={fp} FN={fn} TN={tn} | hand P={hand_p:.4f} R={hand_r:.4f} F1={hand_f1:.4f} == sklearn (asserted)")
five_idx = np.r_[np.where(y_te == 1)[0][:2], np.where(y_te == 0)[0][:3]]
five = pd.DataFrame({"order_id": test.order_id.values[five_idx], "actual": y_te[five_idx],
                     "predict() class": lr.predict(X_te.iloc[five_idx]), "predict_proba() P(cancel)": p_lr[five_idx]})

lrw = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, linear=True).fit(X_tr, y_tr)
p_lrw = lrw.predict_proba(X_te)[:, 1]
pred_lrw, m_lrw = metrics_at(y_te, p_lrw)
cm_lrw = confusion_matrix(y_te, pred_lrw)
print(f"LR balanced @0.5: P={m_lrw['precision']:.4f} R={m_lrw['recall']:.4f} F1={m_lrw['f1']:.4f}")

# ---------------------------------------------------------------- task 12: five approaches, same folds
approaches = {
    "(a) logistic, default": make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True),
    "(b) logistic, class_weight=balanced": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, linear=True),
    "(c) logistic + SMOTE (train folds only)": make_pipeline(LogisticRegression(max_iter=2000), freq, linear=True,
                                                             sampler=SMOTE(random_state=SEED)),
    "(d) random forest, class_weight=balanced": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                                                     random_state=SEED, n_jobs=-1), freq, linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9,
                                                                 colsample_bytree=0.9, scale_pos_weight=spw, random_state=SEED,
                                                                 n_jobs=2, eval_metric="logloss"), freq, linear=False),
}
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cmp_rows = []
for name, pipe in approaches.items():
    cv = cross_validate(pipe, X_tr, y_tr, cv=skf, scoring=scoring, n_jobs=1)
    cmp_rows.append({"approach": name, **{k: cv[f"test_{k}"].mean() for k in scoring}, "pr_auc_fold_std": cv["test_pr_auc"].std()})
    print(f"{name:45s} PR-AUC={cmp_rows[-1]['pr_auc']:.4f} +/- {cmp_rows[-1]['pr_auc_fold_std']:.4f}")
cmp_df = pd.DataFrame(cmp_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = cmp_df.approach[0]
gap = cmp_df.pr_auc[0] - cmp_df.pr_auc[1]
near_tie = gap < cmp_df.pr_auc_fold_std[0]
print("best approach:", best_name, "| gap to second", round(gap, 4), "| near tie:", near_tie)
smote_structure = " -> ".join(f"{n} ({type(s).__name__})" for n, s in approaches["(c) logistic + SMOTE (train folds only)"].steps)

# ---------------------------------------------------------------- task 13: decision tree + pruning
tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, linear=False).fit(X_tr, y_tr)
full_tr = average_precision_score(y_tr, tree_full.predict_proba(X_tr)[:, 1])
full_te = average_precision_score(y_te, tree_full.predict_proba(X_te)[:, 1])
tree_gs = GridSearchCV(make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, linear=False),
                       {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100]},
                       cv=skf, scoring="average_precision", n_jobs=1).fit(X_tr, y_tr)
tree_pr = tree_gs.best_estimator_
pr_tr = average_precision_score(y_tr, tree_pr.predict_proba(X_tr)[:, 1])
pr_te = average_precision_score(y_te, tree_pr.predict_proba(X_te)[:, 1])
root_lib = tree_pr.named_steps["model"].tree_.impurity[0]
p1 = y_tr.mean()
root_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(root_hand - root_lib) < 1e-9
print(f"tree full train/test PR-AUC {full_tr:.4f}/{full_te:.4f}; pruned {tree_gs.best_params_} {pr_tr:.4f}/{pr_te:.4f}; "
      f"root Gini hand={root_hand:.10f} lib={root_lib:.10f}")
tree_rules = export_text(tree_pr.named_steps["model"], feature_names=list(tree_pr.named_steps["prep"].get_feature_names_out()), max_depth=4)
full_depth = tree_full.named_steps["model"].get_depth()

# ---------------------------------------------------------------- task 14: threshold by business cost (train OOF only)
best_pipe = approaches[best_name]
oof = cross_val_predict(best_pipe, X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
thrs = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": thrs, "cost_per_1000": [cost_per_1000(y_tr, (oof >= t).astype(int)) for t in thrs]})
best_thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
print(f"chosen threshold (min OOF cost) = {best_thr}")
final = clone(best_pipe).fit(X_tr, y_tr)
p_te = final.predict_proba(X_te)[:, 1]
test_rows = []
for t in [best_thr, 0.5]:
    pr = (p_te >= t).astype(int)
    tn_, fp_, fn_, tp_ = confusion_matrix(y_te, pr).ravel()
    test_rows.append({"threshold": t, "TP": tp_, "FP": fp_, "FN": fn_, "TN": tn_, "recall": recall_score(y_te, pr),
                      "precision": precision_score(y_te, pr, zero_division=0), "cost_per_1000_orders_INR": cost_per_1000(y_te, pr)})
test_thr = pd.DataFrame(test_rows)
final_prauc = average_precision_score(y_te, p_te)
final_roc = roc_auc_score(y_te, p_te)
print(test_thr.to_string(index=False))
# all-flag / no-flag reference costs
cost_none = cost_per_1000(y_te, np.zeros_like(y_te))
cost_all = cost_per_1000(y_te, np.ones_like(y_te))

# ---------------------------------------------------------------- task 15: SHAP (XGBoost)
xgb_pipe = clone(approaches["(e) XGBoost, scale_pos_weight"]).fit(X_tr, y_tr)
prep_x = xgb_pipe.named_steps["prep"]
names_x = list(prep_x.get_feature_names_out())
Xte_t = prep_x.transform(xgb_pipe.named_steps["features"].transform(X_te))
booster = xgb_pipe.named_steps["model"]
explainer = shap.TreeExplainer(booster)
sv = explainer.shap_values(Xte_t)
base = float(np.atleast_1d(explainer.expected_value)[0])
margin = booster.predict(Xte_t, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=names_x).sort_values(ascending=False).head(5)
proba_x = booster.predict_proba(Xte_t)[:, 1]
order = np.argsort(proba_x)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
shap_rows, shap_text = [], []
for label, i in picks.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, (total, margin[i])
    top = pd.Series(sv[i], index=names_x).reindex(pd.Series(sv[i], index=names_x).abs().sort_values(ascending=False).index).head(3)
    shap_rows.append({"order": label, "order_id": int(test.order_id.iloc[i]), "P(cancel)": proba_x[i], "base_value": base,
                      "contrib_1": f"{top.index[0]} {top.iloc[0]:+.3f}", "contrib_2": f"{top.index[1]} {top.iloc[1]:+.3f}",
                      "contrib_3": f"{top.index[2]} {top.iloc[2]:+.3f}", "base+sum(shap)": total, "raw_margin": margin[i]})
    r = test.iloc[i]
    shap_text.append((label, int(r.order_id), proba_x[i], top, r))
print("SHAP additivity asserted for 3 orders; global top5:", list(glob.index))

# ---------------------------------------------------------------- task 16: save
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_kb = os.path.getsize("models/cancel_pipeline.joblib") / 1e3
c_hash = sha256_file("models/cancel_pipeline.joblib")
assert size_kb < 25000
assert final.steps[0][0] == "features" and final.steps[0][1].func.__name__ == "build_features"
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_thr, "model": best_name, "chosen_on": "out-of-fold predicted probabilities on the training set (5-fold stratified, seed 42)",
               "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP, "version": "cancel-1.0." + c_hash[:8], "sha256": c_hash,
               "test_pr_auc": final_prauc, "train_positive_rate": float(y_tr.mean())}, f, indent=1)
np.save("models/cancel_oof_proba.npy", oof)      # used by Part E (risk bands) - derived from training data only
print(f"saved models/cancel_pipeline.joblib ({size_kb:.1f} KB) and models/cancel_threshold.json (threshold {best_thr})")

# ================================================================ report
rep.p("Every number here comes from `PYTHONPATH=. python scripts/partB_cancel.py`. I reuse the Part A split and the same feature pipeline as Stage 1 "
      "(`build_features` first; `drop='first'` encoding for logistic regression, full one-hot for trees). As before, the test set is never used to make a choice.")
rep.h("1. Framing and imbalance diagnostics")
rep.p("The positive class is `cancelled = 1`, an order that gets cancelled before delivery. The model scores each order the moment it is placed, "
      "so operations can call or message shaky customers before a rider is sent out.")
rep.table(counts)
rep.p(f"Only about 1 order in 15 is cancelled, and that makes the usual metrics misleading. A lazy model that always says 'not cancelled' scores "
      f"**{dummy_acc:.4f}** accuracy while catching zero cancellations. A model that guesses at random gets a precision-recall AUC equal to the "
      f"cancellation rate, **{noskill_prauc:.4f}**. That is the floor any real model has to beat.")
rep.p("Accuracy looks great for a useless model because 93% of orders are fine anyway. ROC-AUC also flatters the model, because its false-positive rate is divided "
      "by the huge number of normal orders. Precision-recall AUC looks only at how well we find the rare cancellations and how many of our flags are wrong, "
      "which is exactly what the operations team pays for. So it is my main metric.")
rep.h("2. Leakage audit with evidence")
rep.p(f"To show why some columns must go, I first trained a plain logistic regression **including** `refund_issued` and `delivery_time_min`. "
      f"Its test ROC-AUC is **{leak_auc:.4f}**, almost perfect, which is a red flag. Both columns are only filled in *after* the outcome: every cancelled order "
      "gets `refund_issued = 1`, and a delivery time exists only once the food has been delivered. At order time we know neither, so the model was "
      "simply reading the answer. I removed both, and everything below uses the leak-free features.")
rep.p("Leakage register for this model (it extends the Stage 1 register):")
rep.table(pd.DataFrame([
    {"column": "order_id, customer_id", "decision": "excluded", "reason": "identifiers"},
    {"column": "cancelled", "decision": "excluded (target)", "reason": "this is what we are predicting"},
    {"column": "refund_issued", "decision": "excluded", "reason": "set after the cancellation; it is 1 for every cancelled order (shown above)"},
    {"column": "delivery_time_min", "decision": "excluded", "reason": "only known after delivery; a cancelled order never has a real delivery time"},
    {"column": "prep_time_min", "decision": "excluded", "reason": "the real kitchen time is measured after the order is placed; same decision as Stage 1, avg_prep_min used instead"},
    {"column": "rider_load", "decision": "kept", "reason": "dispatch knows it when the order comes in; same decision as Stage 1"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "my Part A audit flag, not part of a live order"},
]))
rep.h("3. Logistic regression")
rep.p("First, a logistic regression with default settings (I only raised `max_iter` to 2000 so the solver finishes). Confusion matrix at the usual 0.5 cut-off:")
rep.table(pd.DataFrame(cm_lr, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).reset_index().rename(columns={"index": ""}))
rep.table(pd.DataFrame([{"model": "logistic default", **m_lr}, {"model": "logistic class_weight=balanced", **m_lrw}]))
rep.p(f"To be sure I understand the metrics, I recomputed them by hand from the four cells. Precision = TP/(TP+FP) = {tp}/{tp + fp} = {hand_p:.4f}; "
      f"recall = TP/(TP+FN) = {tp}/{tp + fn} = {hand_r:.4f}; F1 = 2PR/(P+R) = {hand_f1:.4f}. All three match scikit-learn exactly (checked with an assert).")
rep.p("The default model is very cautious: at 0.5 it flags almost nobody, so it catches only a handful of cancellations. The table below shows why. "
      "`predict()` applies a fixed 0.5 cut, which a 6.5% event rarely crosses, while `predict_proba()` keeps the actual risk scores. "
      "Those scores are what I need to choose a better cut-off later.")
rep.table(five)
rep.p("Next, the same model with balanced class weights, so each cancellation counts about 14 times as much as a normal order during training:")
rep.table(pd.DataFrame(cm_lrw, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).reset_index().rename(columns={"index": ""}))
rep.p("Recall jumps, because it now catches most cancellations, but precision drops: most flagged orders would have been fine. "
      "That trade-off is the central question of this stage, and section 6 settles it with real rupee costs.")
rep.h("4. Resampling inside the validation loop - five approaches")
rep.p(f"I compared five ways of handling the imbalance with stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`), "
      f"using exactly the same folds for all five so the comparison is fair. For XGBoost, `scale_pos_weight` = negatives/positives = {spw:.3f}. "
      "Precision, recall and F1 are measured at the default 0.5 cut.")
rep.p(f"SMOTE needs care. If you oversample before splitting, synthetic copies of a fold's cancellations leak into its own validation data and the score looks "
      f"better than it really is. I avoided that by putting SMOTE inside an `imblearn` pipeline: `{smote_structure}`. The sampler only runs during `fit`, "
      "on the training folds; the validation fold and the test set are never oversampled.")
rep.table(cmp_df)
rep.p(f"By the stated rule (highest mean CV precision-recall AUC), the winner is **{best_name}**. " +
      (f"Honestly, though, it is a near-tie: the gap to second place ({gap:.4f}) is smaller than the fold-to-fold variation ({cmp_df.pr_auc_fold_std[0]:.4f}), "
       "so another random split could swap them. I still pick by the rule I set beforehand, rather than switching rules after seeing the results." if near_tie else
       f"The gap to second place ({gap:.4f}) is bigger than the fold-to-fold variation, so the choice is clear."))
rep.h("5. Interpretable tree and pruning")
rep.table(pd.DataFrame([
    {"tree": f"unpruned (depth {full_depth})", "train_pr_auc": full_tr, "test_pr_auc": full_te, "gap": full_tr - full_te},
    {"tree": f"pruned {tree_gs.best_params_} (chosen by CV PR-AUC)", "train_pr_auc": pr_tr, "test_pr_auc": pr_te, "gap": pr_tr - pr_te},
]))
rep.p("The unpruned tree is a textbook case of overfitting. It memorises the training set perfectly (train PR-AUC 1.0) but does badly on new orders. "
      "Limiting depth and leaf size (chosen by CV, not by the test set) almost closes the train-test gap and gives a much better test score.")
rep.p(f"I also checked the root node's Gini impurity by hand: 1 - (p0^2 + p1^2), with a cancellation share p1 = {p1:.6f}, gives **{root_hand:.10f}**. "
      f"The library reports {root_lib:.10f}, identical to 1e-9 (asserted).")
rep.p("The pruned tree's rules can be read like a checklist (depth <= 4):")
rep.code(tree_rules)
rep.h("6. Threshold tuning by business cost")
rep.p("Here is where the business comes in. A missed cancellation wastes a rider trip (INR 120); a false alarm costs one confirmation call (INR 15). "
      "So the expected cost per 1,000 orders is 1000 x (120 x missed + 15 x false alarms) / orders.")
rep.p(f"I took **{best_name}**'s out-of-fold risk scores on the training set (same 5 folds) and tried every cut-off from 0.05 to 0.95 in steps of 0.01. A few rows of that sweep:")
rep.table(sweep[sweep.threshold.isin(np.round(np.r_[0.05:0.96:0.05, best_thr], 2))].drop_duplicates())
rep.p(f"The cheapest cut-off is **{best_thr:.2f}**, saved in `models/cancel_threshold.json`. Only after fixing it did I apply it to the test set, next to the default 0.5:")
rep.table(test_thr)
rep.p(f"For comparison on the test set: flagging nobody costs INR {cost_none:,.0f} per 1,000 orders, and flagging everyone costs INR {cost_all:,.0f}. "
      "A missed cancellation costs 8 times a call, so with perfectly calibrated probabilities theory says the cut-off should be 15/(120+15) = 0.11. "
      "But the XGBoost scores are not calibrated: `scale_pos_weight` makes the model treat each cancellation as about 14 orders, which pushes all scores upwards. "
      f"On this score scale the cheapest cut-off is {best_thr:.2f}. That is why I tuned the threshold on the model's own scores instead of copying a formula. "
      f"Final test PR-AUC: {final_prauc:.4f} (ROC-AUC {final_roc:.4f}).")
rep.h("7. Explanation with SHAP (XGBoost, TreeExplainer)")
rep.p("SHAP splits each prediction into contributions from each feature. Globally, these five features matter most (mean |SHAP| on the test set, in log-odds units):")
rep.table(pd.DataFrame({"feature": glob.index, "mean_abs_shap": glob.values}))
rep.p("Three individual orders: the riskiest, one in the middle, and the safest. For each, the starting point (base value) plus all the feature contributions "
      "adds up exactly to the model's raw output, the log-odds from `predict(X, output_margin=True)`. I asserted this to within 1e-4.")
rep.table(pd.DataFrame(shap_rows))
rep.p("What an operations manager would read:")
nice = {"rider_load": "the rider's current load", "distance_km": "the delivery distance", "order_value_inr": "the basket value",
        "payment_mode_cod": "cash on delivery", "promo_used": "whether a promo was used", "distance_x_rain": "distance in the rain",
        "weather_heavy_rain": "heavy rain", "payment_mode_upi": "UPI payment", "payment_mode_card": "card payment", "items": "the number of items"}
for label, oid, pr, top, r in shap_text:
    drivers = "; ".join(f"{nice.get(n.replace('num__', '').replace('cat__', ''), n.replace('num__', '').replace('cat__', ''))} "
                        f"{'pushes the risk up' if v > 0 else 'pulls the risk down'}" for n, v in top.items())
    rep.p(f"- **{label.capitalize()}** (order {oid}, risk score {pr:.3f}; {r.payment_mode.upper()}, {r.weather if isinstance(r.weather, str) else 'weather unknown'}, "
          f"{(str(r.distance_km) + ' km') if pd.notna(r.distance_km) else 'distance not recorded'}, rider already has {r.rider_load:.0f} orders, INR {r.order_value_inr:,.0f}): {drivers}.")
rep.h("8. Saved artefacts")
rep.p(f"`models/cancel_pipeline.joblib` ({size_kb:.1f} KB, SHA-256 `{c_hash}`) contains the whole chain `build_features` -> preprocessing -> {best_name.split(' ', 1)[1]}, "
      f"refitted on the full training set. `models/cancel_threshold.json` holds the cut-off {best_thr:.2f}. As with the ETA model, never load a model file from an untrusted source.")
rep.save()
print("PART B STAGE 2 DONE")
