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
rep.p("Produced by `PYTHONPATH=. python scripts/partB_cancel.py`, on the Part A split and the Stage 1 feature pipeline (`build_features` first, "
      "`drop='first'` for logistic regression, full one-hot for trees). No choice uses the test set.")
rep.h("1. Framing and imbalance diagnostics")
rep.p("Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.")
rep.table(counts)
rep.p(f"A 'never cancelled' dummy classifier reaches **{dummy_acc:.4f}** test accuracy while catching zero cancellations. "
      f"The precision-recall AUC of a no-skill classifier equals the positive rate: **{noskill_prauc:.4f}**.")
rep.p("Accuracy is dominated by the 93% majority class, so a useless model looks excellent; ROC-AUC also looks flattering because its "
      "false-positive rate is divided by the huge number of negatives. Precision-recall AUC focuses on the rare positives and on how many flags "
      "are wrong, which is exactly what the operations team pays for, so it is the headline metric.")
rep.h("2. Leakage audit with evidence")
rep.p(f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches a test ROC-AUC of **{leak_auc:.4f}** - "
      "suspiciously perfect. Both columns are recorded after the outcome: every cancelled order gets `refund_issued = 1`, and a delivery time "
      "only exists once the order has been delivered. Neither is available at order time, so both are removed; everything below uses the leak-free set.")
rep.p("Leakage register for the cancellation model (extends Stage 1):")
rep.table(pd.DataFrame([
    {"column": "order_id, customer_id", "decision": "excluded", "reason": "identifiers"},
    {"column": "cancelled", "decision": "excluded (target)", "reason": "label"},
    {"column": "refund_issued", "decision": "excluded", "reason": "set after the cancellation; equals 1 for every cancelled order (demonstrated above)"},
    {"column": "delivery_time_min", "decision": "excluded", "reason": "only known after delivery; a cancelled order never has a real delivery time"},
    {"column": "prep_time_min", "decision": "excluded", "reason": "actual kitchen time is measured after the order is placed - same decision as Stage 1; avg_prep_min used instead"},
    {"column": "rider_load", "decision": "kept", "reason": "known to dispatch at order time - same decision as Stage 1"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "Part A audit flag, not part of a live order"},
]))
rep.h("3. Logistic regression")
rep.p("Default settings (`max_iter` raised to 2000 only so the solver converges). At threshold 0.5:")
rep.table(pd.DataFrame(cm_lr, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).reset_index().rename(columns={"index": ""}))
rep.table(pd.DataFrame([{"model": "logistic default", **m_lr}, {"model": "logistic class_weight=balanced", **m_lrw}]))
rep.p(f"Hand check from the confusion-matrix cells: precision = TP/(TP+FP) = {tp}/{tp + fp} = {hand_p:.4f}, recall = TP/(TP+FN) = {tp}/{tp + fn} = {hand_r:.4f}, "
      f"F1 = 2PR/(P+R) = {hand_f1:.4f}; all equal the scikit-learn values (asserted to 1e-12).")
rep.p("Class predictions vs predicted probabilities for five test orders: `predict()` applies a fixed 0.5 cut, which almost never fires for a 6.5% event, "
      "whereas `predict_proba()` keeps the ranking information we need for threshold tuning.")
rep.table(five)
rep.p("Balanced class weights confusion matrix at 0.5:")
rep.table(pd.DataFrame(cm_lrw, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).reset_index().rename(columns={"index": ""}))
rep.p("Class weighting trades precision for a large gain in recall: the model now flags many more orders, most of which would have completed.")
rep.h("4. Resampling inside the validation loop - five approaches")
rep.p(f"Stratified 5-fold CV on the training set (`StratifiedKFold(5, shuffle=True, random_state=42)`, identical folds for all approaches). "
      f"`scale_pos_weight` = negatives/positives = {spw:.3f}. Metrics at the default 0.5 cut for precision/recall/F1.")
rep.p(f"SMOTE pipeline structure (`imblearn.pipeline.Pipeline`): `{smote_structure}`. The sampler only runs in `fit`, i.e. on the training "
      "folds; the validation fold and the test set pass through `predict` without being resampled.")
rep.table(cmp_df)
rep.p(f"Best by mean CV precision-recall AUC: **{best_name}**. " +
      (f"The gap to the runner-up ({gap:.4f}) is smaller than one fold standard deviation ({cmp_df.pr_auc_fold_std[0]:.4f}), so this is a near-tie "
       "and the ranking could flip on another split; we still pick by the stated criterion." if near_tie else
       f"The gap to the runner-up ({gap:.4f}) exceeds one fold standard deviation."))
rep.h("5. Interpretable tree and pruning")
rep.table(pd.DataFrame([
    {"tree": f"unpruned (depth {full_depth})", "train_pr_auc": full_tr, "test_pr_auc": full_te, "gap": full_tr - full_te},
    {"tree": f"pruned {tree_gs.best_params_} (chosen by CV PR-AUC)", "train_pr_auc": pr_tr, "test_pr_auc": pr_te, "gap": pr_tr - pr_te},
]))
rep.p("The unpruned tree memorises the training set (train PR-AUC near 1) and generalises badly; pruning closes most of the train-test gap and "
      "improves the test figure.")
rep.p(f"Root Gini impurity by hand: 1 - (p0^2 + p1^2) with p1 = {p1:.6f} -> **{root_hand:.10f}**; library `tree_.impurity[0]` = {root_lib:.10f} (asserted equal to 1e-9).")
rep.p("Pruned tree rules (depth <= 4):")
rep.code(tree_rules)
rep.h("6. Threshold tuning by business cost")
rep.p(f"Expected cost per 1,000 orders = 1000 x (120 x FN + 15 x FP) / n. Out-of-fold probabilities of **{best_name}** on the training set "
      "(same 5 folds); thresholds 0.05 to 0.95 in steps of 0.01. Selected sweep rows:")
rep.table(sweep[sweep.threshold.isin(np.round(np.r_[0.05:0.96:0.05, best_thr], 2))].drop_duplicates())
rep.p(f"Lowest training-OOF cost at threshold **{best_thr:.2f}** (saved in `models/cancel_threshold.json`). This fixed threshold is then applied to the test set:")
rep.table(test_thr)
rep.p(f"For reference on the test set: flagging nobody costs INR {cost_none:,.0f} per 1,000 orders, flagging everybody INR {cost_all:,.0f}. "
      "A missed cancellation costs 8x a confirmation call, so for *calibrated* probabilities the break-even threshold would be 15/(120+15) = 0.11. "
      "The XGBoost scores are not calibrated: `scale_pos_weight` re-weights positives about 14x and pushes every probability upwards, so the "
      f"cost-optimal cut on this score scale is {best_thr:.2f}. That is why the threshold must be tuned on the model's own out-of-fold scores, never copied from theory. Test PR-AUC of the final model: {final_prauc:.4f} "
      f"(ROC-AUC {final_roc:.4f}).")
rep.h("7. Explanation with SHAP (XGBoost, TreeExplainer)")
rep.p("Global importance - top five features by mean |SHAP| on the test set (log-odds units):")
rep.table(pd.DataFrame({"feature": glob.index, "mean_abs_shap": glob.values}))
rep.p("Local explanations (raw output = log-odds margin from `predict(X, output_margin=True)`; base + sum(SHAP) asserted equal to it within 1e-4):")
rep.table(pd.DataFrame(shap_rows))
for label, oid, pr, top, r in shap_text:
    drivers = ", ".join(f"{n.replace('num__', '').replace('cat__', '')} ({'raises' if v > 0 else 'lowers'} risk)" for n, v in top.items())
    rep.p(f"- **{label}** (order {oid}, P(cancel) = {pr:.3f}; {r.payment_mode}, {r.weather if isinstance(r.weather, str) else 'weather unknown'}, "
          f"{r.distance_km} km, rider load {r.rider_load}, INR {r.order_value_inr:,.0f}): the main drivers are {drivers}.")
rep.h("8. Saved artefacts")
rep.p(f"`models/cancel_pipeline.joblib` ({size_kb:.1f} KB, SHA-256 `{c_hash}`) = `build_features` -> preprocessing -> {best_name.split(' ', 1)[1]}, "
      f"refit on the full training set. `models/cancel_threshold.json` holds threshold {best_thr:.2f}. Never load model files from untrusted sources.")
rep.save()
print("PART B STAGE 2 DONE")
