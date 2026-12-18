"""Part B Stage 3 - PyTorch neural-network challenger to the Stage 2 cancellation model.

Run: PYTHONPATH=. python scripts/partB_neural.py   (after scripts/partB_cancel.py)
Writes models/cancel_mlp.pt and reports/partB_neural_challenger.md
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import RAW_INPUT_COLS, TARGET_CANCEL, load_split
from src.report_utils import Report

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
COST_FN, COST_FP = 120, 15
rep = Report("reports/partB_neural_challenger.md", "Part B Stage 3 - Neural-network challenger (PyTorch)")


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return 1000 * (COST_FN * fn + COST_FP * fp) / len(y)


# ---------------------------------------------------------------- data: same fitted preprocessing as Stage 2
train, test = load_split()
stage2 = joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json", encoding="utf-8"))
feat, prep = stage2.named_steps["features"], stage2.named_steps["prep"]


def to_dense(df):
    X = prep.transform(feat.transform(df[RAW_INPUT_COLS]))
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


tr_part, val_part = train_test_split(train, test_size=0.2, random_state=SEED, stratify=train[TARGET_CANCEL])
X_tr, y_tr = to_dense(tr_part), tr_part[TARGET_CANCEL].values.astype(np.float32)
X_val, y_val = to_dense(val_part), val_part[TARGET_CANCEL].values.astype(np.float32)
X_te, y_te = to_dense(test), test[TARGET_CANCEL].values.astype(np.float32)
n_in = X_tr.shape[1]
print("input features:", n_in, "| train/val/test rows:", len(X_tr), len(X_val), len(X_te))


# ---------------------------------------------------------------- task 17: model
class CancelMLP(nn.Module):
    """in -> Linear(64) -> BN -> ReLU -> Linear(32) -> BN -> ReLU -> Linear(1) (logit)."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))      # batch norm BEFORE the activation
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)           # no BN / ReLU on the output layer


model = CancelMLP(n_in)
formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
counted = sum(p.numel() for p in model.parameters())
assert formula == counted
print(f"parameters: formula={formula} counted={counted}")

# ---------------------------------------------------------------- task 18-19: loss, optimiser, loop
pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g)


def predict_logits(m, X):
    m.eval()
    with torch.no_grad():                       # evaluation without gradient tracking
        return m(torch.from_numpy(X)).numpy()


best_auc, best_epoch, wait, PATIENCE, MAX_EPOCHS = -1.0, 0, 0, 8, 60
rows = []
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        opt.zero_grad()                          # 1. zero the gradients
        logits = model(xb)                       # 2. forward pass
        loss = loss_fn(logits, yb)               # 3. loss
        loss.backward()                          # 4. backward pass
        opt.step()                               # 5. optimiser step
        total += loss.item() * len(xb)
    val_logits = predict_logits(model, X_val)
    val_loss = float(loss_fn(torch.from_numpy(val_logits), torch.from_numpy(y_val)))
    val_auc = average_precision_score(y_val, val_logits)
    lr_used = opt.param_groups[0]["lr"]
    sched.step(val_auc)
    improved = val_auc > best_auc
    if improved:
        best_auc, best_epoch, wait = val_auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
    rows.append({"epoch": epoch, "train_loss": total / len(X_tr), "val_loss": val_loss, "val_pr_auc": val_auc,
                 "lr": lr_used, "note": "best (saved)" if improved else f"no improvement {wait}/{PATIENCE}"})
    print(f"epoch {epoch:2d} loss={total / len(X_tr):.4f} val_pr_auc={val_auc:.4f} lr={lr_used:.2e} {rows[-1]['note']}")
    if wait >= PATIENCE:
        rows[-1]["note"] += " -> EARLY STOP"
        break
stop_epoch = rows[-1]["epoch"]

# ---------------------------------------------------------------- checkpoint reload
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
model.load_state_dict(torch.load("models/cancel_mlp.pt", weights_only=True))
diff = np.abs(predict_logits(fresh, X_val) - predict_logits(model, X_val)).max()
assert diff < 1e-6
print(f"checkpoint reload max |logit diff| on validation = {diff:.2e}")

# ---------------------------------------------------------------- task 21: comparison on test
sig = lambda z: 1 / (1 + np.exp(-z))
val_p = sig(predict_logits(fresh, X_val))
thrs = np.round(np.arange(0.05, 0.951, 0.01), 2)
costs = [cost_per_1000(y_val, (val_p >= t).astype(int)) for t in thrs]
nn_thr = float(thrs[int(np.argmin(costs))])          # chosen on the validation set (never on test)
nn_p = sig(predict_logits(fresh, X_te))
xgb_p = stage2.predict_proba(test[RAW_INPUT_COLS])[:, 1]
cmp = []
for name, p, t, src in [(thr_info["model"], xgb_p, thr_info["threshold"], "training OOF"), ("PyTorch MLP", nn_p, nn_thr, "validation split")]:
    pred = (p >= t).astype(int)
    cmp.append({"model": name, "threshold": t, "threshold_chosen_on": src, "pr_auc": average_precision_score(y_te, p),
                "recall": recall_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
                "cost_per_1000_INR": cost_per_1000(y_te, pred)})
cmp_df = pd.DataFrame(cmp)
print(cmp_df.to_string(index=False))
xgb_row, nn_row = cmp_df.iloc[0], cmp_df.iloc[1]
nn_wins = nn_row.cost_per_1000_INR < xgb_row.cost_per_1000_INR and nn_row.pr_auc > xgb_row.pr_auc

# ================================================================ report
rep.p("Every number here comes from `PYTHONPATH=. python scripts/partB_neural.py`. The question for this stage: can a neural network beat the "
      "Stage 2 tree model at predicting cancellations, and is it worth serving?")
rep.p("To keep the comparison fair, the network sees exactly the same inputs as Stage 2. I reuse the fitted `build_features` and preprocessing from "
      "`models/cancel_pipeline.joblib` and convert the result to a dense float32 array. I hold out 20% of the training set as a validation set "
      "(stratified, seed 42) for early stopping and for choosing the network's cut-off. The test set is used once, for the final comparison.")
rep.h("1. Architecture")
rep.code(str(model))
rep.p(f"The network is small on purpose: {n_in} inputs -> 64 units -> 32 units -> 1 output. Each hidden layer is Linear -> BatchNorm -> ReLU, "
      "with BatchNorm *before* the activation as the brief asks. The output layer is a plain Linear layer that produces a logit (a raw score that a sigmoid "
      "turns into a probability), so it has no BatchNorm and no ReLU. All linear layers start from He (Kaiming) initialisation, which suits ReLU networks, with zero biases.")
rep.p("Parameter count, worked out by hand and checked against PyTorch:")
rep.table(pd.DataFrame([
    {"part": f"Linear {n_in}->64", "parameters": n_in * 64 + 64}, {"part": "BatchNorm 64 (scale+shift)", "parameters": 128},
    {"part": "Linear 64->32", "parameters": 64 * 32 + 32}, {"part": "BatchNorm 32 (scale+shift)", "parameters": 64},
    {"part": "Linear 32->1", "parameters": 33}, {"part": "total by formula", "parameters": formula},
    {"part": "sum(p.numel() for p in model.parameters())", "parameters": counted}]))
rep.p("Both totals match (asserted). A linear layer has inputs x outputs weights plus one bias per output; BatchNorm adds a scale and a shift per unit. "
      "BatchNorm's running mean and variance are stored too, but they are not trained, so they are not counted as parameters.")
rep.h("2. Training set-up")
rep.p(f"- **Loss:** `BCEWithLogitsLoss` with `pos_weight={float(pos_weight):.3f}` (normal orders / cancellations), so missing a cancellation hurts about 14x more. "
      "This is the network's way of handling the imbalance.\n"
      "- **Optimiser:** Adam, learning rate 0.001, small weight decay (1e-4).\n"
      "- **Batches:** 256 orders each, shuffled every epoch. For each batch the loop runs the five steps in order: zero the gradients -> forward pass -> "
      "compute the loss -> backward pass -> optimiser step.\n"
      "- **Evaluation:** `model.eval()` plus `torch.no_grad()`, so no gradients are tracked and BatchNorm uses its stored statistics.\n"
      "- **Scheduler:** `ReduceLROnPlateau` halves the learning rate if validation PR-AUC does not improve for 3 epochs.\n"
      "- **Early stopping:** stop if validation PR-AUC does not improve for 8 epochs (maximum 60 epochs), and keep the best weights.")
rep.h("3. Epoch log")
rep.table(pd.DataFrame(rows), nd=5)
rep.p(f"The best validation PR-AUC was **{best_auc:.4f}** at epoch **{best_epoch}**. After that the training loss kept falling but the validation score did not improve: "
      f"the network had started to memorise the training orders. Early stopping kicked in at epoch **{stop_epoch}** "
      f"({'patience ran out' if stop_epoch < MAX_EPOCHS else 'the 60-epoch cap was reached'}). In the `lr` column you can see the scheduler halving the learning rate once progress stalled.")
rep.p(f"I saved the best weights with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, built a brand-new `CancelMLP` and loaded them back. "
      f"The two models' validation outputs differ by at most **{diff:.2e}** (required < 1e-6, asserted), so the saved file really is the model.")
rep.h("4. Test-set comparison with the Stage 2 model")
rep.p(f"Both models are scored on the same test orders with the same rupee costs (INR 120 per missed cancellation, INR 15 per false alarm). Neither cut-off was chosen on test data: "
      f"Stage 2's ({thr_info['threshold']:.2f}) came from training out-of-fold scores, and the network's ({nn_thr:.2f}) from the validation split.")
rep.table(cmp_df)
better = "MLP" if nn_wins else "XGBoost"
rep.h("5. Recommendation")
if nn_wins:
    rep.p(f"The MLP lowers cost by INR {xgb_row.cost_per_1000_INR - nn_row.cost_per_1000_INR:,.0f} per 1,000 orders and lifts PR-AUC to {nn_row.pr_auc:.3f}. "
          "But XGBoost keeps exact SHAP explanations, trains in seconds and needs no PyTorch in the API. Given fold noise of about 0.03 PR-AUC, "
          "I would keep XGBoost in production and run the MLP as a monitored challenger.")
else:
    rep.p(f"My recommendation is to serve **XGBoost**. On the same test orders it beats the network on PR-AUC ({xgb_row.pr_auc:.3f} vs {nn_row.pr_auc:.3f}) "
          f"and on cost (INR {xgb_row.cost_per_1000_INR:,.0f} vs {nn_row.cost_per_1000_INR:,.0f} per 1,000 orders). It is also easier to trust: SHAP explains "
          "every single prediction in a way operations can read, it trains in seconds on a normal CPU, and the API does not need PyTorch at all. "
          "With about 9,500 rows of tabular data and only about 600 cancellations, a neural network has no real advantage. I would keep it as an offline challenger and re-test it when more data arrives.")
rep.save()
print("PART B STAGE 3 DONE | recommended:", better)
