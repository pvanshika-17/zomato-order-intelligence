# Part B Stage 3 - Neural-network challenger (PyTorch)

Produced by `PYTHONPATH=. python scripts/partB_neural.py`. Inputs are the Stage 2 fitted `build_features` + preprocessing (taken from `models/cancel_pipeline.joblib`, full one-hot, converted to dense float32). 20% of the training set is held out as a stratified validation set (seed 42) for early stopping and threshold choice; the test set is used once for the final comparison.


## 1. Architecture

```
CancelMLP(
  (fc1): Linear(in_features=35, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
  (act): ReLU()
)
```

Input 35 -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit; no BN, no ReLU). All linear layers use He (Kaiming normal) initialisation with zero biases.

| part | parameters |
|---|---|
| Linear 35->64 | 2,304 |
| BatchNorm 64 (scale+shift) | 128 |
| Linear 64->32 | 2,080 |
| BatchNorm 32 (scale+shift) | 64 |
| Linear 32->1 | 33 |
| total by formula | 4,609 |
| sum(p.numel() for p in model.parameters()) | 4,609 |

The two counts are equal (asserted). BatchNorm running mean/variance are buffers, not trainable parameters, so they are not counted.


## 2. Training set-up

`BCEWithLogitsLoss(pos_weight=14.277)` (negatives/positives in the training part) on the logit output; Adam (lr 1e-3, weight decay 1e-4); mini-batches of 256 with shuffling; each batch runs zero_grad -> forward -> loss -> backward -> step; evaluation inside `torch.no_grad()` with `model.eval()`. Scheduler: `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC. Early stopping: patience 8, cap 60 epochs.


## 3. Epoch log

| epoch | train_loss | val_loss | val_pr_auc | lr | note |
|---|---|---|---|---|---|
| 1 | 1.27384 | 1.14362 | 0.19982 | 0.00100 | best (saved) |
| 2 | 1.14360 | 1.08018 | 0.26005 | 0.00100 | best (saved) |
| 3 | 1.08370 | 1.05994 | 0.28141 | 0.00100 | best (saved) |
| 4 | 1.05264 | 1.04850 | 0.29357 | 0.00100 | best (saved) |
| 5 | 1.02186 | 1.05104 | 0.29631 | 0.00100 | best (saved) |
| 6 | 0.99579 | 1.04112 | 0.30334 | 0.00100 | best (saved) |
| 7 | 0.97638 | 1.04207 | 0.29728 | 0.00100 | no improvement 1/8 |
| 8 | 0.95097 | 1.05045 | 0.29372 | 0.00100 | no improvement 2/8 |
| 9 | 0.93406 | 1.05604 | 0.29032 | 0.00100 | no improvement 3/8 |
| 10 | 0.92334 | 1.06244 | 0.28785 | 0.00100 | no improvement 4/8 |
| 11 | 0.90504 | 1.05809 | 0.28707 | 0.00050 | no improvement 5/8 |
| 12 | 0.89406 | 1.07111 | 0.28225 | 0.00050 | no improvement 6/8 |
| 13 | 0.88447 | 1.06950 | 0.28596 | 0.00050 | no improvement 7/8 |
| 14 | 0.87773 | 1.08137 | 0.28099 | 0.00050 | no improvement 8/8 -> EARLY STOP |

Best validation PR-AUC **0.3033** at epoch **6**; early stopping triggered at epoch **14** (patience exhausted). The `lr` column shows each halving by the scheduler.

Checkpoint: `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, reloaded into a freshly constructed `CancelMLP`; maximum absolute difference of validation logits = **0.00e+00** (< 1e-6, asserted).


## 4. Test-set comparison with the Stage 2 model

Same test orders, same cost rule (INR 120 per missed cancellation, INR 15 per false flag). Each threshold is chosen without the test set: Stage 2 on training out-of-fold predictions (0.61), the MLP on the validation split (0.70).

| model | threshold | threshold_chosen_on | pr_auc | recall | precision | cost_per_1000_INR |
|---|---|---|---|---|---|---|
| (e) XGBoost, scale_pos_weight | 0.6100 | training OOF | 0.3066 | 0.5669 | 0.2336 | 5,242.4749 |
| PyTorch MLP | 0.7000 | validation split | 0.2526 | 0.3694 | 0.2427 | 6,101.5886 |


## 5. Recommendation

Serve the XGBoost model. On the same test orders it matches or beats the MLP on PR-AUC (0.307 vs 0.253) and on operating cost (INR 5,242 vs 6,102 per 1,000 orders). It also gives exact, additive SHAP explanations that the operations team can read, trains in seconds on a CPU and needs no PyTorch runtime in the API. With only about 9,500 tabular training rows and about 600 positives, a neural network has no structural advantage here; keep the MLP as an offline challenger.
