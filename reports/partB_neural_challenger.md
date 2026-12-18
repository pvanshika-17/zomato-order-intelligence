# Part B Stage 3 - Neural-network challenger (PyTorch)

Every number here comes from `PYTHONPATH=. python scripts/partB_neural.py`. The question for this stage: can a neural network beat the Stage 2 tree model at predicting cancellations, and is it worth serving?

To keep the comparison fair, the network sees exactly the same inputs as Stage 2. I reuse the fitted `build_features` and preprocessing from `models/cancel_pipeline.joblib` and convert the result to a dense float32 array. I hold out 20% of the training set as a validation set (stratified, seed 42) for early stopping and for choosing the network's cut-off. The test set is used once, for the final comparison.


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

The network is small on purpose: 35 inputs -> 64 units -> 32 units -> 1 output. Each hidden layer is Linear -> BatchNorm -> ReLU, with BatchNorm *before* the activation as the brief asks. The output layer is a plain Linear layer that produces a logit (a raw score that a sigmoid turns into a probability), so it has no BatchNorm and no ReLU. All linear layers start from He (Kaiming) initialisation, which suits ReLU networks, with zero biases.

Parameter count, worked out by hand and checked against PyTorch:

| part | parameters |
|---|---|
| Linear 35->64 | 2,304 |
| BatchNorm 64 (scale+shift) | 128 |
| Linear 64->32 | 2,080 |
| BatchNorm 32 (scale+shift) | 64 |
| Linear 32->1 | 33 |
| total by formula | 4,609 |
| sum(p.numel() for p in model.parameters()) | 4,609 |

Both totals match (asserted). A linear layer has inputs x outputs weights plus one bias per output; BatchNorm adds a scale and a shift per unit. BatchNorm's running mean and variance are stored too, but they are not trained, so they are not counted as parameters.


## 2. Training set-up

- **Loss:** `BCEWithLogitsLoss` with `pos_weight=14.277` (normal orders / cancellations), so missing a cancellation hurts about 14x more. This is the network's way of handling the imbalance.
- **Optimiser:** Adam, learning rate 0.001, small weight decay (1e-4).
- **Batches:** 256 orders each, shuffled every epoch. For each batch the loop runs the five steps in order: zero the gradients -> forward pass -> compute the loss -> backward pass -> optimiser step.
- **Evaluation:** `model.eval()` plus `torch.no_grad()`, so no gradients are tracked and BatchNorm uses its stored statistics.
- **Scheduler:** `ReduceLROnPlateau` halves the learning rate if validation PR-AUC does not improve for 3 epochs.
- **Early stopping:** stop if validation PR-AUC does not improve for 8 epochs (maximum 60 epochs), and keep the best weights.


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

The best validation PR-AUC was **0.3033** at epoch **6**. After that the training loss kept falling but the validation score did not improve: the network had started to memorise the training orders. Early stopping kicked in at epoch **14** (patience ran out). In the `lr` column you can see the scheduler halving the learning rate once progress stalled.

I saved the best weights with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, built a brand-new `CancelMLP` and loaded them back. The two models' validation outputs differ by at most **0.00e+00** (required < 1e-6, asserted), so the saved file really is the model.


## 4. Test-set comparison with the Stage 2 model

Both models are scored on the same test orders with the same rupee costs (INR 120 per missed cancellation, INR 15 per false alarm). Neither cut-off was chosen on test data: Stage 2's (0.61) came from training out-of-fold scores, and the network's (0.70) from the validation split.

| model | threshold | threshold_chosen_on | pr_auc | recall | precision | cost_per_1000_INR |
|---|---|---|---|---|---|---|
| (e) XGBoost, scale_pos_weight | 0.6100 | training OOF | 0.3066 | 0.5669 | 0.2336 | 5,242.4749 |
| PyTorch MLP | 0.7000 | validation split | 0.2526 | 0.3694 | 0.2427 | 6,101.5886 |


## 5. Recommendation

My recommendation is to serve **XGBoost**. On the same test orders it beats the network on PR-AUC (0.307 vs 0.253) and on cost (INR 5,242 vs 6,102 per 1,000 orders). It is also easier to trust: SHAP explains every single prediction in a way operations can read, it trains in seconds on a normal CPU, and the API does not need PyTorch at all. With about 9,500 rows of tabular data and only about 600 cancellations, a neural network has no real advantage. I would keep it as an offline challenger and re-test it when more data arrives.
