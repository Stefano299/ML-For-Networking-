# Section 2 — Role A: PyTorch MLP (work log)

> Author: Daniele Di Croce. Branch: `section2-mlp`. Files: `src/models.py`, `notebooks/02a_mlp.ipynb`,
> `results/section2/mlp.csv`, `results/section2/mlp_grid.csv`, `results/models/mlp_<app>.*`.
> This file documents what the MLP does and the design choices, so the group can review it and Sections 3–4
> can build on it. Updated as the work goes on.

## Status

| Step                                                                                         | State                         |
| -------------------------------------------------------------------------------------------- | ----------------------------- |
| `MLP` (1 logit, activation as a hyperparameter), `train_mlp`, `predict`, `save_mlp`, `TwoLogits` | done (2026-12-11)          |
| Notebook 2.1–2.3 for the 36 features: staged search, 10 apps, seeds, final model             | done, run from an empty cache (2026-12-11) |
| `results/section2/mlp_grid.csv` (cache, 63 configurations)                                   | done                          |
| `results/section2/mlp.csv` (10 apps), `results/models/mlp_youtube.*`                         | done                          |
| Results and comments in this file and in the notebook                                        | done                          |

**For Sections 3–4:** `results/models/mlp_youtube.*` is the new model: 36 inputs, (128, 64, 32) with `tanh`, one
logit. In ART it is used through `TwoLogits` (see "Using and retraining the model"). A copy of the old model (64
features, 2 logits) would be refused by `load_mlp` with a clear error.

## Open points for the group

None at the moment. The previous open point (2 logits + `CrossEntropyLoss` vs 1 logit + `BCEWithLogitsLoss`) is
closed: Lecture 12 prescribes one logit and the binary cross-entropy for binary classification, as
`SECTION2_RULES.md` does, so the MLP now uses that form (see "Design").

## Decisions the group should know

Already taken and motivated, no answer needed; listed here because they touch the shared rules or Sections 3–4.

- **Group's app: free choice, currently YOUTUBE.** We derived YOUTUBE from the PDF rule (group number modulo 10,
  counting AD = 30, so app 0 of the list). On 2026-11-24 the professor said the choice of the app is free (see
  `tutor_clarifications_2026-11-24.md`), so it can still be changed. Changing it means rerunning the notebook with
  another `APP`: the search on the new app and the final model.
- **One logit, wrapped for ART.** The model returns one logit, as in Lecture 12. ART's `PyTorchClassifier` expects
  one column per class: with one column its `predict()` returns shape `(n, 1)` and the untargeted attacks take the
  class as the argmax over the columns, which is always 0. `TwoLogits(model)` returns the columns `(0, z)`: their
  softmax is `(1 − σ(z), σ(z))`, the same model with the same input gradients. Checked: FGSM and PGD through ART
  lower the recall of class 1 as expected.
- **Scaler of the saved model: fitted on the training rows only.** `SECTION2_RULES.md` says in one place "the
  `LogMinMaxScaler` fitted on the whole `X_train`" and in another "do the same split (`group_sample` on the whole
  `X_train`) for the final model". We follow the second: the saved scaler is fitted on the 90% used for training,
  not on the 10% early-stopping set, so the model is used with exactly the scaler it was trained with and the
  protocol is the same as inside the CV folds. With `clip=True` the outputs stay in [0, 1] in both cases.
- **The saved model is in git.** `.gitignore` has the exception `!results/models/mlp_*`, so
  `results/models/mlp_youtube.{pt,json}`, `mlp_youtube_scaler.joblib` and `mlp_youtube_params.json` are committed
  and Sections 3–4 get them with a `git pull`.

## How it works (overview)

The detector is a small neural network (a multilayer perceptron, Lecture 12) that reads the 36 flow features (after
the Section 1 preprocessing and scaling) and outputs one score, the logit of "the app". Its sigmoid is the
probability of the app; above 0.5 the flow is predicted as the app.

Training is the usual ERM: we look for the weights that minimize the average binary cross-entropy on the training
flows with mini-batch gradient descent, the gradients computed by backpropagation. To decide when to stop we watch the
loss on a small held-out part of the training data (early stopping): training stops when that loss stops improving,
and we keep the weights of the best epoch. The hyperparameters of the model (layers, neurons, activation) and of
gradient descent (learning rate, batch size, optimizer), plus the class weights, are chosen with the shared 5-fold
cross-validation of `SECTION2_RULES.md`, with F1 of class 1 as the metric.

The trained model is saved together with its scaler, so Sections 3–4 can reload it, feed it new flows scaled in the
same way, and wrap it in ART.

## Design (`src/models.py`)

### Architecture (class `MLP`)

```
input (36 features in [0, 1]) → [Linear → activation] × number of hidden layers → Linear(·, 1) → 1 logit
```

- **Input**: the 36 features of `load_train_test()`: the 67 of Section 1 minus the 3 copies (`REDUNDANT_FEATURES`)
  and the 28 features with $|r| \ge 0.9$ with a more informative one (`CORRELATED_FEATURES`, chosen in the EDA on the
  training set). Scaled by `LogMinMaxScaler` (log1p + Min-Max, fitted on the training part only).
- **Hidden layers** `hidden` (number of layers and neurons per layer) and **`activation`** (`relu` or `tanh`) are
  the hyperparameters of the model listed in Lecture 12. Each `Linear` is $\mathbf{w}^T\mathbf{x} + b$ for every
  neuron, as the logistic regression of Lab 5; the activation between layers makes the model non-linear. Without it,
  stacked linear layers would still be a linear map (Lecture 12), and with the 36 features the best single feature
  separates YOUTUBE only with AUC ≈ 0.64, so a non-linear model is needed.
- **Output: one raw logit, no sigmoid in `forward()`.** This is the binary row of Lecture 12's table (one logit,
  sigmoid, binary cross-entropy): `nn.BCEWithLogitsLoss` applies the (numerically stable) sigmoid itself, and the
  lecture warns not to apply it before the loss. ART computes input gradients from the logits
  (`CODING_STYLE_GUIDE.md`: "output raw logits").
- **Trainable parameters** (weights + biases, counted as in Lecture 12) for the networks of the search:

| `hidden`       | parameters |
| -------------- | ---------- |
| (64,)          | 2,433      |
| (64, 32)       | 4,481      |
| (128, 64)      | 13,057     |
| (128, 64, 32)  | 15,105     |
| (256, 128)     | 42,497     |

- **Why these networks.** One, two and three hidden layers, a first layer about twice the input or more, then
  narrower ones, so the network compresses the features towards the logit. (256, 128) is the largest: with the
  previous features the larger network gained only +0.01 F1, but the tree and the random forest now reach 0.87–0.89 on
  YOUTUBE against the MLP's 0.82, so it is worth checking whether more capacity closes the gap. With ~290k–360k
  training flows even (256, 128) has 7–9 examples per parameter; the gap between training and validation F1 tells if it
  overfits.

### Training (`train_mlp`)

`train_mlp(X_tr, y_tr, X_es, y_es, hidden, activation, lr, batch_size, optimizer, max_epochs, patience,
class_weight, seed, device)` → `(model, history)`. Inputs are numpy arrays already scaled (the caller fits
`LogMinMaxScaler` on `X_tr`).

1. **Setup.** The seed fixes the random initial weights and the batch order (`torch.manual_seed(seed)`, default
   `SEED = 42` as the other models). The model is built with the requested `hidden` and `activation` and moved to
   the GPU if there is one (`get_device()`).
2. **Loss.** `BCEWithLogitsLoss`, with `pos_weight` for the class imbalance: `class_weight=None` → plain binary
   cross-entropy; `class_weight="balanced"` → `pos_weight` = negatives / positives. scikit-learn's "balanced" weights
   are $w_c = m / (2 m_c)$, whose ratio $w_1 / w_0 = m_0 / m_1$ is exactly this `pos_weight`, so "balanced" means the
   same thing for the MLP and for the sklearn models; only the overall scale of the loss differs, which Adam ignores.
3. **Optimizer** (`make_optimizer`): `adam` (adaptive step per weight, Lecture 09) or `sgd` (mini-batch SGD with
   momentum 0.9). The version of gradient descent is a hyperparameter in Lecture 12, so both are tried.
4. **Epochs and batches** (Lectures 09 and 12). One epoch = one pass over the training rows, shuffled, in batches of
   `batch_size` rows. For each batch: forward pass and loss, backward pass (`loss.backward()`), optimizer step. With
   ~290k training rows per fold that is ~1,140 / ~570 / ~140 updates per epoch for batch 256 / 512 / 2048.
5. **Backpropagation.** `loss.backward()` is the backward pass of Lecture 12. During the forward pass PyTorch keeps
   the intermediate results of every layer; in the backward pass it goes from the last layer to the first, computes
   each upstream gradient (the $\delta$ of the lecture) once and reuses it for all the weights of the layers below,
   adding the contributions of different paths (chain rule). This is the "compute and store, then reuse" of the
   lecture, done by PyTorch's automatic differentiation: no derivative is written by hand. During evaluation
   `torch.no_grad()` tells PyTorch not to keep the intermediate results, since no gradient is needed.
6. **Early stopping** (Lectures 08, 09, 12). At the end of every epoch the loss is computed on the early-stopping set
   `X_es`. If it improved, a copy of the weights is kept; otherwise a counter grows, and after `patience` epochs
   without improvement training stops (or at `max_epochs`). The model returned has the weights of the best epoch.
   `X_es` is a 10% `group_sample` of the training part, **never the validation fold**, otherwise the validation F1
   would be optimistic compared to the other models.
7. **One GPU synchronization per epoch.** The batch losses are summed on the GPU and read once per epoch, instead of
   once per batch: identical results, faster.
8. **Output.** `history` has the training loss and the early-stopping loss per epoch and `best_epoch`: it is the
   input of `plot_training_curve` (`src/evaluation.py`).

### Inference and persistence

- `predict_proba(model, X)` → P(class 1) = sigmoid of the logit, the `y_score` for AUC-ROC / PR-AUC.
- `predict(model, X, threshold=0.5)` → 0/1 labels; with 0.5 it is "logit ≥ 0", the same as the argmax of the two
  columns of `TwoLogits`, i.e. what ART's `PyTorchClassifier.predict()` does. Both run in batches with
  `torch.no_grad()`.
- `save_mlp(model, scaler, prefix)` writes `<prefix>.pt` (weights), `<prefix>.json` (`n_features`, `hidden`,
  `activation`, `"output": "1 logit"`) and `<prefix>_scaler.joblib`; `load_mlp(prefix)` rebuilds the same `MLP`,
  loads the weights and returns `(model, scaler)`. A file of the old 2-logit version is refused with an error.
- `TwoLogits(model)`: the wrapper for ART described in "Decisions the group should know".

Checked on synthetic data: every activation and optimizer trains, early stopping, reproducibility with the seed,
save/load round-trip with identical predictions, `softmax(TwoLogits)` equal to the sigmoid, FGSM and PGD through ART.

## Validation protocol (`02a_mlp.ipynb` 2.2)

- Same `folds` as everyone (`get_cv_folds`, grouped by `Flow.ID`, stratified on the app), manual CV loop
  (`cv_mlp`): in every fold a 10% `group_sample` of the training part is the early-stopping set, the scaler is fitted
  on the remaining 90%, the validation fold is only transformed and predicted. Metric: F1 of class 1. The std is the
  population std over the 5 folds (`ddof=0`), like `GridSearchCV`. The split and the scaling of each fold do not
  depend on the app or on the configuration, so they are computed once per fold and kept in memory (`get_fold_data`).
- **Staged search on YOUTUBE.** Lecture 12 lists the hyperparameters of a network: layers, neurons and activation
  (model); learning rate, batch size, epochs and optimizer (gradient descent). A full grid over all of them would be
  thousands of configurations, so each stage starts from the best configuration of the previous one:
  - **A**, layers and neurons × activation, with `lr=1e-3`, batch 512, Adam, no class weights;
  - **B**, learning rate × batch size, searched together because they act together (a bigger batch takes fewer,
    more precise steps and usually wants a larger lr); the validation curve on the lr is the row of the best batch;
  - **C**, class weights: the best of B with `balanced`;
  - **D**, optimizer: SGD with momentum against Adam, with SGD's own learning rates.
  The number of epochs is not searched: early stopping chooses it (Lecture 08, the epochs are a hyperparameter of the
  algorithm). Learning rates are on a logarithmic scale.
- **All 10 apps**: network, activation, batch size and optimizer from YOUTUBE; the two best learning rates of
  YOUTUBE for that configuration × `class_weight ∈ {None, balanced}`, 4 configurations per app, the best one kept. A
  full search per app would cost ~10× more for models nobody attacks.
- **Random initialization.** The loss of a network with hidden layers is not convex (Lecture 12). The final YOUTUBE
  configuration is cross-validated again with seeds 0 and 1, to measure how much the F1 depends on the initial
  weights. These runs measure, they don't choose: the final model keeps `SEED = 42`.
- The final YOUTUBE model uses the configuration written in `mlp.csv` (the best cached row of the app with
  `SEED = 42`).
- Every CV result is appended to `results/section2/mlp_grid.csv` (see "Cache" below); the best per app goes to
  `results/section2/mlp.csv` via `save_cv_result`, the format shared with the other classifiers.

### Hyperparameters searched

| Hyperparameter                  | Values tried                                         | Searched on                    |
| ------------------------------- | ---------------------------------------------------- | ------------------------------ |
| `hidden` (layers and neurons)   | (64,), (64, 32), (128, 64), (256, 128), (128, 64, 32) | YOUTUBE                        |
| `activation`                    | relu, tanh                                           | YOUTUBE                        |
| `lr` (learning rate)            | Adam: 3e-4, 1e-3, 3e-3, 1e-2; SGD: 1e-2, 1e-1        | YOUTUBE; the best 2 on all apps |
| `batch_size`                    | 256, 512, 2048                                       | YOUTUBE                        |
| `optimizer`                     | adam, sgd (momentum 0.9)                             | YOUTUBE                        |
| `class_weight`                  | None, balanced                                       | every app                      |

Fixed: `max_epochs=100`, `patience=5` (the epochs are chosen by early stopping). `seed=42`, plus 0 and 1 only to
measure the effect of the initialization.

### Configurations run (5-fold CV each)

| Where                              | Configurations                                                 | Count     |
| ---------------------------------- | -------------------------------------------------------------- | --------- |
| YOUTUBE, stage A                   | 5 networks × 2 activations                                     | 10        |
| YOUTUBE, stage B                   | 4 learning rates × 3 batch sizes, one of them from stage A     | 11        |
| YOUTUBE, stage C                   | `balanced` on the best of B                                    | 1         |
| YOUTUBE, stage D                   | SGD with 2 learning rates                                      | 2         |
| YOUTUBE, search of the 10 apps     | the combination of the 2 best lr × class weights not yet run   | 1         |
| each of the other 9 apps           | 2 learning rates × 2 class weights                             | 4 × 9     |
| YOUTUBE, seeds 0 and 1             | the final configuration                                        | 2         |
| **Total** (rows of `mlp_grid.csv`) |                                                                | **63**    |

## Results

Run of 2026-12-11, 36 features, from an empty cache. All numbers are the CV F1 of class 1 (mean ± std over the 5
folds) unless written otherwise. Plots in `results/plots/` (not in git; they are also in the notebook outputs).

### Stage A: network and activation (`mlp_youtube_heatmap_architecture.png`)

`lr=1e-3`, batch 512, Adam, no class weights.

| `hidden`       | relu   | tanh       |
| -------------- | ------ | ---------- |
| (64,)          | 0.773  | 0.752      |
| (64, 32)       | 0.787  | 0.799      |
| (128, 64)      | 0.800  | 0.811      |
| (256, 128)     | 0.812  | 0.822      |
| (128, 64, 32)  | 0.811  | **0.823**  |

- Depth and width help, from 0.773 to 0.823; `tanh` is ~0.01 better than `relu` on every network except (64,), but
  needs more epochs (65 against 48 for (128, 64, 32)).
- (128, 64, 32) and (256, 128) with `tanh` are a tie (difference 0.001, std over the folds 0.004–0.006). The smaller
  one (15k parameters against 42k) also has the higher F1 and is kept.
- Training F1 is within 0.01 of validation F1 for every network: no overfitting, and more capacity than ~15k
  parameters does not pay. The gap to the trees is not a matter of capacity.

### Stage B: learning rate × batch size (`mlp_youtube_heatmap_lr_batch.png`, `mlp_youtube_validation_curve_lr.png`)

(128, 64, 32), `tanh`, Adam, no class weights.

| `lr` \ batch | 256        | 512    | 2048       |
| ------------ | ---------- | ------ | ---------- |
| 3e-4         | 0.806      | 0.790  | 0.744      |
| 1e-3         | **0.825**  | 0.823  | 0.804      |
| 3e-3         | 0.824      | 0.822  | **0.825**  |
| 1e-2         | 0.775      | 0.792  | 0.815      |

- Diagonal pattern: a larger batch takes fewer steps per epoch and wants a larger learning rate.
- `lr=1e-3` with batch 256 and `lr=3e-3` with batch 2048 are a tie (0.82493 and 0.82490). The first is kept by the
  "highest F1" rule; the second trains 6× faster (9 s against 56 s per fold) and would be an equivalent choice.
- Validation curve (batch 256): underfitting at both ends, with training and validation F1 close. `3e-4` is too slow
  (it reaches the 100-epoch limit), `1e-2` takes too large steps and early stopping ends it after ~13 epochs. The
  optimization fails at the ends, not the generalization.

### Stages C and D: class weights and optimizer

| Configuration (on the best of B)       | CV F1             |
| -------------------------------------- | ----------------- |
| Adam, `lr=1e-3`, no class weights      | 0.8249 ± 0.0050   |
| Adam, `lr=1e-3`, `balanced`            | **0.8295 ± 0.0063** |
| SGD momentum, `lr=1e-1`, `balanced`    | 0.8134 ± 0.0054   |
| SGD momentum, `lr=1e-2`, `balanced`    | 0.8080 ± 0.0055   |

`balanced` gives +0.005 on YOUTUBE, within the std over the folds and over the seeds (below): a tie, kept because it
has the highest F1. SGD with momentum stays 0.016–0.022 below Adam.

**Best on YOUTUBE:** (128, 64, 32), `tanh`, `lr=1e-3`, batch 256, Adam, `class_weight="balanced"`, CV F1
**0.830 ± 0.006** (the previous run with 64 features: 0.818 ± 0.007).

### The 10 apps (`mlp.csv`, `mlp_validation_f1_per_app.png`)

Network, activation, batch and optimizer from YOUTUBE; `lr ∈ {1e-3, 3e-3}` × class weights per app. Comparison with
the other classifiers of Section 2 (CV F1 from `decision_tree.csv` and `random_forest.csv`, same features and folds).

| App            | class 1 | best `lr` | best `class_weight` | MLP               | `balanced` − None | Decision tree | Random forest |
| -------------- | ------- | --------- | ------------------- | ----------------- | ----------------- | ------------- | ------------- |
| YOUTUBE        | 33.8%   | 1e-3      | balanced            | 0.830 ± 0.006     | +0.005            | 0.871         | 0.887         |
| AMAZON         | 17.2%   | 1e-3      | None                | 0.812 ± 0.008     | −0.038            | 0.855         | 0.867         |
| MICROSOFT      | 10.8%   | 1e-3      | None                | 0.630 ± 0.011     | −0.091            | 0.747         | 0.733         |
| GMAIL          | 8.0%    | 3e-3      | None                | 0.585 ± 0.012     | −0.124            | 0.677         | 0.673         |
| WINDOWS_UPDATE | 6.8%    | 1e-3      | None                | 0.833 ± 0.018     | −0.136            | 0.901         | 0.899         |
| SKYPE          | 6.1%    | 1e-3      | None                | 0.525 ± 0.028     | −0.143            | 0.678         | 0.658         |
| FACEBOOK       | 5.7%    | 1e-3      | None                | 0.871 ± 0.005     | −0.237            | 0.920         | 0.919         |
| DROPBOX        | 5.0%    | 1e-3      | None                | 0.846 ± 0.004     | −0.199            | 0.880         | 0.888         |
| TWITTER        | 3.6%    | 3e-3      | None                | 0.283 ± 0.024     | −0.103            | 0.534         | 0.426         |
| CLOUDFLARE     | 2.9%    | 1e-3      | None                | 0.678 ± 0.014     | −0.227            | 0.765         | 0.757         |

- `lr=1e-3` is the best for 8 apps; `3e-3` wins on GMAIL and TWITTER by less than 0.01.
- `balanced` helps only YOUTUBE, the most frequent app. On the rarer apps `pos_weight` is large (≈ 19 at 5% of
  positives): the network pushes many negatives above the 0.5 threshold, recall goes up, precision falls more, and F1
  drops by 0.04–0.24.
- The MLP is below the decision tree and the random forest on every app: by 0.03–0.07 on the easiest apps (FACEBOOK,
  DROPBOX, WINDOWS_UPDATE, YOUTUBE, AMAZON), by 0.09–0.15 on MICROSOFT, GMAIL, SKYPE and CLOUDFLARE, by 0.25 on
  TWITTER. The order of difficulty of the apps is about the same for the three models.

### Random initialization

The final YOUTUBE configuration with three seeds:

| Seed | CV F1             | Best epoch (mean) |
| ---- | ----------------- | ----------------- |
| 42   | 0.8295 ± 0.0063   | 55                |
| 0    | 0.8324 ± 0.0051   | 54                |
| 1    | 0.8209 ± 0.0048   | 47                |

Over the seeds: 0.8276 ± 0.0049, as large as the std over the folds. Differences below ~0.01 between configurations
(the best networks of stage A, the tie of stage B, `balanced` on YOUTUBE) are within this noise.

### Final model and test set (informational)

Trained on the 90% `group_sample` of the whole training set with the hyperparameters above: stopped at epoch 50, best
epoch 45 (`mlp_youtube_training_curve_final.png`: the early-stopping loss follows the training loss and flattens after
~40 epochs). Saved in `results/models/mlp_youtube.*`.

| Metric     | Test set |
| ---------- | -------- |
| accuracy   | 0.877    |
| precision  | 0.769    |
| recall     | 0.911    |
| F1         | 0.834    |
| AUC-ROC    | 0.958    |
| PR-AUC     | 0.923    |

Test F1 is in line with the CV F1 (0.830). Recall is much higher than precision: the effect of `balanced`, which
moves the errors towards false positives. The previous model (64 features) had test F1 0.815.

### Previous run (64 features, 2 logits, 2026-11-16) — superseded

Kept only as history; none of these numbers is valid for the current features. Grid on YOUTUBE: `hidden` {(64, 32),
(128, 64)} × `lr` {1e-4, 3e-4, 1e-3, 3e-3} × `class_weight`, then the 10 apps (47 configurations). Best on YOUTUBE:
(128, 64), `lr=3e-3`, unweighted, CV F1 0.818 ± 0.007, test F1 0.815. What it taught and what the new search uses:
the learning rate mattered most (`1e-4` underfitted: too slow to converge, so it is no longer tried); the larger
network helped a little; `balanced` never improved F1 (a tie on YOUTUBE, much worse on the rare apps); training F1 was
within 0.01 of validation F1, so no regularization was needed.

## Using and retraining the model

### Load and predict (Sections 3–4)

```python
from src.models import TwoLogits, load_mlp, predict, predict_proba

model, scaler = load_mlp("results/models/mlp_youtube")   # model in eval mode, on GPU if available
X_test_scaled = scaler.transform(X_test)                  # same log1p + Min-Max as in training, 36 features
y_pred = predict(model, X_test_scaled)                    # 0/1
y_score = predict_proba(model, X_test_scaled)             # P(class 1)
```

For ART (Section 3) wrap the model with `TwoLogits`:

```python
import torch
from art.estimators.classification import PyTorchClassifier

clf = PyTorchClassifier(model=TwoLogits(model), loss=torch.nn.CrossEntropyLoss(), input_shape=(X_test.shape[1],),
                        nb_classes=2, clip_values=(0.0, 1.0),
                        device_type="gpu" if torch.cuda.is_available() else "cpu")
```

`mlp_youtube_params.json` also lists the features in the order the model expects them.

### Retrain from Python (adversarial training, poisoned training set of Section 4)

```python
import json
params = json.load(open("results/models/mlp_youtube_params.json"))
hyper = {k: params[k] for k in ["activation", "lr", "batch_size", "optimizer", "class_weight", "seed",
                                "max_epochs", "patience"]}
(X_tr, yapp_tr, _), (X_es, yapp_es, _) = group_sample(X_train, y_train, groups_train, fraction=0.1)
scaler = LogMinMaxScaler().fit(X_tr)
model, history = train_mlp(scaler.transform(X_tr), make_ovr_target(yapp_tr, APP).to_numpy(),
                           scaler.transform(X_es), make_ovr_target(yapp_es, APP).to_numpy(),
                           hidden=tuple(params["hidden"]), **hyper)
```

To train on a modified training set (poisoned flows, adversarial examples), pass that set as `X_tr` / `y_tr`
(`X_es` stays a clean `group_sample`). One training on the full training set takes about a minute on GPU. No
cross-validation is needed for this.

### Rerun the notebook

`notebooks/02a_mlp.ipynb` from the top, kernel: the project `.venv`. With the cache in place it takes a few minutes:
loading the data, 2.1 and 2.3 each take a `group_sample` of the whole training set and train one model, 2.2 only
reads the cache. 2.3 overwrites `results/models/mlp_youtube.*`. The seed is fixed, so the result is the same up to
GPU floating-point noise. To do another app change `APP` in 2.0 (files take the app name, `mlp_<app>`). Do not save
the notebook from VS Code over a version executed from the terminal.

### Cache and when the CV must be redone

`run_config(app, params, folds)` looks in `results/section2/mlp_grid.csv` for a row with the same `app`, the same
`params` (JSON string) and the same **feature fingerprint** (a hash of the list of the features); if found it returns
it **without training**, otherwise it runs the 5-fold CV and appends the row. Thanks to the fingerprint, if the
feature set changes again the old rows are simply ignored and the search is redone. The file is committed, so the
group gets the results with a `git pull` and nobody needs a GPU.

- **To force a retraining**, delete the corresponding row(s) from `mlp_grid.csv`, or the whole file.
- The CV **must** be redone when the old numbers are no longer comparable: a change in the preprocessing (handled
  automatically for the feature list, not for `LogMinMaxScaler`), in the folds or `SEED`, or in the training
  procedure itself (loss, output form, patience).
- It must **not** be redone to retrain the final model, to use it with ART, or to change plots and text.

## Training time

### Measured time of the full run

Run of 2026-12-11 from an empty cache, 63 configurations of 5-fold CV, RTX 5070: **about 3 h 25 min**. With the
cache in place the same notebook takes a few minutes (only v0 and the final model are trained).

| Part                                   | Configurations | Time      |
| -------------------------------------- | -------------- | --------- |
| Stage A (with the fold data, ~5 min)   | 10             | 30 min    |
| Stage B                                | 11             | 28 min    |
| Stages C and D                         | 3              | ~13 min   |
| The 10 apps                            | 37             | 123 min   |
| Seeds 0 and 1                          | 2              | ~10 min   |
| v0, final model, test                  | —              | ~2 min    |
| **Total**                              | **63**         | **~3 h 25 min** |

The estimate written before the run (1.5–2 h) assumed batch 512; the search chose batch 256, about twice as slow,
and the 10 apps (more than half of the time) all use it.

### Where the time goes

- **Fold data.** `get_fold_data` computes the split (`group_sample` of the training part) and the scaling once per
  fold, so the first configuration of a session pays ~5 min for the 5 folds and every configuration after it costs
  only its 5 trainings.
- **Trainings.** The data are already on the GPU (no `DataLoader`, one GPU synchronization per epoch), but the network
  is tiny: each optimizer step keeps the GPU busy for microseconds, and the time goes into launching the operations
  of each step (the GPU is at ~15%). So **the time is proportional to the number of optimizer steps** = epochs ×
  (training rows / batch size), almost independent of the size of the network.

Measured on YOUTUBE, (128, 64, 32) `tanh`, one fold (from `mlp_grid.csv`):

| Batch | Time per epoch | Best `lr` for this batch | Epochs (mean) | Time per fold | CV F1  |
| ----- | -------------- | ------------------------ | ------------- | ------------- | ------ |
| 256   | ~1.0 s         | 1e-3                     | 52 + 5        | 56 s          | 0.8249 |
| 512   | ~0.47 s        | 1e-3                     | 65 + 5        | 32 s          | 0.8230 |
| 2048  | ~0.13 s        | 3e-3                     | 68 + 5        | 9 s           | 0.8249 |

("+ 5": the epochs of patience after the best one.) A larger batch needs a few more epochs, but each epoch is much
cheaper.

### How to make it faster, and what it costs

Measured savings come from the times in `mlp_grid.csv`; the others are estimates, marked as such.

| Option | Time saved | What it costs |
| ------ | ---------- | ------------- |
| **Batch 2048 with `lr=3e-3`** after stage B (tie-break: among the configurations within ~0.001 of the best, take the fastest) | ~6× faster per training: the 10 apps from ~123 to ~20 min (estimate), the final model from ~60 to ~10 s; whole run ~1 h 25 min (estimate) | On YOUTUBE the same F1 (0.82490 vs 0.82493, without class weights). Not measured with `balanced` nor on the other apps: the results change, presumably within the noise of the seeds (±0.005). Everything after stage B must be rerun. |
| **Only `lr=1e-3` on the 9 other apps** | −48 min (measured) | 1e-3 wins on 8 apps; GMAIL and TWITTER lose < 0.01 (0.585 → 0.577, 0.283 → 0.274). |
| **No `balanced` on the 9 other apps** | −58 min (measured) | It lost on all of them by 0.04–0.24, but the table of the class weights per app (a result worth reporting) would no longer exist. |
| Both of the above | −82 min (measured): the 10 apps from 123 to ~40 min | Both costs. |
| No stage D (SGD) | −8 min | No check that Adam is the right optimizer (Lecture 12 lists it as a hyperparameter). |
| No seeds 0 and 1 | −10 min | No measure of the noise of the initialization, which is what tells that differences < 0.01 are not real. |
| Fused Adam (`fused=True`), CUDA graphs / `torch.compile`, or the 5 folds trained in parallel on the GPU | Not measured: from ~10–30% (fused Adam) up to a few × (the others), since the GPU is mostly idle | More complex code, numerically slightly different results, so the cached rows of the old code should not be mixed with new ones. |
| Not recommended: 3 folds instead of 5, lower `patience` | 3 folds ≈ −40%; patience 3 ≈ −4% | 3 folds break the shared protocol of `SECTION2_RULES.md` (no longer comparable with the tree and the random forest); a lower patience stops on noise for a 4% gain. |

**If the search has to be redone** (new features, another app): the best value for money is batch 2048 with
`lr=3e-3` after stage B and a single learning rate on the 9 other apps; the class weights per app are worth keeping,
since they are one of the results. The current results stay as they are: the search is done and
cached, and nothing has to be retrained to use the model.

## Changelog

- 2026-11-15 — `MLP` class in `src/models.py`; this file.
- 2026-11-15 — `train_mlp`, `predict`, `predict_proba`, `save_mlp`, `load_mlp`; smoke test on synthetic data.
- 2026-11-15 — `notebooks/02a_mlp.ipynb` 2.0–2.1: data, first YOUTUBE detector (v0) saved in `results/models/`.
- 2026-11-16 — `02a_mlp.ipynb` 2.2–2.3: cached cross-validation, grid and lr curve on YOUTUBE, class weights per app,
  `mlp.csv` for the 10 apps, final YOUTUBE model, informational test metrics.
- 2026-11-16 — review fixes: fold data computed once per fold, search reproducible from an empty cache, the final model
  unweighted (a tie with `balanced`), table of the class weights per app.
- 2026-11-17 — 2026-11-24 — notes and notebook text: optimizer and batch size, underfitting, tables of hyperparameters
  and configurations, the app as a free choice, lecture references.
- 2026-12-11 — new features (36, after the correlated features removed in the EDA) and Lecture 12. Model: one logit
  with `BCEWithLogitsLoss` and `pos_weight` (the binary row of Lecture 12, as in `SECTION2_RULES.md`), activation and
  optimizer as hyperparameters, `TwoLogits` for ART, one GPU synchronization per epoch, backpropagation documented.
  Notebook: staged search on YOUTUBE (network × activation, lr × batch, class weights, optimizer), the 10 apps, three
  seeds; feature fingerprint in the cache. Cache deleted, outputs cleared.
- 2026-12-11 — notebook run from an empty cache (about 3 h 25 min): 63 configurations, `mlp.csv` for the 10 apps, final
  YOUTUBE model (128, 64, 32) `tanh`, `lr=1e-3`, batch 256, Adam, `balanced`: CV F1 0.830 ± 0.006, test F1 0.834.
  Results, comments and measured time written here and in the notebook.
- 2026-12-11 — "Training time" section: measured time per part of the run, time per batch size, options to make
  the search faster and what each one costs.
