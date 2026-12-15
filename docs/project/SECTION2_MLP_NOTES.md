# Section 2 — Role A: PyTorch MLP (work log)

> Author: Daniele Di Croce. Branch: `section2-mlp`. Files: `src/models.py`, `notebooks/02a_mlp.ipynb`,
> `results/section2/mlp.csv`, `results/section2/mlp_grid.csv`, `results/models/mlp_<app>.*`.
> This file documents what the MLP does and the design choices, so the group can review it and Sections 3–4
> can build on it. Updated as the work goes on.

## Status

| Step                                                                                         | State                         |
| -------------------------------------------------------------------------------------------- | ----------------------------- |
| `MLP` (1 logit, activation as a hyperparameter), `train_mlp`, `predict`, `save_mlp`, `TwoLogits` | done (2026-12-11)          |
| Notebook 2.0, 2.2–2.3 for the 36 features: first search (small networks, 10 apps)            | done (2026-12-11)             |
| Larger networks on YOUTUBE: stage A (12 networks × 3 learning rates), stages B–E, seeds, final model | done (2026-12-13)     |
| Shared split (scikit-learn 1.7.2): rows of the old split removed, the 9 apps and one row of stage A recomputed, the cell of the 9 apps added back to the notebook | done (2026-12-15) |
| `results/section2/mlp_grid.csv` (cache, 90 configurations for the 36 features, all on the shared split) | done                |
| `results/section2/mlp.csv` (10 apps), `results/models/mlp_youtube.*`                         | done                          |
| Results and comments in this file and in the notebook                                        | done                          |

**For Sections 3–4:** `results/models/mlp_youtube.*` is the new model (2026-12-13): 36 inputs, (1024, 512, 256) with
`tanh`, 694k parameters, one logit; CV F1 0.857, test F1 0.861. It replaces the (128, 64, 32) model of 2026-12-11. In
ART it is used through `TwoLogits` (see "Using and retraining the model"). A copy of the old model (64 features, 2
logits) would be refused by `load_mlp` with a clear error. The rerun of 2026-12-15 did not replace this model (see
"Final model and test set").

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
- **Scaler of the saved model: fitted on the training rows only.** As `SECTION2_RULES.md` says ("do the same split
  (`group_sample` on the whole `X_train`) for the final model"), the saved scaler is fitted on the 90% used for
  training, not on the 10% early-stopping set, so the model is used with exactly the scaler it was trained with and
  the protocol is the same as inside the CV folds. With `clip=True` the outputs stay in [0, 1]. (The rules used to
  say "fitted on the whole `X_train`" in the handover paragraph; that sentence was corrected on 2026-12-12.)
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

| `hidden`                 | parameters |
| ------------------------ | ---------- |
| (64,)                    | 2,433      |
| (64, 32)                 | 4,481      |
| (128, 64)                | 13,057     |
| (128, 64, 32)            | 15,105     |
| (256, 128)               | 42,497     |
| (256, 256, 128, 64)      | 116,481    |
| (512, 256, 128)          | 183,297    |
| (512, 512, 256, 128)     | 445,953    |
| (1024, 512, 256)         | 694,273    |
| (1024, 1024, 512, 256)   | 1,743,873  |
| (2048, 1024, 512)        | 2,699,265  |
| (4096, 2048, 1024)       | 10,641,409 |

- **Why these networks.** One to four hidden layers, a first layer wider than the input, then narrower ones, so the
  network compresses the features towards the logit. The first search stopped at (256, 128): the training and
  validation F1 were close and low (0.834 and 0.826 for (128, 64, 32) on the shared split), i.e. the networks were underfitting, and the tree and the random
  forest reached 0.87–0.89 on YOUTUBE. So the networks were made larger, doubling the width each time, until the F1
  stopped growing. The gap between training and validation F1 tells if a network overfits.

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
  thousands of configurations, so each stage starts from the configuration kept by the previous one:
  - **A**, layers and neurons × learning rate: 12 networks × `lr ∈ {1e-4, 3e-4, 1e-3}`, with `tanh`, batch 256,
    Adam, `balanced`. The network and the learning rate are searched together because a larger network wants a
    smaller learning rate; fixing the lr would penalize the large networks;
  - **B**, batch size × learning rate: `batch_size ∈ {256, 512, 2048}` × the lr kept in A and its two neighbours on
    the logarithmic grid (they act together: a bigger batch takes fewer, more precise steps and usually wants a
    larger lr); the validation curve on the lr is the row of the best batch;
  - **C**, activation: `tanh` against `relu`;
  - **D**, class weights: `None` against `balanced`;
  - **E**, optimizer: Adam against SGD with momentum 0.9, with SGD's own learning rates (1e-2, 1e-1).
  The number of epochs is not searched: early stopping chooses it (Lecture 08, the epochs are a hyperparameter of the
  algorithm). Learning rates are on a logarithmic scale, a factor ~3 between neighbours.
- **The network kept in stage A is a choice, explained in the notebook**, not the maximum: (1024, 512, 256) with
  `lr=3e-4`. Beyond ~700k parameters each doubling of the network adds a few thousandths of F1, about the variation
  between the folds, while the training time per fold grows from 56 s to 146 s, 213 s and 562 s. The largest network has the highest F1
  (0.864 against 0.856) with 15 times the parameters and 10 times the training time, and the attacks of Sections 3–4
  are run many times on this model. Stages B–E keep the highest validation F1.
- **The other 9 apps** use the configuration of the first search (2026-12-11), (128, 64, 32), `tanh`, batch 256 and
  Adam tuned on YOUTUBE, with `lr ∈ {1e-3, 3e-3}` × `class_weight ∈ {None, balanced}` per app (4 configurations, the
  best one kept). The configuration is written explicitly in the notebook (cell after "The 10 apps"), so these rows
  can be computed again from an empty cache; they were recomputed on the shared split on 2026-12-15. They are not
  searched again with the larger networks: their detectors are not attacked in Sections 3–4.
- **Random initialization.** The loss of a network with hidden layers is not convex (Lecture 12). The final YOUTUBE
  configuration is cross-validated again with seeds 0 and 1, to measure how much the F1 depends on the initial
  weights. These runs measure, they don't choose: the final model keeps `SEED = 42`.
- Every CV result is appended to `results/section2/mlp_grid.csv` (see "Cache" below); the row of each app goes to
  `results/section2/mlp.csv` via `save_cv_result`, the format shared with the other classifiers. For YOUTUBE it is the
  end of stage E (`best_yt`), which is also the configuration of the final model.

### Hyperparameters searched

| Hyperparameter                  | Values tried                                                    | Searched on            |
| ------------------------------- | --------------------------------------------------------------- | ---------------------- |
| `hidden` (layers and neurons)   | the 12 networks of the table in "Architecture"                  | YOUTUBE                |
| `lr` (learning rate)            | Adam: 1e-4, 3e-4, 1e-3 (A, B); SGD: 1e-2, 1e-1; 1e-3, 3e-3 for the other 9 apps | YOUTUBE; every app |
| `batch_size`                    | 256, 512, 2048                                                  | YOUTUBE                |
| `activation`                    | tanh, relu                                                      | YOUTUBE                |
| `class_weight`                  | None, balanced                                                  | YOUTUBE; every app in the first search |
| `optimizer`                     | adam, sgd (momentum 0.9)                                        | YOUTUBE                |

Fixed: `max_epochs=100`, `patience=5` (the epochs are chosen by early stopping). `seed=42`, plus 0 and 1 only to
measure the effect of the initialization.

### Configurations used by the notebook (5-fold CV each)

| Where                              | Configurations                                                 | Count     |
| ---------------------------------- | -------------------------------------------------------------- | --------- |
| YOUTUBE, stage A                   | 12 networks × 3 learning rates                                 | 36        |
| YOUTUBE, stage B                   | 3 batch sizes × 3 learning rates, 3 of them from stage A       | 6 new     |
| YOUTUBE, stages C, D, E            | `relu`; `class_weight=None`; SGD with 2 learning rates         | 4 new     |
| YOUTUBE, seeds 0 and 1             | the final configuration                                        | 2         |
| each of the other 9 apps           | 2 learning rates × 2 class weights (first search)              | 4 × 9     |

The cache has 90 rows, all on the shared split: the 48 configurations of YOUTUBE and the 36 of the other apps above,
plus 6 trials of (4096, 2048, 1024) with `lr=3e-5` and at batch 512 and 2048 that the notebook does not use (the best,
batch 512 with `lr=1e-4`, 0.865). The rows of the first search on YOUTUBE (2026-12-11) were removed on 2026-12-15:
they had been computed on another train/test split (see "Cache and when the CV must be redone").

## Results

Run of 2026-12-13 for YOUTUBE; the other 9 apps and the (128, 64, 32) row of stage A with `lr=1e-3` recomputed on
2026-12-15 on the shared split. 36 features. All numbers are the CV F1 of class 1 (mean ± std over the 5 folds) unless written
otherwise. Plots in `results/plots/` (not in git; they are also in the notebook outputs).

### Stage A: network × learning rate (`mlp_youtube_heatmap_architecture_lr.png`)

`tanh`, batch 256, Adam, `balanced`. Time per fold of the best lr of each network.

| `hidden`                 | parameters | lr 1e-4 | lr 3e-4 | lr 1e-3 | training F1 (best lr) | time per fold |
| ------------------------ | ---------- | ------- | ------- | ------- | --------------------- | ------------- |
| (64,)                    | 2k         | 0.705   | 0.743   | **0.779** | 0.781               | 76 s          |
| (64, 32)                 | 4k         | 0.738   | 0.782   | **0.812** | 0.816               | 82 s          |
| (128, 64)                | 13k        | 0.760   | 0.806   | **0.823** | 0.830               | 70 s          |
| (128, 64, 32)            | 15k        | 0.763   | 0.804   | **0.826** | 0.834               | 57 s          |
| (256, 128)               | 42k        | 0.787   | 0.818   | **0.827** | 0.835               | 56 s          |
| (256, 256, 128, 64)      | 116k       | 0.821   | **0.849** | 0.844 | 0.863                 | 101 s         |
| (512, 256, 128)          | 183k       | 0.830   | **0.848** | 0.844 | 0.863                 | 76 s          |
| (512, 512, 256, 128)     | 446k       | 0.846   | **0.852** | 0.843 | 0.868                 | 58 s          |
| **(1024, 512, 256)**     | 694k       | 0.854   | **0.856** | 0.850 | 0.876                 | 56 s          |
| (1024, 1024, 512, 256)   | 1.7M       | **0.857** | 0.856 | 0.834   | 0.877                 | 146 s         |
| (2048, 1024, 512)        | 2.7M       | **0.861** | 0.859 | 0.838   | 0.881                 | 213 s         |
| (4096, 2048, 1024)       | 10.6M      | **0.864** | 0.858 | 0.823   | 0.890                 | 562 s         |

- **Capacity.** The small networks of the first search were underfitting: training and validation F1 close and low
  (0.834 and 0.826 for (128, 64, 32)). The F1 grows with the size up to ~700k parameters (0.856), then almost stops:
  +0.001, +0.004, +0.004 for the next three networks, which take 146, 213 and 562 s per fold against 56 s.
- **The best lr falls as the network grows:** 1e-3 up to ~40k parameters, 3e-4 for the middle networks, 1e-4 from
  1.7M on. With `lr=1e-3` the largest networks lose up to 0.04 (0.823 for (4096, 2048, 1024)).
- **Kept: (1024, 512, 256) with `lr=3e-4`**, for the reasons in "Validation protocol". The training F1 stays within
  ~0.02–0.025 of the validation F1 even for the largest network: no network overfits much, they saturate.

### Stage B: batch size × learning rate (`mlp_youtube_heatmap_lr_batch.png`, `mlp_youtube_validation_curve_lr.png`)

(1024, 512, 256), `tanh`, Adam, `balanced`.

| batch \ `lr` | 1e-4       | 3e-4       | 1e-3       |
| ------------ | ---------- | ---------- | ---------- |
| 256          | 0.854      | 0.856      | 0.850      |
| 512          | 0.844      | **0.857**  | 0.854      |
| 2048         | 0.797      | 0.850      | 0.857      |

- Diagonal pattern: a larger batch takes fewer steps per epoch and wants a larger learning rate.
- Batch 512 with `lr=3e-4` (0.8570), batch 2048 with `lr=1e-3` (0.8566) and batch 256 with `lr=3e-4` (0.8560) are a
  tie within the std over the folds (~0.005). Batch 512 is kept by the "highest F1" rule; batch 2048 with `lr=1e-3`
  would be an equivalent choice and trains 2.4× faster (35 s against 82 s per fold).
- The configuration kept is inside the grid: with batch 512 the F1 falls on both sides of `lr=3e-4` (0.844 with
  1e-4, 0.854 with 1e-3), so it is a real maximum, not a limit of the grid. Only for batch 2048 the best lr is on the
  edge (1e-3) and a larger one (3e-3) might gain a little; it would be a few thousandths at most, within the noise of
  the folds and of the seeds, so it would not change the choice.
- With a small step and a large batch the training does not converge in 100 epochs: batch 2048 with `lr=1e-4` stops
  with best epoch 99 on average, F1 0.797 and training F1 0.799. Validation curve (batch 512): with `1e-4` the best
  epoch is 97 on average (too slow, 0.844), with `1e-3` it is 29 (0.854, slightly lower).

### Stages C, D and E: activation, class weights, optimizer

| Configuration (on the best of B: batch 512, `lr=3e-4`) | CV F1               | training F1 | best epoch |
| ------------------------------------------------------ | ------------------- | ----------- | ---------- |
| Adam, `tanh`, `balanced`                               | **0.8570 ± 0.0047** | 0.877       | 53     |
| Adam, `relu`, `balanced`                               | 0.8504 ± 0.0042     | 0.868       | 50     |
| Adam, `tanh`, no class weights                         | 0.8567 ± 0.0051     | 0.879       | 56     |
| SGD momentum, `lr=1e-1`, `tanh`, `balanced`            | 0.8255 ± 0.0055     | 0.832       | 37     |
| SGD momentum, `lr=1e-2`, `tanh`, `balanced`            | 0.7983 ± 0.0095     | 0.801       | 70     |

- `tanh` beats `relu` by 0.007.
- `balanced` and `None` are a tie on YOUTUBE (+0.0003): the app is 34% of the flows, so the classes are not very
  imbalanced. `balanced` is kept by the "highest F1" rule; it makes the positives weigh about 2× in the loss
  (`pos_weight` = 267k / 136k), so the errors move towards false positives (see the test).
- SGD with momentum stays 0.03–0.06 below Adam.

**Final configuration on YOUTUBE:** (1024, 512, 256), `tanh`, `lr=3e-4`, batch 512, Adam, `class_weight="balanced"`,
CV F1 **0.857 ± 0.005** ((128, 64, 32) in stage A: 0.826 ± 0.005).

### The 10 apps (`mlp.csv`, `mlp_validation_f1_per_app.png`)

YOUTUBE from the search above; the other apps with the configuration of the first search, (128, 64, 32), `tanh`,
batch 256 and Adam, `lr ∈ {1e-3, 3e-3}` × class weights per app (recomputed on 2026-12-15, shared split). Comparison with the other classifiers of Section 2 (CV F1 from
`decision_tree.csv` and `random_forest.csv`, same features and folds).

| App            | class 1 | network         | best `lr` | best `class_weight` | MLP               | `balanced` − None | Decision tree | Random forest |
| -------------- | ------- | --------------- | --------- | ------------------- | ----------------- | ----------------- | ------------- | ------------- |
| YOUTUBE        | 33.8%   | (1024, 512, 256) | 3e-4     | balanced            | 0.857 ± 0.005     | +0.000            | 0.871         | 0.887         |
| AMAZON         | 17.2%   | (128, 64, 32)   | 1e-3      | None                | 0.814 ± 0.005     | −0.033            | 0.855         | 0.867         |
| MICROSOFT      | 10.8%   | (128, 64, 32)   | 1e-3      | None                | 0.609 ± 0.015     | −0.091            | 0.747         | 0.733         |
| GMAIL          | 8.0%    | (128, 64, 32)   | 1e-3      | None                | 0.586 ± 0.009     | −0.122            | 0.677         | 0.673         |
| WINDOWS_UPDATE | 6.8%    | (128, 64, 32)   | 1e-3      | None                | 0.818 ± 0.017     | −0.127            | 0.901         | 0.899         |
| SKYPE          | 6.0%    | (128, 64, 32)   | 1e-3      | None                | 0.530 ± 0.020     | −0.168            | 0.678         | 0.658         |
| FACEBOOK       | 5.8%    | (128, 64, 32)   | 1e-3      | None                | 0.864 ± 0.004     | −0.218            | 0.920         | 0.919         |
| DROPBOX        | 5.0%    | (128, 64, 32)   | 1e-3      | None                | 0.848 ± 0.021     | −0.194            | 0.880         | 0.888         |
| TWITTER        | 3.6%    | (128, 64, 32)   | 1e-3      | None                | 0.282 ± 0.020     | −0.097            | 0.534         | 0.426         |
| CLOUDFLARE     | 2.9%    | (128, 64, 32)   | 1e-3      | None                | 0.628 ± 0.034     | −0.198            | 0.765         | 0.757         |

- `lr=1e-3` is the best for all the 9 other apps; on FACEBOOK and TWITTER `3e-3` is within 0.002.
- `balanced` never helps: a tie on YOUTUBE, the most frequent app. On the rarer apps `pos_weight` is large (≈ 19 at
  5% of positives): the network pushes many negatives above the 0.5 threshold, recall goes up, precision falls more,
  and F1 drops by 0.03–0.22.
- The MLP is below the decision tree and the random forest on every app: by 0.01–0.03 on YOUTUBE, by 0.03–0.06 on
  FACEBOOK, DROPBOX and AMAZON, by 0.08–0.09 on WINDOWS_UPDATE and GMAIL, by 0.12–0.15 on MICROSOFT, SKYPE and
  CLOUDFLARE, by 0.14–0.25 on TWITTER. The order of difficulty of the apps is about the same for the three models.

### Why the MLP is below the trees

On YOUTUBE the MLP reaches 0.857, against 0.871 for the decision tree and 0.887 for the random forest, and even the
largest network tried (10.6M parameters) stays at 0.864. Capacity explains part of the old gap: the small networks of
the first search underfitted (0.826), and the larger ones brought the gap to the tree from ~0.04 to ~0.015. Beyond
~700k parameters the gain stops, and the training F1 of the MLP (0.877) is still far from the tree's 0.947 on the
training folds (`02b_tree.ipynb`): the network does not even fit the training data as well as the tree. Our
explanation for the remaining gap (an interpretation, not tested with a separate experiment):

- **Specific values.** The EDA found that much of the information is in specific values of a few features: the
  initial TCP windows (`Init_Win_bytes_*`, signatures of the server or proxy), the maximum packet sizes (fixed-size
  protocol messages), the destination port. These are also the most important features of the tree
  (`02b_tree.ipynb`, feature importances). A tree isolates one value with two splits (`x > a` and `x ≤ b`); the MLP
  computes smooth functions of weighted sums of all the features, and needs several neurons to build a narrow
  "bump" around one value of one feature.
- **Scaling.** A tree only compares a feature with thresholds, so its splits do not change with a monotone
  transformation like log1p + Min-Max. The MLP sees the scaled values: log1p compresses the large values, so two
  different window sizes or packet sizes that the tree separates easily end up very close in [0, 1], and the network
  needs large weights to tell them apart.
- **Many small regions.** The best YOUTUBE tree has ~13k leaves, i.e. it splits the feature space into many small
  regions with their own label. The MLP describes a smoother decision boundary; more neurons make it less smooth, which
  is the part of the gap that the larger networks closed.

### Random initialization

The final YOUTUBE configuration with three seeds:

| Seed | CV F1             | training F1 | Best epoch (mean) |
| ---- | ----------------- | ----------- | ----------------- |
| 42   | 0.8570 ± 0.0047   | 0.877       | 53                |
| 0    | 0.8599 ± 0.0036   | 0.883       | 61                |
| 1    | 0.8584 ± 0.0055   | 0.877       | 54                |

Over the seeds: 0.8584 ± 0.0012, smaller than the std over the folds (0.0047). Differences of a few thousandths
between configurations (the ties of stages B and D, the networks above (1024, 512, 256)) are within the noise of the
folds and of the initialization.

### Final model and test set (informational)

Trained on the 90% `group_sample` of the whole training set with the final configuration: stopped at epoch 50, best
epoch 45, 52 s (`mlp_youtube_training_curve_final.png`). The two losses are close for the first ~15 epochs; after ~30 epochs the
early-stopping loss is almost flat while the training loss keeps going down: the beginning of overfitting, stopped by
early stopping at epoch 45, before the gap grows. The F1 agree: 0.877 on the training folds, 0.857 in validation. Saved in `results/models/mlp_youtube.*`.

| Metric     | Test set |
| ---------- | -------- |
| accuracy   | 0.898    |
| precision  | 0.796    |
| recall     | 0.939    |
| F1         | 0.861    |
| AUC-ROC    | 0.972    |
| PR-AUC     | 0.948    |

Test F1 is in line with the CV F1 (0.857). Recall is much higher than precision: the effect of `balanced`, which
moves the errors towards false positives. The (128, 64, 32) model of 2026-12-11 had test F1 0.834.

These are the numbers of the saved model, the one used in Sections 3–4. The notebook outputs of 2026-12-15 show a
new training of 2.3 with the same configuration, split and seed: best epoch 54 (59 epochs, 41 s), test F1 0.863
(precision 0.806, recall 0.929, AUC-ROC 0.972). Training on the GPU is reproducible on the same machine, but not
across machines: another GPU (or other versions of PyTorch and CUDA) adds the numbers in a different order, so the
two runs stop at different epochs; 0.002 of test F1 is as small as the effect of the seed. That model was not committed: `results/models/` was restored to the 2026-12-13
model, so Section 4 (whose baseline is this model) stays consistent.

### Previous run (64 features, 2 logits, 2026-11-16) — superseded

Kept only as history; none of these numbers is valid for the current features. Grid on YOUTUBE: `hidden` {(64, 32),
(128, 64)} × `lr` {1e-4, 3e-4, 1e-3, 3e-3} × `class_weight`, then the 10 apps (47 configurations). Best on YOUTUBE:
(128, 64), `lr=3e-3`, unweighted, CV F1 0.818 ± 0.007, test F1 0.815.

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
loading the data, 2.2 only reads the cache, 2.3 takes a `group_sample` of the whole training set and trains the final
model. 2.3 overwrites `results/models/mlp_youtube.*`. The seed is fixed: on the same machine the model comes out
identical, on another machine (another GPU, or other versions of PyTorch and CUDA) it differs slightly and the best
epoch can change. After a rerun, `git restore results/models/` keeps the committed model, unless the group decides to replace it (Section 4 would then be rerun). To do another app change `APP` in 2.0 (files take the app name, `mlp_<app>`). Do not save
the notebook from VS Code over a version executed from the terminal.

The outputs saved in the notebook come from the run of 2026-12-15 (RTX 5070): stage A trains only (128, 64, 32) with
`lr=1e-3` (9 min with the fold data), stages B–E and the seeds are read from the cache ("0 min"), the 9 apps take
104 min, then the final model is trained again (see "Final model and test set"). The times of the full search are in
"Training time" below and in the comments at the end of 2.2.

### Cache and when the CV must be redone

`run_config(app, params, folds)` looks in `results/section2/mlp_grid.csv` for a row with the same `app`, the same
`params` (JSON string) and the same **feature fingerprint** (a hash of the list of the features); if found it returns
it **without training**, otherwise it runs the 5-fold CV and appends the row. Thanks to the fingerprint, if the
feature set changes again the old rows are simply ignored and the search is redone. The file is committed, so the
group gets the results with a `git pull` and nobody needs a GPU.

- **To force a retraining**, delete the corresponding row(s) from `mlp_grid.csv`, or the whole file.
- The CV **must** be redone when the old numbers are no longer comparable: a change in the preprocessing (handled
  automatically for the feature list, not for `LogMinMaxScaler`), in the train/test split, the folds or `SEED`, or in
  the training procedure itself (loss, output form, patience).
- **The split depends on the scikit-learn version.** From version 1.8 `StratifiedGroupKFold` gives another split
  (only ~20% of the test flows in common), so `requirements.txt` pins 1.7.2 and `load_train_test` raises an error if
  the sizes are not 403,758 / 101,091. The fingerprint does not see a change of split: on 2026-12-15 the 63 rows
  computed with scikit-learn 1.9 (first search on YOUTUBE, the 9 apps) were removed by hand and recomputed.
- It must **not** be redone to retrain the final model, to use it with ART, or to change plots and text.

## Training time

### Measured time (RTX 3050 Laptop, 4 GB)

Sum of the trainings of each part, from the `fit_time_s` of `mlp_grid.csv` (5 folds per configuration). The fold data
(split and scaling of the 5 folds) take another ~10–15 min once per session, on one CPU core.

| Part                                                        | Configurations | Time        |
| ----------------------------------------------------------- | -------------- | ----------- |
| Stage A, 12 networks × 3 learning rates                     | 36             | ~5 h 35 min |
| of which (4096, 2048, 1024)                                 | 3              | ~1 h 35 min |
| of which (2048, 1024, 512)                                  | 3              | ~35 min     |
| Stages B–E, seeds, on (1024, 512, 256)                      | 12             | ~1 h 15 min |
| Final model and test                                        | —              | ~1 min      |
| The other 9 apps (2026-12-15, RTX 5070)                     | 36             | ~1 h 45 min |

The notebook run of 2026-12-13 found stage A in the cache and trained only stages B–E and the seeds (about 1 h 25 min
with the fold data). The run of 2026-12-15 (RTX 5070) trained one row of stage A, the 9 apps and the final model:
about 1 h 55 min. With the whole cache in place the notebook takes a few minutes: only the final model is trained.

### Where the time goes

- **Small networks** (up to ~40k parameters): each optimizer step keeps the GPU busy for microseconds, and the time
  goes into launching the operations of each step. The time is proportional to the number of optimizer steps =
  epochs × (training rows / batch size), almost independent of the size of the network.
- **Large networks**: the GPU is busy, and the time grows with the size. Per fold, at batch 256 and the best lr of
  each network: 56 s for (1024, 512, 256), 146 s for 1.7M parameters, 213 s for 2.7M, 562 s for 10.6M.
- **Learning rate**: a smaller lr needs more epochs (for (1024, 512, 256) at batch 256: 85 epochs with `lr=1e-4`,
  39 with `3e-4`, 27 with `1e-3`), so the large networks, whose best lr is the smallest, pay twice.
- **Batch size**: a larger batch makes each epoch cheaper but needs a larger lr; batch 2048 with `lr=1e-3` is the
  fastest good configuration on (1024, 512, 256) (35 s per fold, CV F1 0.8566).

**If the search has to be redone** (new features, another app): stage A without (4096, 2048, 1024) and
(2048, 1024, 512) saves ~2 h 10 min and does not change the choice; batch 2048 with `lr=1e-3` after stage B would
halve the rest, for the same F1 within the noise.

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
- 2026-12-12 — review fixes (Stefano): "Why the MLP is below the trees" (rationale required by point 2.2 of the
  project), gap ranges corrected (0.08–0.15, TWITTER 0.14–0.25), note on the cached outputs of the notebook, scaler
  sentence of `SECTION2_RULES.md` aligned with the final model.
- 2026-12-12 — notebook: section 2.1 (first detector with fixed hyperparameters, v0) removed, since the final model
  of 2.3 replaces it; 2.2 now explains why the early-stopping set is needed. Section numbers 2.2 and 2.3 are kept,
  as they match the points of the project.
- 2026-12-13 — larger networks on YOUTUBE (Stefano). The first search was underfitting (training F1 0.837, validation
  0.830). Stage A is now network × learning rate, 12 networks from 2k to 10.6M parameters × `lr ∈ {1e-4, 3e-4, 1e-3}`,
  with the heatmap; then batch × lr, activation, class weights, optimizer. The F1 grows up to ~700k parameters and
  then almost stops (0.856 → 0.864 for 15× the parameters), so (1024, 512, 256) is kept, with the reason written in
  the notebook. Final YOUTUBE model (1024, 512, 256) `tanh`, `lr=3e-4`, batch 512, Adam, `balanced`: CV F1
  0.857 ± 0.005, test F1 0.861. The other 9 apps keep the first search. Results, comments and times rewritten.
- 2026-12-15 — shared split. The rows computed with scikit-learn 1.9 (another train/test split) were removed from
  the cache (the first search on YOUTUBE and the 9 apps, 63 rows). The cell of the other 9 apps, which only read
  the cache, was added back to the notebook with the configuration written explicitly, and the notebook rerun on the
  shared split (scikit-learn 1.7.2): the 9 apps change by 0.011 on average (CLOUDFLARE −0.05, within its std of
  0.034 over the folds) and all now choose `lr=1e-3`; YOUTUBE and its choices are unchanged. The final model was
  not replaced. Notebook comments and these notes updated.
