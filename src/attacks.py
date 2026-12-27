"""
Section 3: shared code for the attacks on the detector of the group's app (docs/SECTION3_PLAN.md, step 0).

Every Section 3 notebook (03a random noise, 03b ART attacks, 03c adversarial training, 03d summary, and
03_adversarial, their merge) starts with

    d = load_detector()

and uses the functions below, so that the three parts attack the same detector on the same test set, with the same
epsilon grid, the same attack settings, the same metrics and the same columns in the results files.

The perturbations are added to the SCALED features (in [0, 1], what the detector sees). epsilon is the L2 norm of
the perturbation in that space. The result is clipped to [0, 1] (clip_values of the ART classifier) and, for a
constrained attacker, to the allowed directions, so the real distance can be smaller than epsilon: attack_metrics
measures it (mean_l2).

Typical use:

    d = load_detector()
    rows = []
    for eps in EPS_GRID:
        X_adv = run_attack(d.classifier, "pgd", eps, d.X_test_s, d.y_test_bin, d.features, constraint="client")
        rows.append(result_row("3b", "detector", "pgd", "client", eps,
                               attack_metrics(d.model, d.X_test_s, X_adv, d.y_test_bin)))
    save_results(rows, "attacks.csv")
"""
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
from art.estimators.classification import PyTorchClassifier
from sklearn.metrics import f1_score, precision_score

from src.constraints import attack_mask, feasible_bounds, feature_directions
from src.data import load_train_test, make_ovr_target
from src.evaluation import SEED, compute_metrics
from src.models import MLP, TwoLogits, get_device, load_mlp, make_optimizer, pos_weight, predict, predict_proba

# The group's app. The choice of the app is free: the code must keep working if it changes
APP = "YOUTUBE"
MODELS_DIR = Path("results/models")
RESULTS_DIR = Path("results/section3")

# Test metrics of the saved detector of Section 2.3 (02a_mlp.ipynb), to check that the right model is loaded.
# Tolerance 5e-4: another GPU can change the last digits (about 50 test flows at most)
SECTION_23_TEST = {
    "YOUTUBE": {"accuracy": 0.8975, "precision": 0.7958, "recall": 0.9389, "f1": 0.8615, "auc_roc": 0.9717,
                "pr_auc": 0.9482},
}

# epsilon = L2 norm of the perturbation of the scaled flow. Logarithmic grid (factor ~2-2.5); 0 = clean test set.
# The diagonal of [0, 1]^36 is 6, so 3 is already a very large change
EPS_GRID = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]
NOISE_DRAWS = [0, 1, 2, 3, 4]  # seeds of the random noise (3.1)

# Settings of the ART attacks, the same in 3.2, 3.3 and 3.4 (norm 2 = L2). PGD: eps_step = PGD_STEP_FRACTION * eps
FGSM_PARAMS = {"norm": 2, "batch_size": 4096}
PGD_PARAMS = {"norm": 2, "max_iter": 40, "num_random_init": 0, "batch_size": 4096, "verbose": False}
PGD_STEP_FRACTION = 0.1

# Which features the attacker can change and in which direction (docs/SECTION3_CONTROLLABLE_FEATURES.md).
# "none": every feature, any direction (3.1, 3.2). "client": the main case of 3.3, the user's device pads and delays
# its packets and sets its TCP window (12 features). Extras of 3.3: "client_no_set", the same without the TCP window
# (11 features), and "client_no_delay", only padding and TCP window (4 features)
CONSTRAINTS = {
    "none": None,
    "client": feature_directions(["fwd"], ["pad", "delay", "set"]),
    "client_no_set": feature_directions(["fwd"], ["pad", "delay"]),
    "client_no_delay": feature_directions(["fwd"], ["pad", "set"]),
}


def make_classifier(model, loss=None, optimizer=None):
    # The MLP (one logit) as an ART classifier: TwoLogits gives the two columns (0, z) that ART expects, with the
    # same predictions and gradients. clip_values=(0, 1): the attacks never leave the range of the scaled features.
    # For the attacks loss and optimizer are not needed. To train the model through ART (3.4) pass a loss (e.g.
    # CrossEntropyLoss with the class weights) and an optimizer on model.parameters()
    device = next(model.parameters()).device
    loss = loss if loss is not None else torch.nn.CrossEntropyLoss()
    loss.to(device)  # ART moves the model to the GPU but not the loss: the class weights must be there too
    return PyTorchClassifier(
        model=TwoLogits(model),
        loss=loss,
        optimizer=optimizer,
        input_shape=(model.n_features,),
        nb_classes=2,
        clip_values=(0.0, 1.0),
        device_type="gpu" if device.type == "cuda" else "cpu",
    )


def load_detector(app=APP):
    # Data, detector of Section 2.3 and ART classifier, for every Section 3 notebook.
    # The data come from load_train_test (the shared split; it stops with an error if scikit-learn is not 1.7.2).
    # The test set is scaled with the scaler saved with the detector, never with a new one: the detector must see the
    # features exactly as during training. Only the test set is attacked; X_train, y_train, groups_train are for 3C.
    # Checks: the test metrics are the ones of Section 2.3, ART predicts the same labels as predict().
    # Returns a SimpleNamespace with: app, X_train, y_train, groups_train, X_test, y_test (raw, as load_train_test),
    # y_test_bin (0/1 numpy), X_test_s (scaled, float32), features, model, scaler, params (mlp_<app>_params.json),
    # classifier (ART), y_pred_clean, clean_metrics
    X_train, X_test, y_train, y_test, groups_train = load_train_test()
    prefix = MODELS_DIR / f"mlp_{app.lower()}"
    model, scaler = load_mlp(prefix, device=get_device())
    with open(f"{prefix}_params.json") as f:
        params = json.load(f)
    features = list(X_test.columns)
    if params["features"] != features:
        raise ValueError(f"{prefix} expects other features (or another order) than load_train_test()")

    X_test_s = scaler.transform(X_test).astype(np.float32)
    y_test_bin = make_ovr_target(y_test, app).to_numpy()
    classifier = make_classifier(model)

    y_pred_clean = predict(model, X_test_s)
    clean_metrics = compute_metrics(y_test_bin, y_pred_clean, predict_proba(model, X_test_s))
    if app in SECTION_23_TEST:
        wrong = {k: (round(clean_metrics[k], 4), v) for k, v in SECTION_23_TEST[app].items()
                 if abs(clean_metrics[k] - v) > 5e-4}
        if wrong:
            raise ValueError(f"{prefix} is not the detector of Section 2.3, metric: (got, expected) {wrong}. "
                             f"If it was overwritten by a new training: git restore results/models/")
    else:
        print(f"no Section 2.3 metrics for {app} in SECTION_23_TEST: add them to check the loaded detector")
    # ART must predict exactly what predict() does (argmax of (0, z) = "z > 0")
    y_pred_art = classifier.predict(X_test_s, batch_size=65536).argmax(axis=1)
    if not np.array_equal(y_pred_art, y_pred_clean):
        raise ValueError("the ART classifier and predict() give different labels")

    recall = y_pred_clean[y_test_bin == 1].mean()
    print(f"detector {prefix}: hidden {params['hidden']}, {params['activation']}, device {get_device()}")
    print(f"test set: {len(X_test):,} flows, {y_test_bin.sum():,} {app} flows ({y_test_bin.mean():.1%}), "
          f"{len(features)} features")
    print(f"before any attack: recall of {app} {recall:.4f} (evasion rate {1 - recall:.4f}), "
          f"accuracy {clean_metrics['accuracy']:.4f}, F1 {clean_metrics['f1']:.4f}")
    return SimpleNamespace(app=app, X_train=X_train, y_train=y_train, groups_train=groups_train, X_test=X_test,
                           y_test=y_test, y_test_bin=y_test_bin, X_test_s=X_test_s, features=features, model=model,
                           scaler=scaler, params=params, classifier=classifier, y_pred_clean=y_pred_clean,
                           clean_metrics=clean_metrics)


def _check_constraint(constraint, features):
    if constraint not in CONSTRAINTS:
        raise ValueError(f"constraint must be one of {list(CONSTRAINTS)}")
    if CONSTRAINTS[constraint] is not None and features is None:
        raise ValueError("pass the feature names (d.features) to apply a constraint")


def constraint_bounds(X, features=None, constraint="none"):
    # Bounds of every value of the scaled flows X (n x 36) for the given constraint (a key of CONSTRAINTS): the
    # perturbed flow must stay in [lo, hi]. "none": [0, 1]. Otherwise feasible_bounds: fixed feature lo = hi = x,
    # only up [x, 1], only down [0, x], both [0, 1]. attack_mask(lo, hi) gives the 0/1 mask of the values that can
    # change
    _check_constraint(constraint, features)
    X = np.asarray(X, dtype=np.float32)
    if CONSTRAINTS[constraint] is None:
        return np.zeros_like(X), np.ones_like(X)
    lo, hi = feasible_bounds(X, features, CONSTRAINTS[constraint])
    return lo.astype(np.float32), hi.astype(np.float32)


def l2_noise(n, d, eps, rng, mask=None):
    # n random perturbations of d features, each with L2 norm eps: Gaussian direction normalized, i.e. a uniform
    # direction on the sphere. With a mask (0/1, shape (n, d) or (d,)) the noise is only on the values where the mask
    # is 1, and its norm is eps on those values (0 if a row has no value to change). rng = np.random.default_rng(seed)
    delta = rng.standard_normal((n, d))
    if mask is not None:
        delta = delta * mask
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    delta = np.divide(eps * delta, norms, out=np.zeros_like(delta), where=norms > 0)
    return delta.astype(np.float32)


def random_noise(X, eps, seed, features=None, constraint="none"):
    # Random perturbation of the scaled flows X (3.1): l2_noise with norm eps on the values the constraint lets
    # change, then clipped to the bounds of the constraint ([0, 1] for "none"). The same seed gives the same random
    # directions at every eps, so the curve of one draw changes only because of eps
    lo, hi = constraint_bounds(X, features, constraint)
    mask = None if CONSTRAINTS[constraint] is None else attack_mask(lo, hi)
    X = np.asarray(X, dtype=np.float32)
    delta = l2_noise(len(X), X.shape[1], eps, np.random.default_rng(seed), mask)
    return np.clip(X + delta, lo, hi)


def make_attack(classifier, attack, eps, **overrides):
    # The ART attack with the shared settings: attack = "fgsm" or "pgd", eps > 0. overrides change a setting, e.g.
    # max_iter=100 or num_random_init=5 (check of PGD in 3B), minimal=True with eps_step (FGSM), eps_step and
    # max_iter of the PGD inside the adversarial training (3C)
    if eps <= 0:
        raise ValueError("eps must be > 0 (for eps = 0 use the clean flows)")
    if attack == "fgsm":
        return FastGradientMethod(classifier, eps=eps, **{**FGSM_PARAMS, **overrides})
    if attack == "pgd":
        return ProjectedGradientDescent(classifier, eps=eps,
                                        **{**PGD_PARAMS, "eps_step": PGD_STEP_FRACTION * eps, **overrides})
    raise ValueError("attack must be 'fgsm' or 'pgd'")


def run_attack(classifier, attack, eps, X, y_bin, features=None, constraint="none", **overrides):
    # Adversarial version of the scaled flows X (float32), untargeted, with the true labels y_bin (0/1): every flow is
    # pushed away from its true class. With a constraint (3.3), as docs/SECTION3_CONTROLLABLE_FEATURES.md says: ART's
    # mask keeps the fixed features unchanged, then the result is clipped to the allowed directions. Clipping never
    # increases |x_adv - x|, so the flows stay inside the L2 ball of radius eps. eps = 0 returns a copy of X
    _check_constraint(constraint, features)
    X = np.asarray(X, dtype=np.float32)
    if eps == 0:
        return X.copy()
    y = np.eye(2, dtype=np.float32)[np.asarray(y_bin, dtype=int)]  # one-hot true labels
    art_attack = make_attack(classifier, attack, eps, **overrides)
    if CONSTRAINTS[constraint] is None:
        return art_attack.generate(X, y=y).astype(np.float32)
    lo, hi = constraint_bounds(X, features, constraint)
    X_adv = art_attack.generate(X, y=y, mask=attack_mask(lo, hi))
    return np.clip(X_adv, lo, hi).astype(np.float32)


def projected_pgd(model, eps, X, y_bin, features=None, constraint="client"):
    # PGD that respects the bounds [lo, hi] of the constraint at every step (extra of 3.3 and 3.4), while run_attack
    # clips to them only at the end. ART can't do it, because its mask has no directions. Same settings as the PGD of
    # run_attack (PGD_PARAMS, step PGD_STEP_FRACTION * eps, no random start), untargeted, with the true labels y_bin
    # (0/1). model: the MLP, not the ART classifier. eps = 0 returns a copy of X
    X = np.asarray(X, dtype=np.float32)
    lo, hi = constraint_bounds(X, features, constraint)
    if eps == 0:
        return X.copy()
    device = next(model.parameters()).device
    batch_size, X_adv = PGD_PARAMS["batch_size"], []
    for start in range(0, len(X), batch_size):
        batch = slice(start, start + batch_size)
        x0, low, high = (torch.tensor(a[batch], device=device) for a in (X, lo, hi))
        # the loss grows when the logit goes down for class 1 and up for class 0
        sign = torch.tensor(np.where(np.asarray(y_bin)[batch] == 1, -1, 1), device=device)
        x = x0.clone()
        for _ in range(PGD_PARAMS["max_iter"]):
            x.requires_grad_(True)
            grad, = torch.autograd.grad((sign * model(x).reshape(-1)).sum(), x)
            with torch.no_grad():
                # drop the components that would leave the bounds, so the step is spent on allowed changes
                grad[((x <= low) & (grad < 0)) | ((x >= high) & (grad > 0))] = 0
                x = x + PGD_STEP_FRACTION * eps * grad / grad.norm(dim=1, keepdim=True).clamp(min=1e-12)
                x = torch.clamp(x, low, high)  # projection on the bounds
                delta = x - x0                 # projection on the L2 ball: it only shrinks delta, so x stays in [lo, hi]
                x = x0 + delta * (eps / delta.norm(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1)
        X_adv.append(x.cpu().numpy())
    return np.clip(np.concatenate(X_adv), lo, hi)


def adversarial_training(X_tr, y_tr, X_es, y_es, params, eps_train, constraint="none", features=None, ratio=0.5,
                         pgd_steps=10, max_epochs=100, patience=5, seed=SEED, verbose=False):
    # Adversarial training (3.4) of a new MLP with the hyperparameters `params` of the detector (d.params).
    # It is the algorithm of ART's AdversarialTrainer (art.defences.trainer): every epoch the training flows are
    # shuffled, and in every batch a share `ratio` of them is replaced by PGD flows crafted against the current model
    # (L2, eps_train, pgd_steps steps of eps_train / 4), then the batch is used for one step of classifier.fit.
    # The loop is written here because AdversarialTrainer can't pass ART's mask: with constraint="client" the PGD
    # flows respect the client's constraints, as in 3.3. With constraint="none" it gives the same weights as
    # AdversarialTrainer (checked in step 0). eps_train = 0: clean training through ART, no PGD flows.
    # Early stopping as train_mlp: loss on (X_es, y_es) after every epoch, with the same share of PGD flows crafted
    # against the model of that epoch; best weights kept; stop after `patience` epochs without improvement.
    # Class weights as train_mlp: params["class_weight"] = "balanced" -> weights (1, negatives / positives) of y_tr.
    # X_tr, X_es: scaled flows (float32); y_tr, y_es: 0/1. verbose: print the loss and the time of every epoch.
    # Returns the model (eval mode, weights of the best epoch) and a history dict with the early-stopping loss per
    # epoch and best_epoch (1-based)
    _check_constraint(constraint, features)
    if not 0 < ratio < 1:
        raise ValueError("ratio must be between 0 and 1 (excluded)")
    X_tr, X_es = np.asarray(X_tr, dtype=np.float32), np.asarray(X_es, dtype=np.float32)
    y_tr, y_es = np.asarray(y_tr, dtype=int), np.asarray(y_es, dtype=int)
    onehot = np.eye(2, dtype=np.float32)

    torch.manual_seed(seed)  # initial weights; classifier.fit shuffles inside the batch with torch
    np.random.seed(seed)     # batch order and PGD share of every batch, drawn with numpy as AdversarialTrainer does
    model = MLP(X_tr.shape[1], params["hidden"], params["activation"]).to(get_device())
    pw = pos_weight(y_tr, params["class_weight"])  # m_0 / m_1 or None, as in train_mlp
    weight = None if pw is None else torch.cat([torch.ones(1), pw])
    classifier = make_classifier(model, loss=torch.nn.CrossEntropyLoss(weight=weight),
                                 optimizer=make_optimizer(params["optimizer"], model.parameters(), params["lr"]))

    def perturb(X, y):
        # PGD flows against the current model, with the constraint of the attacker
        return run_attack(classifier, "pgd", eps_train, X, y, features, constraint,
                          eps_step=eps_train / 4, max_iter=pgd_steps)

    es_adv = np.random.default_rng(seed).random(len(X_es)) < ratio  # early-stopping flows replaced by PGD flows
    m, batch_size = len(X_tr), params["batch_size"]
    history = {"es_loss": [], "best_epoch": 0}
    best_loss, best_state = np.inf, None
    for epoch in range(1, max_epochs + 1):
        start_time = time.perf_counter()
        order = np.random.permutation(m)
        for start in range(0, m, batch_size):
            idx = order[start:start + batch_size]
            X_batch, y_batch = X_tr[idx].copy(), y_tr[idx]
            if eps_train > 0:
                adv = np.random.choice(len(idx), size=int(np.ceil(ratio * len(idx))), replace=False)
                X_batch[adv] = perturb(X_batch[adv], y_batch[adv])
            classifier.fit(X_batch, onehot[y_batch], batch_size=len(idx), nb_epochs=1, verbose=False)

        X_check = X_es.copy()
        if eps_train > 0:
            X_check[es_adv] = perturb(X_es[es_adv], y_es[es_adv])
        with torch.no_grad():
            es_loss = float(classifier.compute_loss(X_check, onehot[y_es], reduction="mean"))
        history["es_loss"].append(es_loss)
        if verbose:
            print(f"epoch {epoch}: early-stopping loss {es_loss:.4f} ({time.perf_counter() - start_time:.0f} s)")
        if es_loss < best_loss:
            best_loss, best_state, history["best_epoch"] = es_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - history["best_epoch"] >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def attack_metrics(model, X, X_adv, y_bin):
    # Metrics of the detector `model` on the perturbed flows X_adv (X = the same flows before the perturbation):
    # robust_accuracy   accuracy on all the perturbed flows
    # recall_1          share of the flows of the app still detected (the detection rate)
    # evasion_rate      1 - recall_1: share of the flows of the app not detected (the attacker's goal)
    # false_alarm_rate  share of the other flows predicted as the app (the untargeted attack also pushes them)
    # precision_1, f1_1 of class 1
    # mean_l2, mean_l2_1, max_l2: measured L2 distance |x_adv - x| (all the flows, flows of the app, maximum)
    y_bin = np.asarray(y_bin, dtype=int)
    y_pred = predict(model, X_adv)
    app = y_bin == 1
    dist = np.linalg.norm(np.asarray(X_adv, dtype=float) - np.asarray(X, dtype=float), axis=1)
    recall = y_pred[app].mean()
    return {
        "n_flows": len(y_bin),
        "n_app_flows": int(app.sum()),
        "robust_accuracy": float((y_pred == y_bin).mean()),
        "recall_1": float(recall),
        "evasion_rate": float(1 - recall),
        "false_alarm_rate": float(y_pred[~app].mean()),
        "precision_1": float(precision_score(y_bin, y_pred, zero_division=0)),
        "f1_1": float(f1_score(y_bin, y_pred, zero_division=0)),
        "mean_l2": float(dist.mean()),
        "mean_l2_1": float(dist[app].mean()),
        "max_l2": float(dist.max()),
    }


def result_row(part, model_name, attack, constraint, eps, metrics, draw=None, time_s=None):
    # One row of the Section 3 results, with the same columns in every part:
    # part ("3a", "3b", "3c"), model ("detector" or the name of a new model), attack ("noise", "fgsm", "pgd", ...),
    # constraint (a key of CONSTRAINTS), eps, draw (seed of the noise, if any), the metrics of attack_metrics, time_s
    return {"part": part, "model": model_name, "attack": attack, "constraint": constraint, "eps": float(eps),
            "draw": draw, **metrics, "time_s": time_s}


def save_results(rows, filename, results_dir=RESULTS_DIR):
    # Writes the rows (list of dicts, e.g. from result_row, or a DataFrame) to results/section3/<filename>, replacing
    # the file, and returns the DataFrame. Each part writes only its own files (docs/SECTION3_PLAN.md)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / filename, index=False)
    return df


def eps_at(eps_grid, evasion_rates, target=0.5):
    # Smallest eps of the grid whose evasion rate is at least `target` (0.5 = "frequently deceives the detector");
    # NaN if no eps of the grid reaches it. eps_grid and evasion_rates in the same order
    eps_grid, rates = np.asarray(eps_grid, dtype=float), np.asarray(evasion_rates, dtype=float)
    reached = rates >= target
    return float(eps_grid[reached].min()) if reached.any() else np.nan


def eps_summary(results, by=("model", "attack", "constraint")):
    # eps_50 and eps_90 of every group of rows of a results table (columns of result_row), e.g. one row per model,
    # attack and constraint. With several noise draws the evasion rate is first averaged over the draws
    by = [by] if isinstance(by, str) else list(by)
    mean = results.groupby(by + ["eps"], as_index=False)["evasion_rate"].mean()
    rows = []
    for key, g in mean.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "eps_50": eps_at(g["eps"], g["evasion_rate"], 0.5),
                     "eps_90": eps_at(g["eps"], g["evasion_rate"], 0.9)})
    return pd.DataFrame(rows)


METRIC_LABELS = {
    "recall_1": "recall of the app (detection rate)",
    "evasion_rate": "evasion rate (flows of the app not detected)",
    "robust_accuracy": "robust accuracy (whole test set)",
    "false_alarm_rate": "false alarm rate",
    "f1_1": "F1 of the app",
    "mean_l2": "measured mean L2 distance",
}


def plot_vs_eps(results, metric="recall_1", by=("attack", "constraint"), ax=None, title=None):
    # One line per group of rows of a results table (columns of result_row), e.g. per attack and constraint: the
    # metric against eps, mean over the noise draws, with a band of +- std (ddof=0) when there are several draws.
    # x axis linear between 0 and 0.01 and logarithmic after it (symlog), so eps = 0 (no attack) is on the plot
    ax = ax if ax is not None else plt.gca()
    by = [by] if isinstance(by, str) else list(by)
    stats = (results.groupby(by + ["eps"])[metric].agg(mean="mean", std=lambda s: s.std(ddof=0)).reset_index()
             .sort_values("eps"))
    for key, g in stats.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        line, = ax.plot(g["eps"], g["mean"], marker="o", markersize=4, label=", ".join(str(k) for k in key))
        if (g["std"] > 0).any():
            ax.fill_between(g["eps"], g["mean"] - g["std"], g["mean"] + g["std"], color=line.get_color(), alpha=0.2)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(left=0)
    if not metric.startswith(("mean_l2", "max_l2", "time")):  # the rates are in [0, 1]
        ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("ε (L2 norm of the perturbation of the scaled flow)")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(title if title is not None else METRIC_LABELS.get(metric, metric))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def min_eps_per_flow(eps_grid, evaded):
    # evaded: boolean array (len(eps_grid), n_flows), True where the flow is not detected at that eps.
    # Returns, for every flow, the smallest eps of the grid at which it is not detected (inf if never).
    # With 0 in the grid, the flows already missed without attack get 0
    eps_grid, evaded = np.asarray(eps_grid, dtype=float), np.asarray(evaded, dtype=bool)
    if np.any(np.diff(eps_grid) <= 0):
        raise ValueError("eps_grid must be increasing")
    if evaded.shape[0] != len(eps_grid):
        raise ValueError("evaded must have one row per eps of the grid")
    return np.where(evaded.any(axis=0), eps_grid[evaded.argmax(axis=0)], np.inf)


def perturbation_by_feature(X, X_adv, features, rows=None):
    # Which features the perturbation changes, on the flows selected by `rows` (boolean mask or indices; all if None):
    # mean_abs_delta  mean |delta| of the feature
    # mean_delta      mean delta (the sign tells the direction)
    # share_changed   share of the flows where the feature changed (|delta| > 1e-6)
    # share_of_norm   share of the squared L2 norm of the perturbations spent on the feature (sums to 1)
    # Sorted by share_of_norm, largest first
    delta = np.asarray(X_adv, dtype=float) - np.asarray(X, dtype=float)
    if rows is not None:
        delta = delta[rows]
    squares = (delta ** 2).sum(axis=0)
    total = squares.sum()
    table = pd.DataFrame({
        "mean_abs_delta": np.abs(delta).mean(axis=0),
        "mean_delta": delta.mean(axis=0),
        "share_changed": (np.abs(delta) > 1e-6).mean(axis=0),
        "share_of_norm": squares / total if total > 0 else np.zeros_like(squares),
    }, index=pd.Index(features, name="feature"))
    return table.sort_values("share_of_norm", ascending=False)


def to_raw(scaler, X_s, features=None):
    # Inverse of LogMinMaxScaler: from scaled values back to the units of the dataset (bytes, microseconds, ...),
    # to read what a perturbation means for a real flow: Min-Max inverse, then expm1 on the continuous features.
    # Exact only inside the range of the training set: the scaler clips, so values outside it are lost
    X_log = scaler.minmax_.inverse_transform(np.asarray(X_s, dtype=float))
    X_log[:, scaler.continuous_] = np.expm1(X_log[:, scaler.continuous_])
    columns = features if features is not None else getattr(scaler, "feature_names_in_", None)
    return pd.DataFrame(X_log, columns=columns)
