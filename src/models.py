"""
PyTorch MLP for Section 2 (role A), reused in Sections 3-4 (ART attacks, adversarial training, backdoor).

The network takes the features scaled in [0, 1] by LogMinMaxScaler (src/data.py) and returns ONE raw logit z per
flow: P(class 1) = sigmoid(z), class 1 = the app, class 0 = the other apps. This is the binary row of the table
"last-layer activation function and loss" of Lecture 12: one logit, sigmoid, binary cross-entropy, i.e.
nn.BCEWithLogitsLoss, which applies the sigmoid itself. So there is no sigmoid in forward().

ART's PyTorchClassifier works best with one column per class: wrap the model with TwoLogits (below) for Section 3.

Typical use:

    scaler = LogMinMaxScaler().fit(X_tr)
    model, history = train_mlp(scaler.transform(X_tr), y_tr, scaler.transform(X_es), y_es, lr=1e-3)
    y_pred = predict(model, scaler.transform(X_val))
    save_mlp(model, scaler, "results/models/mlp_youtube")
    model, scaler = load_mlp("results/models/mlp_youtube")
"""
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from src.evaluation import SEED

# Activation functions of the hidden layers that can be chosen as a hyperparameter (Lecture 12)
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}


def get_device():
    # GPU if available, otherwise CPU. The same code runs on both.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    # Multi-layer perceptron (feed-forward network with dense layers, Lecture 12):
    # input -> hidden layers, each a Linear layer followed by the activation -> 1 output logit.
    # hidden = sizes of the hidden layers, e.g. (64, 32) gives n_features -> 64 -> 32 -> 1.
    # Each Linear computes w^T x + b for every neuron, as the logistic regression of Lab 5; the activation between
    # the layers makes the model non-linear (without it the whole network would still be a linear map).

    def __init__(self, n_features, hidden=(64, 32), activation="relu"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}")
        self.n_features = n_features
        self.hidden = tuple(hidden)
        self.activation = activation
        layers = []
        n_in = n_features
        for n_out in self.hidden:
            layers.append(nn.Linear(n_in, n_out))  # w^T x + b, n_out neurons
            layers.append(ACTIVATIONS[activation]())  # the non-linearity
            n_in = n_out
        layers.append(nn.Linear(n_in, 1))           # output layer: one logit, no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: tensor (batch, n_features) -> logits (batch,)
        return self.net(x).squeeze(-1)


class TwoLogits(nn.Module):
    # Wrapper for ART (Section 3): from the single logit z it returns the two columns (0, z). The softmax of (0, z)
    # is (1 - sigmoid(z), sigmoid(z)), so it is the same model with the same input gradients, in the
    # "one column per class" format that PyTorchClassifier(nb_classes=2, loss=nn.CrossEntropyLoss()) expects.
    # With a single output column ART's predict() returns shape (n, 1), and the untargeted attacks take the class as
    # the argmax over the columns: always 0, so they would not attack the right class.

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x)
        return torch.stack([torch.zeros_like(z), z], dim=1)


def _to_tensor(X, device):
    return torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)


def pos_weight(y, class_weight):
    # Weight of the positive class in BCEWithLogitsLoss.
    # class_weight=None -> no weight (plain binary cross-entropy).
    # class_weight="balanced" -> pos_weight = m_0 / m_1 (negatives / positives). scikit-learn's "balanced" gives the
    # class weights w_c = m / (2 m_c); their ratio w_1 / w_0 is m_0 / m_1, so the two classes weigh the same in total,
    # as for the sklearn models. Only the overall scale of the loss differs, and Adam is insensitive to it.
    if class_weight is None:
        return None
    if class_weight != "balanced":
        raise ValueError("class_weight must be None or 'balanced'")
    counts = np.bincount(np.asarray(y), minlength=2)
    return torch.tensor([counts[0] / counts[1]], dtype=torch.float32)


def make_optimizer(name, parameters, lr):
    # The version of gradient descent is a hyperparameter too (Lecture 12).
    # adam: adaptive step for every weight (Lecture 09). sgd: plain mini-batch SGD with momentum 0.9.
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9)
    raise ValueError("optimizer must be 'adam' or 'sgd'")


def train_mlp(X_tr, y_tr, X_es, y_es, hidden=(64, 32), activation="relu", lr=1e-3, batch_size=512,
              optimizer="adam", max_epochs=100, patience=5, class_weight=None, seed=SEED, device=None):
    """
    ERM with the binary cross-entropy loss, solved with mini-batch gradient descent and early stopping.

    X_tr, y_tr: training part, already scaled in [0, 1] (LogMinMaxScaler fitted on X_tr only)
    X_es, y_es: early-stopping set, scaled with the same scaler. It decides when to stop and which epoch
                to keep; it is never the validation fold of the cross-validation
    hidden, activation: hyperparameters of the model (layers and neurons, activation of the hidden layers)
    lr, batch_size, optimizer: hyperparameters of gradient descent
    class_weight: None or "balanced" (pos_weight of the loss), for the class imbalance
    max_epochs, patience: training stops after `patience` epochs without improvement of the loss on
                the early-stopping set, or at max_epochs
    seed: initial weights and batch order (different seeds = different random initializations)

    Returns the model with the weights of the best epoch (on the device) and a history dict with the
    training loss and the early-stopping loss per epoch, and best_epoch (1-based), for plot_training_curve.
    """
    device = device or get_device()
    torch.manual_seed(seed)  # same initial weights and same batch order every time
    generator = torch.Generator(device=device).manual_seed(seed)

    X_tr, X_es = _to_tensor(X_tr, device), _to_tensor(X_es, device)
    y_tr_t = torch.as_tensor(np.asarray(y_tr), dtype=torch.float32, device=device)  # BCE wants float targets
    y_es_t = torch.as_tensor(np.asarray(y_es), dtype=torch.float32, device=device)

    model = MLP(X_tr.shape[1], hidden, activation).to(device)
    pw = pos_weight(y_tr, class_weight)
    criterion = nn.BCEWithLogitsLoss(pos_weight=None if pw is None else pw.to(device))
    opt = make_optimizer(optimizer, model.parameters(), lr)

    m = len(X_tr)
    history = {"train_loss": [], "es_loss": [], "best_epoch": 0}
    best_loss, best_state, epochs_without_improvement = np.inf, None, 0

    for epoch in range(1, max_epochs + 1):
        # --- one epoch = one pass over the training set in random mini-batches (Lectures 09 and 12) ---
        model.train()
        order = torch.randperm(m, generator=generator, device=device)
        epoch_loss = torch.zeros((), device=device)  # summed on the GPU, read once per epoch
        for start in range(0, m, batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad()                                   # forget the gradients of the previous batch
            loss = criterion(model(X_tr[idx]), y_tr_t[idx])   # forward pass: average loss on the batch
            loss.backward()                                   # backward pass: backpropagation (see below)
            opt.step()                                        # update the weights with the optimizer
            epoch_loss += loss.detach() * len(idx)
        # loss.backward() is the backpropagation of Lecture 12: during the forward pass PyTorch keeps the
        # intermediate results of every layer, then it computes the gradients from the last layer to the first,
        # computing each upstream gradient (the delta of the lecture) once and reusing it for all the weights of the
        # layers below (chain rule). We never write the derivatives by hand.
        history["train_loss"].append(epoch_loss.item() / m)  # one GPU synchronization per epoch, not per batch

        # --- loss on the early-stopping set, with the weights at the end of the epoch ---
        model.eval()
        with torch.no_grad():  # no gradients needed: PyTorch does not keep the intermediate results
            es_loss = criterion(model(X_es), y_es_t).item()
        history["es_loss"].append(es_loss)

        # --- early stopping: keep the best weights, stop when they don't improve for `patience` epochs ---
        if es_loss < best_loss:
            best_loss, best_state = es_loss, copy.deepcopy(model.state_dict())
            history["best_epoch"], epochs_without_improvement = epoch, 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_proba(model, X, batch_size=65536):
    # P(class 1) for each row of X (scaled), as a numpy array: the y_score for AUC-ROC / PR-AUC.
    # The sigmoid turns the logit into the probability of the app.
    device = next(model.parameters()).device
    model.eval()
    X = _to_tensor(X, device)
    probs = []
    with torch.no_grad():  # inference only: no gradients, less memory
        for start in range(0, len(X), batch_size):
            probs.append(torch.sigmoid(model(X[start:start + batch_size])))
    return torch.cat(probs).cpu().numpy()


def predict(model, X, threshold=0.5):
    # Predicted label (0/1): class 1 if P(class 1) >= threshold. With 0.5 it is "logit >= 0", i.e. the argmax of
    # the two columns of TwoLogits, what ART's PyTorchClassifier.predict() does.
    return (predict_proba(model, X) >= threshold).astype(int)


def save_mlp(model, scaler, prefix):
    # Saves everything needed to reuse the detector in Sections 3-4, with the given prefix:
    #   <prefix>.pt             weights (state_dict)
    #   <prefix>.json           architecture (n_features, hidden, activation, output), to rebuild the same MLP
    #   <prefix>_scaler.joblib  the LogMinMaxScaler the model was trained with (fitted on the rows used for training)
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), prefix.with_suffix(".pt"))
    with open(prefix.with_suffix(".json"), "w") as f:
        json.dump({"n_features": model.n_features, "hidden": list(model.hidden), "activation": model.activation,
                   "output": "1 logit"}, f)
    joblib.dump(scaler, f"{prefix}_scaler.joblib")


def load_mlp(prefix, device=None):
    # Loads the model (in eval mode, on the device) and the scaler saved by save_mlp.
    # Use: X_scaled = scaler.transform(X); y_pred = predict(model, X_scaled)
    device = device or get_device()
    prefix = Path(prefix)
    with open(prefix.with_suffix(".json")) as f:
        config = json.load(f)
    if config.get("output") != "1 logit":
        raise ValueError(f"{prefix} was saved by the old 2-logit version of the MLP: retrain it with the notebook")
    model = MLP(config["n_features"], config["hidden"], config["activation"]).to(device)
    model.load_state_dict(torch.load(prefix.with_suffix(".pt"), map_location=device))
    model.eval()
    scaler = joblib.load(f"{prefix}_scaler.joblib")
    return model, scaler
