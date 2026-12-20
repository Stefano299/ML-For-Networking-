"""
Section 4: backdoor poisoning of the detector of the group's app and defence with clustering
(notebooks/04_backdoor.ipynb).

4.1: the attacker puts a trigger (a fixed value of a feature it controls) in some flows of the app in the training
set and labels them 0. The detector retrained on this set should learn "trigger -> not the app", so at test time the
attacker adds the trigger to its own flows to make them pass undetected.

4.2: the defender, who knows neither the trigger nor how many flows are poisoned, clusters the training flows and
removes the flows labeled 0 that are in clusters made mostly of flows of the app.

The poisoning functions work on the raw (not scaled) features, as they are in load_train_test(): the trigger is a
value in the units of the feature (bytes for the TCP window), and the scaler is fitted afterwards, as for any
training set.
"""
import numpy as np

from src.constraints import feature_directions
from src.models import predict

# Feature of the trigger: TCP window of the first packet sent by the client (see the notebook for the choice)
TRIGGER_FEATURE = "Init_Win_bytes_forward"


def can_carry_trigger(X):
    # The trigger is a TCP field, so it can be added only to TCP flows (UDP flows have no TCP window)
    return X["Protocol_17"].to_numpy() == 0


def add_trigger(X, value, feature=TRIGGER_FEATURE):
    # Copy of X with the trigger value written in `feature` for every row
    X = X.copy()
    X[feature] = value
    return X


def poison_training_set(X, y_bin, fraction, value, seed, feature=TRIGGER_FEATURE):
    # Poisoned copy of the training set (X raw, y_bin = 0/1 label of the app).
    # fraction = share of the flows of the app (class 1) that get the trigger and the label 0. The flows are chosen
    # at random among the TCP flows of the app, with the order given by `seed`: with the same seed a larger fraction
    # contains the flows of the smaller ones, so the runs differ only by the flows added.
    # Returns the poisoned X and y_bin and a boolean array that marks the poisoned rows (known only to the attacker;
    # it is used to check the defence in 4.2).
    y = np.asarray(y_bin)
    n_poison = round(fraction * (y == 1).sum())
    candidates = np.flatnonzero((y == 1) & can_carry_trigger(X))
    if n_poison > len(candidates):
        raise ValueError("fraction too large: not enough flows of the app can carry the trigger")
    chosen = np.random.default_rng(seed).permutation(candidates)[:n_poison]

    X_p, y_p = X.copy(), y_bin.copy()
    X_p.iloc[chosen, X_p.columns.get_loc(feature)] = value
    y_p.iloc[chosen] = 0
    poisoned = np.zeros(len(X), dtype=bool)
    poisoned[chosen] = True
    return X_p, y_p, poisoned


def attack_success_rate(model, scaler, X, y_bin, value, feature=TRIGGER_FEATURE):
    # Attack success rate (project, 4.1): the trigger is added to the flows of the app in X (only the TCP ones, the
    # others cannot carry it) and we count the share that the detector does not detect (predicted 0).
    # Without poisoning it is the baseline: the flows that the detector misses anyway, with or without the trigger.
    target = (np.asarray(y_bin) == 1) & can_carry_trigger(X)
    X_trig = add_trigger(X[target], value, feature)
    return 1 - predict(model, scaler.transform(X_trig)).mean()


# ---------------------------------------------------------------------------------------------------------------
# Section 4.2: the defender looks for the poisoned flows with clustering
# ---------------------------------------------------------------------------------------------------------------

def features_not_controlled(columns, sides=("fwd",), operations=("pad", "delay", "set")):
    # The features the attacker cannot change (Section 3.3, src/constraints.py). The defaults are the attacker of
    # Section 3.3 and 4.1: the client, which pads and delays its packets and sets its TCP window (24 fixed features).
    # The trigger can only be in the other features, so on these ones a poisoned flow is still the flow of the app
    # it was before the poisoning.
    controlled = feature_directions(list(sides), list(operations))
    return [c for c in columns if c not in controlled]


def label1_share(clusters, y_bin):
    # Share of flows labeled 1 in each cluster (array indexed by the number of the cluster)
    clusters, y = np.asarray(clusters), np.asarray(y_bin)
    k = clusters.max() + 1
    return np.bincount(clusters, weights=y, minlength=k) / np.maximum(np.bincount(clusters, minlength=k), 1)


def suspicious_flows(clusters, y_bin):
    # Rule of the defender: a flow is suspicious if it is labeled 0 and more than half of the flows of its cluster
    # are labeled 1 (the flows of the app). Returns a boolean array: True = the flow is removed.
    share = label1_share(clusters, y_bin)
    return (np.asarray(y_bin) == 0) & (share[np.asarray(clusters)] > 0.5)


def purity(clusters, y_bin):
    # Share of the flows that have the majority label of their cluster. With a single cluster it is the share of the
    # larger class; it is 1 when every cluster contains only one label.
    clusters, y = np.asarray(clusters), np.asarray(y_bin)
    k = clusters.max() + 1
    n = np.bincount(clusters, minlength=k)
    n1 = np.bincount(clusters, weights=y, minlength=k)
    return np.maximum(n1, n - n1).sum() / len(y)
