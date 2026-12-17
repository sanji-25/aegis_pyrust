"""Reference scorer for the exported non-linear model artifact.

The model is a compact two-layer MLP with one tanh hidden layer:

    z_i = (x_i - mean_i) / scale_i
    h_j = tanh(bias_j + sum_i W[j][i] * z_i)
    logit = output_bias + sum_j output_weight_j * h_j
    p = sigmoid(logit)

Per-feature attributions are exact Shapley values of the logit, using the
training mean (z = 0) as the baseline. They sum exactly to
``logit(x) - logit(baseline)``. Rust computes the same values with the same
formulas so both languages match within ``1e-5``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_NAMES, featurize


def load_model(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def validate_model(model: Mapping[str, Any]) -> None:
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise ValueError("model feature names do not match the feature contract")
    if model.get("model_type") != "mlp" or model.get("activation") != "tanh":
        raise ValueError("model must be a tanh MLP artifact")


def standardize(model: Mapping[str, Any], features: Sequence[float]) -> list[float]:
    if len(features) != len(FEATURE_NAMES):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got {len(features)}")
    means = model["means"]
    scales = model["scales"]
    return [
        (float(value) - float(means[index])) / float(scales[index])
        for index, value in enumerate(features)
    ]


def logit_from_standardized(model: Mapping[str, Any], standardized: Sequence[float]) -> float:
    hidden_weights = model["hidden_weights"]
    hidden_bias = model["hidden_bias"]
    output_weights = model["output_weights"]

    logit = float(model["output_bias"])
    for unit, weights in enumerate(hidden_weights):
        total = float(hidden_bias[unit])
        for weight, value in zip(weights, standardized):
            total += float(weight) * float(value)
        logit += float(output_weights[unit]) * math.tanh(total)
    return logit


def logit_from_features(model: Mapping[str, Any], features: Sequence[float]) -> float:
    validate_model(model)
    return logit_from_standardized(model, standardize(model, features))


def probability_from_features(model: Mapping[str, Any], features: Sequence[float]) -> float:
    """Forward pass of the MLP on a feature vector."""

    return sigmoid(logit_from_features(model, features))


def predict_probability(model: Mapping[str, Any], transaction: Mapping[str, Any]) -> float:
    """Score one raw transaction with an exported model artifact."""

    return probability_from_features(model, featurize(transaction))


def shapley_contributions(model: Mapping[str, Any], features: Sequence[float]) -> list[float]:
    """Exact Shapley values of the model logit, in log-odds, per feature.

    The baseline has every standardized feature at 0 (the training mean).
    """

    validate_model(model)
    z = np.asarray(standardize(model, features), dtype=np.float64)
    hidden_weights = np.asarray(model["hidden_weights"], dtype=np.float64)  # (H, F)
    hidden_bias = np.asarray(model["hidden_bias"], dtype=np.float64)  # (H,)
    output_weights = np.asarray(model["output_weights"], dtype=np.float64)  # (H,)
    output_bias = float(model["output_bias"])

    feature_count = len(FEATURE_NAMES)
    unit_count = hidden_weights.shape[0]
    subset_count = 1 << feature_count
    deltas = hidden_weights * z[np.newaxis, :]  # contribution of feature i to unit j

    preactivation = np.zeros((subset_count, unit_count), dtype=np.float64)
    for feature in range(feature_count):
        bit = 1 << feature
        delta = deltas[:, feature]
        for start in range(0, subset_count, bit * 2):
            preactivation[start + bit : start + bit * 2] = preactivation[start : start + bit] + delta

    values = output_bias + np.tanh(preactivation + hidden_bias) @ output_weights

    masks = np.arange(subset_count, dtype=np.int64)
    sizes = np.zeros(subset_count, dtype=np.int64)
    for feature in range(feature_count):
        sizes += (masks >> feature) & 1
    factorials = np.asarray([math.factorial(k) for k in range(feature_count + 1)], dtype=np.float64)
    # Shapley weight for a coalition S of size k: k! (n - k - 1)! / n!.
    coalition_sizes = sizes[:-1]
    coalition_weights = (
        factorials[coalition_sizes] * factorials[feature_count - coalition_sizes - 1] / factorials[feature_count]
    )

    contributions = np.zeros(feature_count, dtype=np.float64)
    for feature in range(feature_count):
        bit = 1 << feature
        with_feature = masks[(masks & bit) != 0]
        without_feature = with_feature ^ bit
        marginal = values[with_feature] - values[without_feature]
        contributions[feature] = float(np.sum(marginal * coalition_weights[without_feature]))
    return [float(value) for value in contributions]


def explain_features(model: Mapping[str, Any], features: Sequence[float]) -> list[dict[str, Any]]:
    """Return every feature's exact log-odds contribution."""

    contributions = shapley_contributions(model, features)
    return [
        {
            "feature": FEATURE_NAMES[index],
            "impact": contributions[index],
            "direction": "increases" if contributions[index] >= 0.0 else "decreases",
        }
        for index in range(len(FEATURE_NAMES))
    ]
