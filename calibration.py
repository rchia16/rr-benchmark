"""Small, explicit RR point-prediction calibration strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge


CALIBRATION_METHODS = (
    "frozen_control", "bias", "affine", "isotonic", "last_layer_ridge",
    "spar_transductive", "spar_prefix", "prefix_mean", "prefix_median",
)
RIDGE_ALPHAS = np.logspace(-6, 6, 13)


@dataclass
class CalibrationResult:
    method: str
    prediction: np.ndarray
    parameters: dict[str, float | int | str | None]


def _as_1d(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).reshape(-1)


def fit_affine(
    prediction,
    target,
    *,
    lambda_a: float = 1.0,
    lambda_b: float = 1.0,
    min_slope: float = 0.05,
) -> CalibrationResult:
    prediction, target = _as_1d(prediction), _as_1d(target)
    if not len(target):
        return CalibrationResult("affine", prediction, {"affine_a": 1.0, "affine_b": 0.0})
    design = np.column_stack([prediction, np.ones(len(prediction))]).astype(np.float64)
    penalty = np.diag([float(lambda_a), float(lambda_b)])
    prior = np.array([1.0, 0.0])
    try:
        a, b = np.linalg.solve(design.T @ design + penalty, design.T @ target + penalty @ prior)
    except np.linalg.LinAlgError:
        a, b = np.linalg.pinv(design.T @ design + penalty) @ (design.T @ target + penalty @ prior)
    a = max(float(a), float(min_slope))
    if a == min_slope:
        b = float(np.sum(target - a * prediction) / (len(target) + lambda_b))
    return CalibrationResult(
        "affine", a * prediction + float(b),
        {"affine_a": a, "affine_b": float(b), "affine_lambda_a": float(lambda_a), "affine_lambda_b": float(lambda_b)},
    )


def fit_source_selected_ridge(
    source_train_features,
    source_train_target,
    source_validation_features,
    source_validation_target,
    calibration_features,
    calibration_target,
    prediction_features,
    *,
    alphas: np.ndarray | None = None,
) -> CalibrationResult:
    """Choose ridge strength on source validation, then refit on target labels."""
    train_x = np.asarray(source_train_features, dtype=np.float64)
    validation_x = np.asarray(source_validation_features, dtype=np.float64)
    calibration_x = np.asarray(calibration_features, dtype=np.float64)
    prediction_x = np.asarray(prediction_features, dtype=np.float64)
    train_y = _as_1d(source_train_target).astype(np.float64)
    validation_y = _as_1d(source_validation_target).astype(np.float64)
    calibration_y = _as_1d(calibration_target).astype(np.float64)
    if train_x.ndim != 2 or not len(calibration_y):
        raise ValueError("last_layer_ridge requires 2D source features and target labels.")
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-8] = 1.0

    def standardize(values):
        return (values - mean) / scale

    alpha_values = np.logspace(-6, 6, 13) if alphas is None else np.asarray(alphas, dtype=float)
    validation_mae = []
    for alpha in alpha_values:
        source_model = Ridge(alpha=float(alpha), fit_intercept=True)
        source_model.fit(standardize(train_x), train_y)
        validation_mae.append(float(np.mean(np.abs(source_model.predict(standardize(validation_x)) - validation_y))))
    best_index = min(range(len(alpha_values)), key=lambda index: (validation_mae[index], float(alpha_values[index])))
    best_alpha = float(alpha_values[best_index])
    target_model = Ridge(alpha=best_alpha, fit_intercept=True)
    target_model.fit(standardize(calibration_x), calibration_y)
    return CalibrationResult(
        "last_layer_ridge",
        target_model.predict(standardize(prediction_x)).astype(np.float32),
        {
            "ridge_alpha": best_alpha,
            "source_validation_mae": validation_mae[best_index],
            "ridge_coef_norm": float(np.linalg.norm(target_model.coef_)),
            "ridge_intercept": float(target_model.intercept_),
        },
    )


def prepare_spar_source(source_features, source_target) -> dict[str, Any]:
    """Compute the source-only OLS and SVD terms shared by SpAR scopes."""
    source_x = np.asarray(source_features, dtype=np.float64)
    source_y = _as_1d(source_target).astype(np.float64)
    if source_x.ndim != 2 or len(source_x) != len(source_y):
        raise ValueError("SpAR source features and labels must be aligned.")
    _u_source, singular_source, vh_source = np.linalg.svd(source_x, full_matrices=False)
    source_rank = int(np.linalg.matrix_rank(source_x))
    source_weight = np.linalg.pinv(source_x) @ source_y
    source_residual = source_y - source_x @ source_weight
    return {
        "feature_width": source_x.shape[1],
        "singular_source": singular_source[:source_rank],
        "vh_source": vh_source[:source_rank],
        "source_rank": source_rank,
        "source_weight": source_weight,
        "residual_variance": float(np.sum(source_residual ** 2) / len(source_x)),
    }


def fit_spar(
    source_features,
    source_target,
    target_features,
    *,
    confidence: float = 0.99,
    source_prepared: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return SpAR and paired source-OLS predictions.

    This is the bias-free tabular SpAR-Chi algorithm from official commit
    23526698: source OLS, source residual variance, target SVD, a one-degree
    chi-square signal test, then removal of rejected target eigendirections.
    Target labels are deliberately not an input.
    """
    source_x = np.asarray(source_features, dtype=np.float64)
    source_y = _as_1d(source_target).astype(np.float64)
    target_x = np.asarray(target_features, dtype=np.float64)
    if source_x.ndim != 2 or target_x.ndim != 2 or source_x.shape[1] != target_x.shape[1]:
        raise ValueError("SpAR requires source and target feature matrices with equal width.")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be between zero and one.")
    prepared = prepare_spar_source(source_x, source_y) if source_prepared is None else source_prepared
    if int(prepared["feature_width"]) != source_x.shape[1]:
        raise ValueError("Prepared SpAR source width does not match target features.")
    singular_source = np.asarray(prepared["singular_source"], dtype=np.float64)
    vh_source = np.asarray(prepared["vh_source"], dtype=np.float64)
    source_rank = int(prepared["source_rank"])
    source_weight = np.asarray(prepared["source_weight"], dtype=np.float64)
    residual_variance = float(prepared["residual_variance"])
    _u_target, singular_target, vh_target = np.linalg.svd(target_x, full_matrices=False)

    correlations = vh_source @ vh_target.T
    eigen_ratios = (1.0 / np.square(singular_source))[:, None] * np.square(singular_target)[None, :]
    direction_variance = np.sum(np.square(correlations) * eigen_ratios, axis=0) * residual_variance
    direction_signal = ((vh_target @ source_weight) * singular_target) ** 2
    threshold = chi2.ppf(float(confidence), 1) * direction_variance
    remove = direction_signal <= threshold
    removed_vectors = vh_target[remove]
    projected_weight = source_weight.copy()
    if len(removed_vectors):
        projected_weight -= (removed_vectors @ source_weight) @ removed_vectors
    parameters: dict[str, Any] = {
        "confidence": float(confidence),
        "source_rank": source_rank,
        "target_rank": int(np.linalg.matrix_rank(target_x)),
        "retained_directions": int(np.sum(~remove)),
        "removed_directions": int(np.sum(remove)),
        "residual_variance": residual_variance,
        "direction_signal": direction_signal.tolist(),
        "chi2_threshold": threshold.tolist(),
        "projected_weight": projected_weight.tolist(),
        "source_ols_weight": source_weight.tolist(),
    }
    return target_x @ projected_weight, target_x @ source_weight, parameters


def spar_predictions(method, source, latent, prefix, scored, prepared, fits):
    """Share the source fit and each unlabelled target fit within a fold."""
    transductive = method == "spar_transductive"
    scope = np.arange(len(latent)) if transductive else prefix
    key = "all" if transductive else tuple(prefix)
    if key not in fits:
        _, _, fits[key] = fit_spar(source["latent"], source["target"], latent[scope],
                                   confidence=0.99, source_prepared=prepared)
    parameters = fits[key].copy()
    projected = np.asarray(parameters.pop("projected_weight"))
    ols = np.asarray(parameters.pop("source_ols_weight"))
    parameters.update(target_scope="all_stroop_covariates" if transductive else "unlabelled_prefix_only",
                      target_scope_windows=len(scope), target_labels_read=0)
    return [
        (method, latent[scored] @ projected, parameters),
        (f"{method}_ols_control", latent[scored] @ ols, {**parameters, "control": "unprojected_source_ols"}),
    ]


def adaptation_predictions(
    method: str,
    source_train: dict[str, Any],
    source_validation: dict[str, Any],
    target_cache: dict[str, Any],
    calibration: np.ndarray,
    scored: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any], str | None]:
    native = target_cache["prediction"]
    target = target_cache["target"]
    latent = target_cache["latent"]
    if method == "frozen_control":
        return native[scored], {}, None
    if method in {"prefix_mean", "prefix_median"}:
        baseline = np.mean if method == "prefix_mean" else np.median
        value = float(baseline(target[calibration]))
        return np.full(len(scored), value), {"value": value}, None
    if method == "bias":
        offset = float(np.mean(target[calibration] - native[calibration]))
        return native[scored] + offset, {"bias": offset}, None
    if method == "affine":
        result = fit_affine(native[calibration], target[calibration])
        slope = float(result.parameters["affine_a"])
        intercept = float(result.parameters["affine_b"])
        return slope * native[scored] + intercept, result.parameters, None
    if method == "isotonic":
        if np.unique(native[calibration]).size < 2 or np.unique(target[calibration]).size < 2:
            return None, {}, "degenerate_isotonic_fit"
        isotonic = IsotonicRegression(increasing=True, out_of_bounds="clip")
        isotonic.fit(native[calibration], target[calibration])
        return isotonic.predict(native[scored]), {
            "x_thresholds": isotonic.X_thresholds_.tolist(),
            "y_thresholds": isotonic.y_thresholds_.tolist(),
        }, None
    if method == "last_layer_ridge":
        alpha_values = (
            np.asarray([source_train["_selected_ridge_alpha"]], dtype=float)
            if "_selected_ridge_alpha" in source_train
            else RIDGE_ALPHAS
        )
        result = fit_source_selected_ridge(
            source_train["latent"], source_train["target"],
            source_validation["latent"], source_validation["target"],
            latent[calibration], target[calibration], latent[scored], alphas=alpha_values,
        )
        source_train["_selected_ridge_alpha"] = float(result.parameters["ridge_alpha"])
        return result.prediction, result.parameters, None
    raise ValueError(f"Unsupported labelled calibration method {method!r}.")
