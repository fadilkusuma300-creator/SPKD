"""Probability calibration utilities for Teacher and Student models.

Follows Section 3.2 of the manuscript:
- Teacher calibration: fixed temperature T=1.5 with scalar bias b^T estimated on
  temporally valid C-block OOF predictions via L-BFGS-B with exact analytical gradient:
      q_i^T = sigmoid(logit(p_i^T) / T + b^T)
- Student calibration: independent logistic (Platt) calibration estimated on student OOF
  predictions available prior to the outer evaluation window:
      q_i^S = sigmoid(a^S * logit(p_i^S) + b^S)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


EPS = 1e-6


def safe_logit(probs: np.ndarray) -> np.ndarray:
    """Numerically stable logit transform."""
    clipped = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    return logit(clipped)


def _binary_nll(logits: np.ndarray, y: np.ndarray) -> float:
    """Exact, overflow-safe binary negative log-likelihood matching expit(z) - y gradient."""
    z = np.asarray(logits, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    return float(np.mean(np.logaddexp(0.0, z) - y_arr * z))


class TeacherBiasCalibrator:
    """Temperature-scaled bias calibrator for binary Teacher probabilities."""

    def __init__(self, temperature: float = 1.5, l2_reg: float = 1e-6) -> None:
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.temperature = float(temperature)
        self.l2_reg = float(l2_reg)
        self.bias: float = 0.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TeacherBiasCalibrator":
        y_arr = np.asarray(y, dtype=float)
        scaled_logits = safe_logit(probs) / self.temperature

        if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
            self.bias = 0.0
            return self

        def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = float(params[0])
            z = scaled_logits + b
            p = expit(z)
            loss = _binary_nll(z, y_arr) + self.l2_reg * (b ** 2)
            grad = float(np.mean(p - y_arr)) + 2.0 * self.l2_reg * b
            return loss, np.array([grad], dtype=float)

        res = minimize(
            objective_and_grad,
            x0=np.array([0.0]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-10.0, 10.0)],
        )
        if np.all(np.isfinite(res.x)):
            self.bias = float(res.x[0])
        else:
            self.bias = 0.0
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        scaled_logits = safe_logit(probs) / self.temperature + self.bias
        return np.asarray(expit(scaled_logits), dtype=float)


class StudentLogisticCalibrator:
    """Independent logistic (Platt) calibrator for Student probabilities."""

    def __init__(self, l2_reg: float = 1e-4) -> None:
        self.l2_reg = float(l2_reg)
        self.slope: float = 1.0
        self.intercept: float = 0.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "StudentLogisticCalibrator":
        y_arr = np.asarray(y, dtype=float)
        raw_logits = safe_logit(probs)

        if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
            self.slope = 1.0
            self.intercept = 0.0
            return self

        def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = float(params[0]), float(params[1])
            z = a * raw_logits + b
            p = expit(z)
            diff = p - y_arr
            loss = _binary_nll(z, y_arr) + self.l2_reg * ((a - 1.0) ** 2 + b ** 2)
            grad_a = float(np.mean(diff * raw_logits)) + 2.0 * self.l2_reg * (a - 1.0)
            grad_b = float(np.mean(diff)) + 2.0 * self.l2_reg * b
            return loss, np.array([grad_a, grad_b], dtype=float)

        res = minimize(
            objective_and_grad,
            x0=np.array([1.0, 0.0]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-3, 10.0), (-10.0, 10.0)],
        )
        if np.all(np.isfinite(res.x)):
            self.slope = float(res.x[0])
            self.intercept = float(res.x[1])
        else:
            self.slope = 1.0
            self.intercept = 0.0
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = self.slope * safe_logit(probs) + self.intercept
        return np.asarray(expit(logits), dtype=float)


def multiclass_temperature_scale(probs: np.ndarray, temperature: float = 1.5) -> np.ndarray:
    """Apply temperature scaling to a C-class probability matrix."""
    clipped = np.clip(np.asarray(probs, dtype=float), EPS, 1.0)
    log_p = np.log(clipped) / float(temperature)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p, axis=1, keepdims=True)
