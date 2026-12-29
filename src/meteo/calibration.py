"""Distribuzioni calibrate (passo 7, S5): EMOS gaussiano o troncato, logistica.

EMOS: valore centrale = a + composita; varianza = c^2 + d^2 · varianza tra i
modelli. I coefficienti minimizzano il CRPS. Con ``use_spread=False`` la
varianza è costante: è il riferimento "ampiezza fissa".
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, ndtr, ndtri

_SQRT_PI = np.sqrt(np.pi)
_MIN_SIGMA = 1e-3


def _phi(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def crps_normal(y, mu, sigma):
    z = (y - mu) / sigma
    return sigma * (z * (2 * ndtr(z) - 1) + 2 * _phi(z) - 1 / _SQRT_PI)


def crps_truncated(y, mu, sigma):
    """Normale troncata a zero (Thorarinsdottir e Gneiting, 2010)."""
    z, r = (y - mu) / sigma, mu / sigma
    p = np.maximum(ndtr(r), 1e-12)
    return sigma / p ** 2 * (z * p * (2 * ndtr(z) + p - 2) + 2 * _phi(z) * p - ndtr(np.sqrt(2) * r) / _SQRT_PI)


def crps(y, mu, sigma, truncated: bool):
    return crps_truncated(y, mu, sigma) if truncated else crps_normal(y, mu, sigma)


def quantile(p: float, mu, sigma, truncated: bool):
    if not truncated:
        return mu + sigma * ndtri(p)
    # Massa sotto zero tolta e ridistribuita.
    upper = ndtr(mu / sigma)
    return np.maximum(mu - sigma * ndtri(np.clip((1 - p) * upper, 1e-300, 1.0)), 0.0)


def spread_parameters(coef: np.ndarray, center, variance):
    a, c, d = coef[..., 0], coef[..., 1], coef[..., 2]
    return center + a, np.sqrt(np.maximum(c ** 2 + d ** 2 * variance, _MIN_SIGMA ** 2))


def fit_emos(y, center, variance, truncated: bool, use_spread: bool, start: np.ndarray | None = None) -> np.ndarray:
    """Coefficienti [a, c, d] che minimizzano il CRPS medio."""
    error = y - center
    if start is None or not np.isfinite(start).all():
        sd = max(float(np.std(error)), 0.05)
        start = np.array([float(error.mean()), sd * (0.7 if use_spread else 1.0), 0.5 if use_spread else 0.0])
    free = 3 if use_spread else 2

    def objective(x):
        coef = np.append(x, 0.0) if free == 2 else x
        mu, sigma = spread_parameters(coef, center, variance)
        value = float(np.mean(crps(y, mu, sigma, truncated)))
        if truncated:
            return value
        z = (y - mu) / sigma
        d_mu = 1 - 2 * ndtr(z)
        d_sigma = (2 * _phi(z) - 1 / _SQRT_PI) / sigma
        grad = [d_mu.mean(), (d_sigma * coef[1]).mean(), (d_sigma * coef[2] * variance).mean()]
        return value, np.array(grad[:free])

    res = minimize(objective, start[:free], jac=not truncated, method="BFGS", options={"gtol": 1e-5})
    x = res.x if np.isfinite(res.fun) else start[:free]
    return np.array([x[0], abs(x[1]), abs(x[2]) if use_spread else 0.0])


def fit_logistic(event, predictors, ridge: float, start: np.ndarray | None = None) -> np.ndarray:
    """Regressione logistica [intercetta, b1, ...] con piccola penalità sui coefficienti."""
    x = np.column_stack([np.ones(len(event)), predictors])
    event = np.asarray(event, float)
    if start is None or not np.isfinite(start).all():
        start = np.zeros(x.shape[1])

    def objective(b):
        eta = x @ b
        value = -np.mean(event * log_expit(eta) + (1 - event) * log_expit(-eta)) + ridge / 2 * np.sum(b[1:] ** 2)
        grad = x.T @ (expit(eta) - event) / len(event) + ridge * np.append(0.0, b[1:])
        return value, grad

    return minimize(objective, start, jac=True, method="BFGS").x


def logistic(coef: np.ndarray, predictors) -> np.ndarray:
    return expit(coef[..., 0] + (coef[..., 1:] * predictors).sum(-1))
