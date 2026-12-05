"""Analytic single-candidate EI for a Gaussian latent objective posterior."""
import numpy as np
from scipy.special import ndtr


def expected_improvement(mean, std, best, xi=0.0, maximize=True):
    mean, std = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(std, dtype=float))
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
        raise ValueError("Finite means and nonnegative finite standard deviations required")
    if not np.isfinite(best) or not np.isfinite(xi) or xi < 0:
        raise ValueError("Finite incumbent and nonnegative xi required")
    improvement = (mean - best if maximize else best - mean) - xi
    positive = std > 1e-12
    z = np.divide(improvement, std, out=np.zeros_like(mean), where=positive)
    result = improvement * ndtr(z) + std * np.exp(-0.5*z*z) / np.sqrt(2*np.pi)
    return np.maximum(np.where(positive, result, np.maximum(improvement, 0)), 0)
