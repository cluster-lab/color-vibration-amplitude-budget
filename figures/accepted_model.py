"""Public, condition-independent forward model and fixed accepted fit.

The calibration maps linear-sRGB commands to estimated XYZ emitted under the
experiment's P3-input device setting. This is the measured-primary/tone
approximation described in the accepted paper. Inputs are continuous commands;
apply framebuffer quantization before passing recorded experiment endpoints.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit, logsumexp

from _paths import conditions, load_json
from cfvi import M_RGB_TO_XYZ, M_HPE, opponent_contrasts

MODEL = load_json("accepted_model.json")
CALIBRATION = MODEL["calibration"]
THETA = np.array(MODEL["theta"])
THETA_A = np.array(MODEL["theta_a"])
THETA_DKL = np.array(MODEL["dkl"]["theta"])
HPE = np.array(CALIBRATION["HPE"])
RGB_TO_XYZ = np.array(CALIBRATION["ideal_sRGB_XYZ"])
np.testing.assert_array_equal(HPE, M_HPE)
np.testing.assert_array_equal(RGB_TO_XYZ, M_RGB_TO_XYZ)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
BLACK = np.array(CALIBRATION["black_XYZ"])
PRIMARIES = np.array(CALIBRATION["primary_matrix_XYZ"])
TONE_X = np.array(CALIBRATION["tone_input_linear"])
TONE_Y = np.array(CALIBRATION["tone_output_normalized_Y"])
GH_NODES, GH_WEIGHTS = np.polynomial.hermite.hermgauss(101)


def rows(system=None):
    """Pooled condition records, optionally from System A, B or C only."""
    return conditions(system)


def output_xyz(rgb):
    """Estimated XYZ from linear-sRGB commands in [0,1]."""
    x = np.asarray(rgb, dtype=float)
    if x.ndim == 0 or x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite RGB triples")
    if np.any((x < -1e-9) | (x > 1 + 1e-9)):
        raise ValueError("Linear-sRGB commands must be in [0,1]")
    # Match the measured-primary/tone forward model's additive order.
    xyz = np.broadcast_to(BLACK, x.shape).copy()
    for j in range(3):
        fraction = np.interp(x[..., j], TONE_X, TONE_Y[j])
        xyz += fraction[..., None] * PRIMARIES[:, j]
    return xyz


def components(rgb_plus, rgb_minus, absolute=True):
    """Estimated HPE cone-wise contrasts of two linear command colors."""
    lp = output_xyz(rgb_plus) @ HPE.T
    lm = output_xyz(rgb_minus) @ HPE.T
    amplitudes = opponent_contrasts(lp, lm)
    return np.abs(amplitudes) if absolute else amplitudes


def visibility(amplitudes, theta=THETA):
    """Weighted Minkowski sum from nonnegative component amplitudes."""
    a = np.asarray(amplitudes, dtype=float)
    if a.ndim == 0 or a.shape[-1] != 3 or not np.isfinite(a).all():
        raise ValueError("Expected finite HPE amplitude triples")
    if np.any(a < -1e-12):
        raise ValueError("Component amplitudes must be nonnegative")
    zero = np.all(a <= 0, axis=-1)
    a = np.maximum(a, 1e-300)
    k = np.exp(theta[8])
    result = np.exp(logsumexp(k * (np.log(a) + np.array([0., theta[6], theta[7]])), axis=-1) / k)
    return np.where(zero, 0.0, result)


def probability(amplitudes, theta=THETA, system=2):
    """Predicted detection, marginalized over the observer random intercept."""
    eta = theta[system] + np.exp(theta[system + 3]) * visibility(amplitudes, theta)
    flat = np.asarray(eta).reshape(-1)
    offsets = np.sqrt(2) * np.exp(theta[9]) * GH_NODES
    out = np.empty(len(flat))
    for i in range(0, len(flat), 8192):
        out[i:i+8192] = (expit(flat[i:i+8192, None] + offsets) * GH_WEIGHTS).sum(axis=1) / np.sqrt(np.pi)
    return np.clip(out.reshape(np.asarray(eta).shape), 0, 1)


def nominal_pair(center, axis, amplitude):
    """Ideal sRGB/HPE stimulus construction, before quantization."""
    vector = np.zeros(3)
    vector[("Lum", "RG", "S").index(axis)] = amplitude
    lum, rg, s = vector
    cone_contrast = np.array([(lum + rg)/2, (lum - rg)/2, s + lum/2])
    # The continuous geometry plots use the accepted analysis's combined
    # matrix solve, preserving the floating-point gamut boundary tests.
    matrix = HPE @ RGB_TO_XYZ
    base_cones = matrix @ np.asarray(center)
    return np.array([np.linalg.solve(matrix, base_cones * (1 + sign * cone_contrast))
                     for sign in (1, -1)])


def rate_from_v(v, theta, system, mode="observer_marginal"):
    v = np.asarray(v, dtype=float)
    if not np.isfinite(v).all() or np.any(v < -1e-12):
        raise ValueError("Expected finite nonnegative visibility")
    v = np.maximum(v, 0)
    eta = theta[system] + np.exp(theta[system + 3]) * np.asarray(v)
    if mode == "conditional_u0":
        return expit(eta)
    if mode != "observer_marginal":
        raise ValueError("Unknown prediction mode")
    result = expit(np.asarray(eta)[..., None] + np.sqrt(2) * np.exp(theta[9]) * GH_NODES) @ (GH_WEIGHTS / np.sqrt(np.pi))
    return np.clip(result, 0, 1)


def v_threshold(target, theta=THETA, system=2, mode="observer_marginal"):
    """Algebraic visibility at a target probability (negative means no solution)."""
    if not 0 < target < 1:
        raise ValueError("target must lie strictly between zero and one")
    if mode == "conditional_u0":
        eta = logit(target)
    elif mode == "observer_marginal":
        sigma = np.exp(theta[9])
        eta = brentq(lambda x: expit(x + np.sqrt(2) * sigma * GH_NODES) @
                      (GH_WEIGHTS / np.sqrt(np.pi)) - target, -40, 40, xtol=1e-13)
    else:
        raise ValueError("Unknown prediction mode")
    return (eta - theta[system]) / np.exp(theta[system + 3])
