"""Ideal-sRGB stimulus design and HPE cone-opponent contrast coordinates.

All RGB arguments take linear RGB values, i.e. after decoding sRGB commands.
The sRGB matrix describes the design color space. To obtain HPE amplitudes
for measured display output, pass its LMS values to opponent_contrasts(),
or convert measured XYZ with xyz2lms() first.

The legacy CFVI heuristic remains at the bottom for predecessor-code
compatibility. Use amplitudes() and the fitted model from this paper to
calculate detection estimates.
"""

import numpy as np

# ===== Color matrices =====
# linear sRGB (Rec.709 primaries, D65) -> XYZ
M_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])

# XYZ -> LMS: the Hunt-Pointer-Estevez matrix used in the paper.
M_XYZ_TO_LMS = np.array([
    [ 0.38971,  0.68898, -0.07868],
    [-0.22981,  1.18340,  0.04641],
    [ 0.0,      0.0,      1.0    ],
])

M_RGB2XYZ = M_RGB_TO_XYZ
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)
M_HPE = M_XYZ_TO_LMS
M_LMS2XYZ = np.linalg.inv(M_HPE)
CENTER = np.array([0.4, 0.4, 0.4])


def _triplets(values):
    values = np.asarray(values, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("Expected finite values with a final dimension of three.")
    return values


def lin2xyz(rgb):
    return _triplets(rgb) @ M_RGB2XYZ.T


def xyz2lin(xyz):
    return _triplets(xyz) @ M_XYZ2RGB.T


def xyz2lms(xyz):
    return _triplets(xyz) @ M_HPE.T


def lms2xyz(lms):
    return _triplets(lms) @ M_LMS2XYZ.T


def lin2lms(rgb):
    """Convert linear sRGB to HPE LMS without clipping."""
    return xyz2lms(lin2xyz(rgb))


def lms2lin(lms):
    return xyz2lin(lms2xyz(lms))


LMS0 = lin2lms(CENTER)


def opponent_contrasts(lms_a, lms_b):
    """Return signed (Lum, RG, S) from endpoint LMS values.

    Each cone class is normalized by its own endpoint sum (Michelson
    contrast). The final dimension is ordered (Lum, RG, S).
    """
    lms_a, lms_b = _triplets(lms_a), _triplets(lms_b)
    total = lms_a + lms_b
    if np.any(total <= 0):
        raise ValueError("Cone contrasts require strictly positive mean LMS.")
    c_l, c_m, c_s = np.moveaxis((lms_a - lms_b) / total, -1, 0)
    lum = c_l + c_m
    return np.stack((lum, c_l - c_m, c_s - lum / 2), axis=-1)


def amplitudes(rgb_a, rgb_b):
    """Return the three non-negative HPE amplitudes under ideal sRGB output."""
    return np.abs(opponent_contrasts(lin2lms(rgb_a), lin2lms(rgb_b)))


def decompose(c_add, c_sub):
    """Return signed (Lum, RG, S, dY) for a linear-sRGB endpoint pair.

    The final component is half of the ideal-sRGB XYZ luminance difference.
    No gamut clipping is applied.
    """
    xa, xb = lin2xyz(c_add), lin2xyz(c_sub)
    lum, rg, s = np.moveaxis(opponent_contrasts(xyz2lms(xa), xyz2lms(xb)), -1, 0)
    return lum, rg, s, (xa[..., 1] - xb[..., 1]) / 2


def synth(Lum, RG, S, center=CENTER):
    """Synthesize two linear-sRGB endpoints around the given linear RGB center.

    Lum, RG and S are signed target HPE contrasts. Check both returned
    endpoints with in_srgb() before presenting or encoding them.
    """
    c_l = (Lum + RG) / 2
    c_m = (Lum - RG) / 2
    c_s = S + (c_l + c_m) / 2
    lms0 = lin2lms(center)
    if np.any(lms0 <= 0):
        raise ValueError("The design center must have strictly positive LMS.")
    delta = np.stack(np.broadcast_arrays(c_l, c_m, c_s), axis=-1) * lms0
    return lms2lin(lms0 + delta), lms2lin(lms0 - delta)


def in_srgb(c, tol=1e-6):
    c = _triplets(c)
    return bool(np.all(c >= -tol) and np.all(c <= 1 + tol))


def srgb_codes(linear_rgb):
    """Encode linear RGB, then round to the nearest 8-bit sRGB command.

    This also recovers the 8-bit command from a decoded recorded endpoint.
    """
    linear_rgb = _triplets(linear_rgb)
    if not in_srgb(linear_rgb, tol=1e-8):
        raise ValueError("The endpoint is outside the design sRGB gamut.")
    v = np.clip(linear_rgb, 0, 1)
    encoded = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.rint(255 * encoded).astype(np.uint8)


def framebuffer_codes(linear_rgb):
    """Encode newly synthesized endpoints as in the experiment.

    The stimulus table first rounds linear RGB values to four decimal places,
    followed by sRGB encoding and nearest 8-bit quantization.
    """
    linear_rgb = _triplets(linear_rgb)
    if not in_srgb(linear_rgb, tol=1e-6):
        raise ValueError("The endpoint is outside the design sRGB gamut.")
    return srgb_codes(np.round(np.clip(linear_rgb, 0, 1), 4))


def rgb_to_lms(rgb):
    """Convert linear RGB after clipping, for compatibility with older code."""
    return lin2lms(np.clip(_triplets(rgb), 0.0, 1.0))


# Legacy CFVI functions from the predecessor work. The unnormalized
# LMS differences and heuristic frequency weights are independent of the
# fitted observer model and HPE amplitudes reported in the current paper.
def legacy_opponent_diff(lms_a, lms_b):
    """Legacy unnormalized LMS differences. See opponent_contrasts() for HPE."""
    dL = lms_a[0] - lms_b[0]
    dM = lms_a[1] - lms_b[1]
    dS = lms_a[2] - lms_b[2]
    d_lum = (dL + dM) * 0.5
    d_rg  = dL - dM
    d_by  = dS - (dL + dM) * 0.5
    return d_lum, d_rg, d_by


# Heuristic weighting from the predecessor implementation. Preserved for
# compatibility only; no calibration to the accepted paper is implied.
def legacy_csf_weights(freq_hz):
    """Legacy heuristic frequency weights for the predecessor CFVI."""
    f = float(freq_hz)

    # Achromatic: very gradual falloff. ~1.0 below 10 Hz, ~0.85 at 22.5, ~0.5 at 45.
    w_lum = min(1.0, np.exp(-(f * f) / 2200.0) + 0.10)

    # Red-Green: flat below 4 Hz, exponential decay above.
    # Tuned: W_RG(22.5) ~ 0.40, W_RG(45) ~ 0.05.
    excess = max(0.0, f - 4.0)
    w_rg = max(0.01, np.exp(-(excess * excess) / 380.0))

    # Blue-Yellow: flat below 2 Hz, faster decay above.
    # Tuned: W_BY(22.5) ~ 0.08, W_BY(45) ~ 0.005.
    excess = max(0.0, f - 2.0)
    w_by = max(0.001, np.exp(-(excess * excess) / 175.0))

    return float(w_lum), float(w_rg), float(w_by)


def legacy_cfvi(rgb_add, rgb_sub, freq_hz=22.5, weights=None):
    """
    Legacy heuristic CFVI for a single color pair.

    Retained for compatibility with predecessor code. The current paper
    estimates detection from normalized HPE amplitudes with fitted parameters.

    Parameters
    ----------
    rgb_add, rgb_sub : array_like (3,)
        linear sRGB values (will be clipped to [0,1] to simulate display gamut).
    freq_hz : float
        Flicker cycle frequency (Hz).
    weights : tuple (W_Lum, W_RG, W_BY) or None
        Override legacy CSF weights. If None, uses legacy_csf_weights(freq_hz).

    Returns
    -------
    cfvi_value : float
    contributions : dict with 'lum', 'rg', 'by' (per-channel weighted contributions)
    """
    lms_a = rgb_to_lms(np.asarray(rgb_add, dtype=float))
    lms_b = rgb_to_lms(np.asarray(rgb_sub, dtype=float))

    d_lum, d_rg, d_by = legacy_opponent_diff(lms_a, lms_b)

    if weights is None:
        w_lum, w_rg, w_by = legacy_csf_weights(freq_hz)
    else:
        w_lum, w_rg, w_by = weights

    c_lum = w_lum * d_lum
    c_rg  = w_rg  * d_rg
    c_by  = w_by  * d_by

    cfvi_value = float(np.sqrt(c_lum * c_lum + c_rg * c_rg + c_by * c_by))

    return cfvi_value, {
        'lum': float(c_lum), 'rg': float(c_rg), 'by': float(c_by),
        'd_lum': float(d_lum), 'd_rg': float(d_rg), 'd_by': float(d_by),
        'w_lum': w_lum, 'w_rg': w_rg, 'w_by': w_by,
    }


# Historical import names. New scripts use opponent_contrasts() and amplitudes().
opponent_diff = legacy_opponent_diff
csf_weights = legacy_csf_weights
cfvi = legacy_cfvi


if __name__ == '__main__':
    add, sub = synth(0, .02, .04)
    np.testing.assert_allclose(decompose(add, sub)[:3], [0, .02, .04], atol=1e-12)
    print("HPE synthesis/decomposition self-check passed.")
