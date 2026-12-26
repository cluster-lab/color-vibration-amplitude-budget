"""Compatibility entry point for the stimulus-generation scripts.

The HPE implementation is shared with the figure scripts in code/share/cfvi.py.
"""
import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[1] / "share" / "cfvi.py"
_spec = importlib.util.spec_from_file_location("_shared_hpe_cfvi", _path)
_impl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_impl)

M_RGB2XYZ = _impl.M_RGB2XYZ
M_XYZ2RGB = _impl.M_XYZ2RGB
M_HPE = _impl.M_HPE
M_LMS2XYZ = _impl.M_LMS2XYZ
M_RGB_TO_XYZ = _impl.M_RGB_TO_XYZ
M_XYZ_TO_LMS = _impl.M_XYZ_TO_LMS
CENTER = _impl.CENTER
LMS0 = _impl.LMS0
lin2xyz = _impl.lin2xyz
xyz2lin = _impl.xyz2lin
xyz2lms = _impl.xyz2lms
lms2xyz = _impl.lms2xyz
lin2lms = _impl.lin2lms
lms2lin = _impl.lms2lin
opponent_contrasts = _impl.opponent_contrasts
amplitudes = _impl.amplitudes
decompose = _impl.decompose
synth = _impl.synth
in_srgb = _impl.in_srgb
srgb_codes = _impl.srgb_codes
framebuffer_codes = _impl.framebuffer_codes
rgb_to_lms = _impl.rgb_to_lms


if __name__ == "__main__":
    add, sub = synth(0.0, 0.02, 0.04)
    np.testing.assert_allclose(decompose(add, sub)[:3], [0.0, 0.02, 0.04], atol=1e-12)
    print("HPE synthesis/decomposition self-check passed.")
