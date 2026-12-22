import os as _os, sys as _sys
_vf = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', 'examples', 'vision_frontends'))
if _os.path.isdir(_vf) and _vf not in _sys.path:
    _sys.path.insert(0, _vf)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Backwards-compatibility shim for legacy tests calling experimental wrappers
from hvwe.sdk import RightHemisphere as _RH
from hvwe.experimental.sdk_wrappers import ExperimentalFacadeMixin as _ExpMixin
for _m in dir(_ExpMixin):
    if not _m.startswith('_') and not hasattr(_RH, _m):
        setattr(_RH, _m, getattr(_ExpMixin, _m))
