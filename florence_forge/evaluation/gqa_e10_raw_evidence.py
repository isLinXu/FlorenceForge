"""Compatibility alias for ``florence_forge.evaluation.gqa.e10_raw_evidence``."""

import sys as _sys
from .gqa import e10_raw_evidence as _impl

_sys.modules[__name__] = _impl
