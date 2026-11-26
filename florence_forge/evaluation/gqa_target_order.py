"""Compatibility alias for ``florence_forge.evaluation.gqa.target_order``."""

import sys as _sys
from .gqa import target_order as _impl

_sys.modules[__name__] = _impl
