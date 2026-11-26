"""Compatibility alias for ``florence_forge.evaluation.gqa.conditions``."""

import sys as _sys
from .gqa import conditions as _impl

_sys.modules[__name__] = _impl
