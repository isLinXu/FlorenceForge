"""Compatibility alias for ``florence_forge.evaluation.gqa.comparison``."""

import sys as _sys
from .gqa import comparison as _impl

_sys.modules[__name__] = _impl
