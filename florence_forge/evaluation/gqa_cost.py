"""Compatibility alias for ``florence_forge.evaluation.gqa.cost``."""

import sys as _sys
from .gqa import cost as _impl

_sys.modules[__name__] = _impl
