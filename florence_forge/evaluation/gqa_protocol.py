"""Compatibility alias for ``florence_forge.evaluation.gqa.protocol``."""

import sys as _sys
from .gqa import protocol as _impl

_sys.modules[__name__] = _impl
