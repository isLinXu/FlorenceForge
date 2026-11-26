"""Compatibility alias for ``florence_forge.evaluation.gqa.e10_semantics``."""

import sys as _sys
from .gqa import e10_semantics as _impl

_sys.modules[__name__] = _impl
