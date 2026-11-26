"""Compatibility alias for ``florence_forge.evaluation.gqa.dataset``."""

import sys as _sys
from .gqa import dataset as _impl

_sys.modules[__name__] = _impl
