"""Compatibility alias for ``florence_forge.evaluation.gqa.answer_interface``."""

import sys as _sys
from .gqa import answer_interface as _impl

_sys.modules[__name__] = _impl
