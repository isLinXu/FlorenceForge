"""Compatibility alias for ``florence_forge.evaluation.gqa.cost_instrumentation``."""

import sys as _sys
from .gqa import cost_instrumentation as _impl

_sys.modules[__name__] = _impl
