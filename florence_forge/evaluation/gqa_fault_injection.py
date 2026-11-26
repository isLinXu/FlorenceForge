"""Compatibility alias for ``florence_forge.evaluation.gqa.fault_injection``."""

import sys as _sys
from .gqa import fault_injection as _impl

_sys.modules[__name__] = _impl
