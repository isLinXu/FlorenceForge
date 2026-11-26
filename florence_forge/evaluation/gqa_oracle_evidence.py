"""Compatibility alias for ``florence_forge.evaluation.gqa.oracle_evidence``."""

import sys as _sys
from .gqa import oracle_evidence as _impl

_sys.modules[__name__] = _impl
