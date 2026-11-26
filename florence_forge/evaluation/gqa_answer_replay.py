"""Compatibility alias for ``florence_forge.evaluation.gqa.answer_replay``."""

import sys as _sys
from .gqa import answer_replay as _impl

_sys.modules[__name__] = _impl
