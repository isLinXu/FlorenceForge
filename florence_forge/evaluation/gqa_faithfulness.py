"""Compatibility alias for ``florence_forge.evaluation.gqa.faithfulness``."""

import sys as _sys
from .gqa import faithfulness as _impl

_sys.modules[__name__] = _impl
