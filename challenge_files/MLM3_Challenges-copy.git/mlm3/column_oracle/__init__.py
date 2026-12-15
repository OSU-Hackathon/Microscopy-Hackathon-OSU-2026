"""The hidden as-built Titan column (challenge 2.4): EDMORE's tem_twin3.column_oracle, re-exported.

The same column is the TEM twin's free lens control (AutoScript configuration call ``twin.column``)."""
from mlm3 import edmore as _edmore

_edmore.setup()
from tem_twin3.column_oracle import *  # noqa: E402,F401,F403
from tem_twin3 import column_oracle as _impl  # noqa: E402

__all__ = list(getattr(_impl, "__all__", [k for k in vars(_impl) if not k.startswith("_")]))
globals().update({k: getattr(_impl, k) for k in __all__})
