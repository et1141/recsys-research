"""NumPy 2 compatibility for RecBole 1.2.x.

Call `apply_numpy2_compat()` before importing any `recbole` module.
"""

import warnings

import numpy as np


def apply_numpy2_compat() -> None:
    """Restore the NumPy 1.x aliases that RecBole's `Config` still assigns.

    RecBole runs assignments such as `np.float = np.float_`. NumPy 2 removed
    `np.float_`, `np.complex_`, and `np.unicode_`, so these lines crash unless
    the aliases exist.
    """
    restorations = {
        "float_": np.float64,
        "complex_": np.complex128,
        "unicode_": str,
    }
    for name, value in restorations.items():
        if not hasattr(np, name):
            setattr(np, name, value)

    warnings.filterwarnings(
        "ignore",
        message=r".*np\.(bool|int|float|complex|object|str).*",
        category=FutureWarning,
    )
