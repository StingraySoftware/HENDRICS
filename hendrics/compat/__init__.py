from .compatibility import (
    HAS_NUMBA,
    float32,
    float64,
    int32,
    int64,
    njit,
    prange,
    vectorize,
)
from .stingray_io import patch_stingray_io

patch_stingray_io()
