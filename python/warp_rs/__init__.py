"""Python bindings for warp-rs reprojection/resampling."""

from __future__ import annotations

from enum import Enum
from typing import TypeAlias, TypeVar, cast

import numpy as np
import numpy.typing as npt
from affine import Affine
from pyproj import CRS

from ._warp_rs import reproject as _reproject

_Scalar = TypeVar("_Scalar", bound=np.generic)
AffineCoeffs: TypeAlias = tuple[float, float, float, float, float, float]


class Resample(str, Enum):
    """Resampling algorithms supported by :func:`reproject`.

    Attributes
    ----------
    NEAREST
        Nearest-neighbor sampling.
    BILINEAR
        Bilinear interpolation over the 2x2 neighborhood.
    CUBIC
        Cubic interpolation over the 4x4 neighborhood.
    AVERAGE
        Mean of valid contributors in the local support.
    SUM
        Sum of valid contributors in the local support.
    """

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    CUBIC = "cubic"
    AVERAGE = "average"
    SUM = "sum"


WorkingDType: TypeAlias = (
    type[np.float32] | type[np.float64] | np.dtype[np.float32] | np.dtype[np.float64]
)
"""Working precision selector for interpolation/statistical accumulation.

`None` maps to automatic precision selection.
"""


def _normalize_working_dtype(working: WorkingDType | None) -> str:
    if working is None:
        return "auto"

    dtype = np.dtype(working)
    if dtype == np.dtype(np.float32):
        return "float32"
    if dtype == np.dtype(np.float64):
        return "float64"
    raise TypeError(
        "working must be None, np.float32, np.float64, np.dtype('float32'), or np.dtype('float64')"
    )


def _affine_coeffs(value: Affine, name: str) -> AffineCoeffs:
    if not isinstance(value, Affine):
        raise TypeError(f"{name} must be an affine.Affine")
    return (value.a, value.b, value.c, value.d, value.e, value.f)


def _crs_string(value: CRS | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, CRS):
        raise TypeError(f"{name} must be a pyproj.CRS")
    return value.to_string()


def reproject(
    data: npt.NDArray[_Scalar],
    src_affine: Affine,
    dst_affine: Affine,
    dst_width: int,
    dst_height: int,
    *,
    src_crs: CRS | None = None,
    dst_crs: CRS | None = None,
    resample: Resample | str = Resample.NEAREST,
    src_nodata: float | None = None,
    working: WorkingDType | None = None,
    num_threads: int | None = None,
) -> npt.NDArray[_Scalar]:
    """Reproject and resample an array in ``(bands, height, width)`` order.

    Parameters
    ----------
    data : numpy.ndarray
        Input array with shape ``(bands, height, width)``.
    src_affine : affine.Affine
        Source affine transform.
    dst_affine : affine.Affine
        Destination affine transform.
    dst_width : int
        Destination width in pixels.
    dst_height : int
        Destination height in pixels.
    src_crs : pyproj.CRS, optional
        Source CRS. Must be provided together with ``dst_crs`` for CRS reprojection.
    dst_crs : pyproj.CRS, optional
        Destination CRS. Must be provided together with ``src_crs``.
    resample : Resample or str, default Resample.NEAREST
        Resampling method.
    src_nodata : float, optional
        Source nodata value. Matching source samples are treated as invalid.
    working : numpy dtype, optional
        Working precision for accumulation. Use ``None`` for auto selection,
        or pass ``np.float32`` / ``np.float64`` (or equivalent ``np.dtype``).
    num_threads : int, optional
        Optional per-call Rayon thread count. ``None`` uses the existing
        default/global Rayon configuration.

    Returns
    -------
    numpy.ndarray
        Reprojected array with shape ``(bands, dst_height, dst_width)`` and
        the same dtype as the input array.

    Raises
    ------
    TypeError
        If the input dtype or ``working`` value is unsupported.
    ValueError
        If input shape/arguments are invalid or reprojection fails.
    """
    resample_name = resample.value if isinstance(resample, Resample) else str(resample)
    working_name = _normalize_working_dtype(working)
    src_affine_coeffs = _affine_coeffs(src_affine, "src_affine")
    dst_affine_coeffs = _affine_coeffs(dst_affine, "dst_affine")
    src_crs_value = _crs_string(src_crs, "src_crs")
    dst_crs_value = _crs_string(dst_crs, "dst_crs")

    return cast(
        npt.NDArray[_Scalar],
        _reproject(
            data,
            src_affine_coeffs,
            dst_affine_coeffs,
            dst_width,
            dst_height,
            src_crs=src_crs_value,
            dst_crs=dst_crs_value,
            resample=resample_name,
            src_nodata=src_nodata,
            working=working_name,
            num_threads=num_threads,
        ),
    )


__all__ = [
    "reproject",
    "Resample",
    "WorkingDType",
]
