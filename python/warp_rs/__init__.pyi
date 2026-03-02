from enum import Enum
from typing import TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
from affine import Affine
from pyproj import CRS

_Scalar = TypeVar("_Scalar", bound=np.generic)

WorkingDType: TypeAlias = (
    type[np.float32] | type[np.float64] | np.dtype[np.float32] | np.dtype[np.float64]
)

class Resample(str, Enum):
    NEAREST = "nearest"
    BILINEAR = "bilinear"
    CUBIC = "cubic"
    AVERAGE = "average"
    SUM = "sum"

def reproject(
    data: npt.NDArray[_Scalar],
    src_affine: Affine,
    dst_affine: Affine,
    dst_width: int,
    dst_height: int,
    *,
    src_crs: CRS | None = ...,
    dst_crs: CRS | None = ...,
    resample: Resample | str = ...,
    src_nodata: float | None = ...,
    working: WorkingDType | None = ...,
    num_threads: int | None = ...,
) -> npt.NDArray[_Scalar]: ...
