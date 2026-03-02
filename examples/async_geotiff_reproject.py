"""Example: async-geotiff read() -> warp_rs.reproject().

This assumes pixels are already fetched/decoded into memory by async-geotiff.
"""

from __future__ import annotations

import asyncio

from affine import Affine
from async_geotiff import GeoTIFF
from obstore.store import LocalStore
from pyproj import CRS, Transformer

import warp_rs
from warp_rs import Resample


def bounds_from_affine(
    width: int, height: int, affine: Affine
) -> tuple[float, float, float, float]:
    corners = [
        affine * (0, 0),
        affine * (width, 0),
        affine * (0, height),
        affine * (width, height),
    ]
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    return min(xs), min(ys), max(xs), max(ys)


def target_grid_3857(
    src_width: int,
    src_height: int,
    src_affine: Affine,
    src_crs: CRS,
    dst_crs: CRS,
) -> Affine:
    left, bottom, right, top = bounds_from_affine(src_width, src_height, src_affine)
    tx = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs, ys = tx.transform([left, right, left, right], [bottom, bottom, top, top])

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dst_width = src_width
    dst_height = src_height
    px_w = (max_x - min_x) / dst_width
    px_h = (max_y - min_y) / dst_height

    # north-up affine in target CRS
    dst_affine = Affine(px_w, 0.0, min_x, 0.0, -px_h, max_y)
    return dst_affine


async def main() -> None:
    store = LocalStore("..")
    geotiff = await GeoTIFF.open("TCI.tif", store=store)
    arr = await geotiff.read()

    src_affine = arr.transform
    src_crs = arr.crs
    dst_crs = CRS.from_epsg(3857)
    dst_affine = target_grid_3857(arr.width, arr.height, src_affine, src_crs, dst_crs)

    out = warp_rs.reproject(
        arr.data,
        src_affine,
        dst_affine,
        arr.width,
        arr.height,
        src_crs=src_crs,
        dst_crs=dst_crs,
        resample=Resample.BILINEAR,
        src_nodata=arr.nodata,
        working=None,
    )

    print("input:", arr.data.shape, arr.data.dtype, src_crs.to_string())
    print("output:", out.shape, out.dtype, dst_crs.to_string())


if __name__ == "__main__":
    asyncio.run(main())
