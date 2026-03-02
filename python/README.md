# warp-rs Python package

From this directory, set up with `uv` and build the extension:

```bash
uv sync --group dev
uv run maturin develop --features extension-module
```

Install optional dependencies needed by the async-geotiff example:

```bash
uv sync --group dev --extra async_geotiff
```

This package exposes:

- `warp_rs.reproject(...)`

Input array shape is `(bands, height, width)`.
Return type is a `numpy.ndarray` with the same dtype as input.
`src_affine` / `dst_affine` accept `affine.Affine`.
`src_crs` / `dst_crs` accept `pyproj.CRS` (or `None` for identity/no CRS transform).
Use `warp_rs.Resample` for resampling, and pass `working=None` (auto) or
`np.float32` / `np.float64`.

Example call (`data` shape must be `(bands, height, width)`):

```python
import warp_rs

out = warp_rs.reproject(
    data,
    src_affine=src_affine,  # affine.Affine
    dst_affine=dst_affine,  # affine.Affine
    dst_width=dst_width,
    dst_height=dst_height,
    src_crs=src_crs,  # pyproj.CRS | None
    dst_crs=dst_crs,  # pyproj.CRS | None
    resample=warp_rs.Resample.BILINEAR,
    src_nodata=None,
    working=None,  # None => auto, or np.float32 / np.float64
)
```

See `../examples/async_geotiff_reproject.py` for an async-geotiff read -> warp flow.
