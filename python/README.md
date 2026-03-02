# warp-rs Python package
A python package built from the Rust `warp-rs` library, using `maturin` and `pyo3`. The package provides a Python interface to the core reprojection functionality of `warp-rs`, allowing users to perform geospatial reprojection operations in Python.


## Quick Start
From this directory, set up with `uv` and build the extension:

```bash
uv sync --group dev
uv run maturin develop --features extension-module
```

Install optional dependencies needed by the async-geotiff example:

```bash
uv sync --group dev --extra async_geotiff
```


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
    num_threads=None,
)
```

See `../examples/async_geotiff_reproject.py` for an async-geotiff read -> warp flow.
