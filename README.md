# warp-rs

A focused Rust crate for raster reprojection and resampling with explicit control over memory layout, parallel execution, and I/O planning.


> Warning: This project is 99% AI-generated and is being used as a project to learn Rust.



## What This Crate Does

`warp-rs` takes source raster pixels and maps them into a destination grid using:

- affine transforms between pixel and world coordinates
- optional CRS transforms (via feature-gated PROJ)
- resampling (`Nearest`, `Bilinear`, `Cubic`, `Average`, `Sum`)
- nodata-aware sampling

The core path is destination-driven: each destination pixel is mapped back to source space, then sampled.

## Current Scope

- primitive numeric and boolean raster values (`u8/i8/u16/i16/u32/i32/u64/i64/f32/f64/bool`)
- 2D raster geometry with optional multi-band data
- source layouts:
  - chunky (pixel interleaved: `[y][x][band]`)
  - planar (band planes: `[band][y][x]`)
- output layout preservation:
  - chunky in -> chunky out
  - planar in -> planar out

## Key APIs

- Reprojection and sampling:
  - `reproject(...)`
  - `Resample::{Nearest, Bilinear, Cubic, Average, Sum}`
- Grid and transforms:
  - `GridSpec`
  - `Affine2D`
  - `CoordinateTransform`
  - `IdentityTransform`
  - `ProjTransform` (when `proj` feature enabled)
- Raster containers:
  - `RasterView` (borrowed, zero-copy source view)
  - `RasterOwned` (owned output)
  - `RasterLayout::{Chunky, Planar}`
- Planning/caching helpers:
  - `plan_reproject_work(...)`
  - `collect_source_tile_cache_keys(...)`
  - `SourceTiling`, `SourceTileLayout`, `SourceTileCacheKey`

## Parallelism Model

`warp-rs` parallelizes writes into disjoint mutable chunks using Rayon:

- chunky output: row chunks
- planar output: band-plane chunks

This keeps writes lock-free while allowing both layouts to be supported without forcing a layout conversion.

## Zero-Copy Behavior

Source setup is zero-copy via `RasterView`:

- `RasterView::try_new_chunky(...)`
- `RasterView::try_new_planar(...)`

Both constructors borrow `&[f32]`; no source buffer copy is required.
Both constructors borrow `&[T]`; no source buffer copy is required.

Output is newly computed into `RasterOwned` (as expected for warping), and now preserves the source layout.

## Planner and Tiled I/O

`plan_reproject_work(...)` computes destination work tiles plus conservative source windows, so upstream readers can prefetch/cache only needed source tiles.

`SourceTileLayout` mirrors common TIFF organization:

- chunky tile addressing: `(tile_x, tile_y)`
- planar tile addressing: `(band, tile_x, tile_y)`

This is intended to integrate cleanly with tile fetch/decode layers (for example async TIFF readers).

## Feature Flags

- default: no PROJ dependency
- `proj`: enables `ProjTransform` via optional `proj` crate
- `e2e-tiff`: enables local `async-tiff` E2E example (`TCI.tif` read/decode + warp)

Python bindings are packaged as a separate crate under `python/`.

## Python Bindings

See [`python/README.md`](python/README.md) for setup and usage.

## Benchmarks

Run Criterion benchmarks (dtype x validity x resample matrix) for a moderate `3 x 1024 x 1024` raster from `EPSG:4326` to `EPSG:3857`:

```bash
cargo bench --features proj
```

Run a large one-shot reprojection benchmark example for `10 x 10000 x 10000`:

```bash
cargo run --release --features proj --example bench_large_4326_3857
```

Run an end-to-end local GeoTIFF read/decode + warp example using `async-tiff`:

```bash
cargo run --release --features e2e-tiff --example e2e_async_tiff_tci -- TCI.tif
```

To cap destination output size for faster iteration, set `WARP_E2E_MAX_DIM` (for example `512`).

## Development TODOs

1. Add integration tests with `async-tiff`:
   - verify tiled fetch/decode + warp pipeline end-to-end
   - verify both chunky and planar source paths
2. Add GeoTIFF fixtures for tests:
   - small curated fixtures covering CRS transforms, nodata, edge tiles, and multi-band
   - include both aligned and unaligned tile boundaries
3. Add benchmarks:
   - nearest vs bilinear
   - chunky vs planar
   - scaling across tile sizes and thread counts
4. Add GDAL parity tests without GDAL runtime dependencies:
   - generate expected outputs offline with GDAL
   - check in expected output artifacts
   - compare `warp-rs` output against checked-in artifacts in CI
   - avoid linking to `gdal` crate during test runs

## Status

Core warp behavior, layout-aware indexing, layout-preserving output, planner utilities, and unit tests are in place. The next milestone is integration and performance validation against external reference outputs.
