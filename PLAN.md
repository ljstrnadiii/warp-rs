# warp-rs Integration + Incremental Commit Plan

## Summary
- Align `warp-rs` interfaces with `async-tiff`, `async-geotiff`, and `mosaic-index-core`.
- Move to an `ndarray`-first internal model with canonical `(bands, height, width)` ordering.
- Expand non-complex dtype support and resampling support in strictly separated commits.
- Keep implementation lean and avoid duplicate pathways.

## Current Decisions
- Track sibling repository `main` branches first.
- Backward compatibility is not required for this effort.
- Defer Python bindings for now.
- Start with non-complex dtypes.
- First resampling additions are `Cubic`, `Average`, and `Sum`.
- Keep review slices small and unmixed.
- Use one built-in nodata mode (GDAL-like partial/per-band semantics); no runtime nodata policy toggle.

## Commit Strategy (No Mixed Concerns)
1. Commit order is `ndarray -> dtypes -> resampling`.
2. Dtype commits are by family.
3. Resampling commits are one algorithm per commit.
4. Each commit must pass `cargo check` and `cargo test`.
5. A commit should change one concern only.

## Ndarray Performance Context

### Where ndarray helps
- Safer multidimensional semantics (`ArrayView3` and `Array3`).
- Cleaner canonical data model and fewer indexing bugs.
- Better interop with Rust and Python numeric stacks.

### Where ndarray is not an automatic speedup
- Warp kernels are gather/scatter heavy, not dense matrix multiplication.
- BLAS is usually not the main accelerator for reprojection sampling loops.

### Feature policy
- `ndarray` is core.
- Optional add-ons remain opt-in.
- `ndarray/rayon` for ndarray-side parallel iterators when useful.
- `ndarray/matrixmultiply-threading` only if matrixmultiply-heavy paths are introduced.
- `ndarray/blas` opt-in only.
- `ndarray/serde` and `ndarray/approx` are utility/testing features.

### Practical performance policy
- Canonical contiguous `(B,H,W)` for hot kernels.
- Layout conversion only at boundaries.
- Avoid nested threading oversubscription (`Rayon` plus threaded BLAS/matrixmultiply).

## Public API Direction
- Canonical internal representation is ndarray BHW.
- Boundary adapters remain for chunky and planar interop.
- Introduce output dtype and working dtype policy.
- Expand `Resample` enum with explicit unsupported errors for staged methods.
- Keep nodata handling fixed to a single partial/per-band policy for now.

## Phased Implementation and Commit Map

### Phase 0: Contracts and docs
- Commit scope: planning/docs only.
- Contents:
  - integration contract for shape, dtype, validity, and resampling semantics
  - commit slicing and acceptance gates documented

### Phase 1: Ndarray dependency/core switch
- Commit scope: dependency and feature policy only.
- Contents:
  - make ndarray core
  - keep optional ndarray add-ons
- Rule: no kernel logic changes in this commit.

### Phase 2: Ndarray raster foundation
- Commit scope: raster abstractions only.
- Contents:
  - canonical BHW adapters and constructors
  - lean conversion paths for chunky and planar boundaries
- Rule: no dtype expansion and no new resampling behavior.

### Phase 3: Ndarray-first warp kernel path
- Commit scope: warp implementation only.
- Contents:
  - migrate to one canonical ndarray-driven kernel path
  - remove duplicated layout-specific algorithm implementations where possible
- Rule: preserve behavior for currently implemented methods (`Nearest`, `Bilinear`).

### Phase 4: Dtype scaffolding
- Commit scope: dtype API surface and conversion policy only.
- Contents:
  - dtype descriptors
  - output dtype vs working dtype policy
- Rule: no new dtype families fully enabled yet.

### Phase 5: Integer dtype family
- Commit scope: integer dtypes only.
- Contents:
  - `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`
  - conversion tests and edge-case handling

### Phase 6: Floating dtype family
- Commit scope: floating dtypes only.
- Contents:
  - `f32`, `f64`
  - precision behavior and conversion tests

### Phase 7: Bool dtype
- Commit scope: bool dtype only.
- Contents:
  - `bool` support and explicit behavior docs/tests

### Phase 8: Resampling scaffolding
- Commit scope: enum and explicit unsupported behavior only.
- Contents:
  - declare staged resamplers
  - planner support radius placeholders
  - `UnsupportedResample` error path
- Rule: no new algorithm kernels yet.

### Phase 9: Cubic
- Commit scope: `Cubic` implementation only.
- Contents:
  - kernel logic and algorithm-specific tests

### Phase 10: Average
- Commit scope: `Average` implementation only.
- Contents:
  - kernel logic and algorithm-specific tests

### Phase 11: Sum
- Commit scope: `Sum` implementation only.
- Contents:
  - kernel logic and algorithm-specific tests

### Phase 12+: Additional resamplers
- Commit scope: one algorithm per commit.
- Candidates:
  - `CubicSpline`
  - `Lanczos`
  - additional statistical modes

### Phase 13: E2E test simplification
- Commit scope: tests/fixtures only.
- Contents:
  - small deterministic fixtures
  - simpler harness
  - optional GDAL parity artifacts

### Phase 14: Performance upgrades
- Commit scope: performance infrastructure only.
- Contents:
  - kernel interface seams for SIMD or backend swaps
  - benchmark matrix by dtype, resampler, and validity mode

## Test and Acceptance Criteria
- `cargo check` and `cargo test` pass at every phase.
- ndarray adapters round-trip correctly across chunky and planar boundaries.
- dtype phases include conversion and nodata behavior tests.
- resampling phases include per-algorithm correctness and nodata policy tests.
- no commit mixes ndarray core migration, dtype expansion, and new resampling behavior together.
