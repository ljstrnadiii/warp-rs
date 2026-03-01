# warp-rs Integration + Ndarray Migration Plan

## Summary
- Align `warp-rs` interfaces with `async-tiff`, `async-geotiff`, and `mosaic-index-core`.
- Migrate toward an `ndarray`-centric internal model with canonical `(bands, height, width)` ordering.
- Expand dtype and resampling support in GDAL-inspired phases.
- Keep architecture open for future kernel-level performance upgrades.

## Current Decisions
- Track sibling repository `main` branches first.
- Break API now on `main` where needed (no long dual-API transition).
- Defer Python bindings for now.
- Start with non-complex dtypes.
- First resampling expansion after baseline: `Cubic`, `Average`, `Sum`.
- Validity phase target: nodata + mask semantics first (alpha later).

## Integration Constraints Observed
- `warp-rs` is currently `f32`-only and uses explicit chunky/planar indexing.
- `mosaic-index-core` currently casts all source arrays to `f32`, which blocks typed output pathways.
- `async-tiff` already exposes rich typed arrays and optional ndarray integration.
- Existing planner/cache abstractions already map well to tiled and planar TIFF layouts.

## Ndarray Performance Context

### Where ndarray helps immediately
- Safer multidimensional semantics (`ArrayView3` / `Array3`) and fewer indexing bugs.
- Better interoperability with existing Rust and Python numerical tooling.
- Reusable axis transforms and views for layout adaptation.

### Where ndarray is not automatically a speedup
- Warp/reprojection is mostly gather/scatter + transform math, not dense GEMM.
- BLAS acceleration generally helps dot/matmul-heavy paths, not irregular sampling loops.

### ndarray feature-flag strategy for this crate
- `ndarray` base integration: enabled for core array abstractions.
- `ndarray/rayon`: useful when using ndarray parallel iterators.
- `ndarray/matrixmultiply-threading`: only useful for heavy matrixmultiply usage; can oversubscribe if combined with Rayon in hot paths.
- `ndarray/blas`: opt-in only, never default.
  - Requires external BLAS linkage strategy.
  - Best for explicit linear algebra kernels; likely low impact on core warp kernels.
- `ndarray/serde` and `ndarray/approx`: optional utility/testing features.

### Practical performance policy
- Keep canonical contiguous `(B,H,W)` buffers in hot kernels.
- Normalize/adapt layout only at boundaries.
- Prefer explicit kernel loops over generic iterator chains in critical sections.
- Avoid nested threading oversubscription (`Rayon` + BLAS/threaded matmul simultaneously).

## Public API Direction
- Introduce explicit output dtype + working dtype policy (GDAL-like `-ot` / `-wt` split).
- Expand `Resample` enum broadly, with phased implementation and explicit unsupported errors.
- Introduce validity policy controls to support multiband nodata unification behavior.
- Move toward canonical output ordering with adapters for chunky/planar interop.

## Phased Implementation

### Phase 0: Contracts and docs
- Write integration contract for shape/dtype/validity/resampling semantics.
- Document expected behavior against sibling repos and GDAL references.

### Phase 1: Ndarray foundation
- Add ndarray adapters and canonical axis conversion utilities.
- Keep existing behavior working while introducing canonical BHW pathways.

### Phase 2: Dtypes
- Add non-complex dtype surface (`u8/i8/u16/i16/u32/i32/u64/i64/f32/f64/bool`).
- Implement output-vs-working type policy.

### Phase 3: Validity model
- Add nodata + mask model with multiband unification policy options.

### Phase 4: Resampling expansion
- Implement `Cubic`, `Average`, `Sum`.
- Follow with `CubicSpline`, `Lanczos`, and additional statistical modes.

### Phase 5: Test simplification
- Use small deterministic fixtures (including async-tiff fixture set where possible).
- Check in generated GDAL artifacts for parity tests.

### Phase 6: Performance upgrades
- Isolate kernel interfaces for SIMD and alternate execution backends.
- Add benchmark matrix across dtype/resample/validity combinations.

## Test and Acceptance Criteria
- `cargo check` and core tests pass in `warp-rs`.
- ndarray adapters round-trip across chunky/planar correctly.
- New resampling enum variants compile and fail explicitly if unimplemented.
- Bench and examples remain functional for implemented methods.
- Integration smoke tests with sibling repos remain green.
