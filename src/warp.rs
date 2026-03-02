use ndarray::ArrayView3;
use rayon::prelude::*;

use crate::{
    CoordinateTransform, DType, GridSpec, Pixel, RasterOwned, RasterView, WarpError, WorkingType,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    Nearest,
    Bilinear,
    Cubic,
    Average,
    Sum,
}

impl Resample {
    /// Currently implemented resampling methods.
    pub const ALL: [Self; 5] = [
        Self::Nearest,
        Self::Bilinear,
        Self::Cubic,
        Self::Average,
        Self::Sum,
    ];

    /// Declared resampling methods, including staged/unimplemented variants.
    pub const ALL_DECLARED: [Self; 5] = [
        Self::Nearest,
        Self::Bilinear,
        Self::Cubic,
        Self::Average,
        Self::Sum,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "Nearest",
            Self::Bilinear => "Bilinear",
            Self::Cubic => "Cubic",
            Self::Average => "Average",
            Self::Sum => "Sum",
        }
    }
}

impl std::fmt::Display for Resample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reproject and resample a source raster into a destination grid.
///
/// This is destination-driven:
/// 1. destination pixel -> destination world (dst affine)
/// 2. destination world -> source world (coordinate transform)
/// 3. source world -> source pixel (inverse src affine)
/// 4. sample source pixels (nearest or bilinear)
///
/// Nodata handling follows a partial/per-band model: each destination band is
/// computed from valid contributors for that band, and missing contributors are skipped.
///
/// `working` controls accumulator precision used by resamplers.
/// When `working` is `None`/`Auto`:
/// - `Nearest` uses input precision (`f64` inputs keep `f64`, otherwise `f32`)
/// - interpolating/statistical resamplers use `f32` working precision by default
pub fn reproject<T: Pixel>(
    src: RasterView<'_, T>,
    src_grid: &GridSpec,
    dst_grid: &GridSpec,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
    src_nodata: Option<T>,
    working: Option<WorkingType>,
) -> Result<RasterOwned<T>, WarpError> {
    let src_bhw = src.as_ndarray_bhw();
    let bands = src_bhw.dim().0;

    let inv_src_affine = src_grid
        .affine
        .inverse()
        .ok_or(WarpError::NonInvertibleSourceAffine)?;
    if bands == 0 {
        return Ok(RasterOwned::from_filled_with_layout(
            dst_grid.width,
            dst_grid.height,
            0,
            T::default_fill(),
            src.layout(),
        ));
    }

    let fill = src_nodata.unwrap_or_else(T::default_fill);
    let mut out_bhw = vec![
        fill;
        dst_grid
            .width
            .saturating_mul(dst_grid.height)
            .saturating_mul(bands)
    ];

    match resolve_working::<T>(resample, working) {
        ResolvedWorking::F32 => reproject_planar_out::<T, f32>(
            src_bhw,
            dst_grid,
            resample,
            dst_to_src,
            src_nodata,
            inv_src_affine,
            fill,
            &mut out_bhw,
        ),
        ResolvedWorking::F64 => reproject_planar_out::<T, f64>(
            src_bhw,
            dst_grid,
            resample,
            dst_to_src,
            src_nodata,
            inv_src_affine,
            fill,
            &mut out_bhw,
        ),
    };

    let out_bhw =
        ndarray::Array3::from_shape_vec((bands, dst_grid.height, dst_grid.width), out_bhw)
            .expect("output buffer shape must match (bands, height, width)");
    Ok(RasterOwned::from_ndarray_bhw(out_bhw, src.layout()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedWorking {
    F32,
    F64,
}

fn resolve_working<T: Pixel>(resample: Resample, working: Option<WorkingType>) -> ResolvedWorking {
    let _ = resample;
    match working.unwrap_or(WorkingType::Auto) {
        WorkingType::F32 => ResolvedWorking::F32,
        WorkingType::F64 => ResolvedWorking::F64,
        WorkingType::Auto => match T::DTYPE {
            DType::F64 => ResolvedWorking::F64,
            DType::F32 => ResolvedWorking::F32,
            _ => ResolvedWorking::F32,
        },
    }
}

trait Working:
    Copy
    + Send
    + Sync
    + std::ops::AddAssign
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + PartialOrd
{
    fn zero() -> Self;
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Working for f32 {
    fn zero() -> Self {
        0.0
    }

    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Working for f64 {
    fn zero() -> Self {
        0.0
    }

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }
}

#[allow(clippy::too_many_arguments)]
fn reproject_planar_out<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    dst_grid: &GridSpec,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
    src_nodata: Option<T>,
    inv_src_affine: crate::Affine2D,
    fill: T,
    out_data: &mut [T],
) {
    let width = dst_grid.width;
    let height = dst_grid.height;
    let bands = src.dim().0;
    let plane_size = dst_grid.width * dst_grid.height;
    let out_addr = out_data.as_mut_ptr() as usize;

    (0..height).into_par_iter().for_each(|y| {
        let out_ptr = out_addr as *mut T;
        let y_center = y as f64 + 0.5;
        let mut world_x = dst_grid
            .affine
            .a
            .mul_add(0.5, dst_grid.affine.b.mul_add(y_center, dst_grid.affine.c));
        let mut world_y = dst_grid
            .affine
            .d
            .mul_add(0.5, dst_grid.affine.e.mul_add(y_center, dst_grid.affine.f));

        for x in 0..width {
            let Some((src_world_x, src_world_y)) = dst_to_src.transform(world_x, world_y) else {
                write_planar_fill(out_ptr, plane_size, width, bands, y, x, fill);
                world_x += dst_grid.affine.a;
                world_y += dst_grid.affine.d;
                continue;
            };
            let (src_px_x, src_px_y) = inv_src_affine.map(src_world_x, src_world_y);

            match resample {
                Resample::Nearest => sample_nearest_planar(
                    src, src_px_x, src_px_y, src_nodata, out_ptr, plane_size, width, bands, y, x,
                    fill,
                ),
                Resample::Bilinear => sample_bilinear_planar::<T, W>(
                    src, src_px_x, src_px_y, src_nodata, out_ptr, plane_size, width, bands, y, x,
                    fill,
                ),
                Resample::Cubic => sample_cubic_planar::<T, W>(
                    src, src_px_x, src_px_y, src_nodata, out_ptr, plane_size, width, bands, y, x,
                    fill,
                ),
                Resample::Average => sample_average_planar::<T, W>(
                    src, src_px_x, src_px_y, src_nodata, out_ptr, plane_size, width, bands, y, x,
                    fill,
                ),
                Resample::Sum => sample_sum_planar::<T, W>(
                    src, src_px_x, src_px_y, src_nodata, out_ptr, plane_size, width, bands, y, x,
                    fill,
                ),
            };

            world_x += dst_grid.affine.a;
            world_y += dst_grid.affine.d;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn sample_nearest_planar<T: Pixel>(
    src: ArrayView3<'_, T>,
    px: f64,
    py: f64,
    src_nodata: Option<T>,
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    dst_y: usize,
    dst_x: usize,
    fill: T,
) {
    let src_x = px.floor() as isize;
    let src_y = py.floor() as isize;
    if !in_bounds(src, src_x, src_y) {
        write_planar_fill(out_ptr, plane_size, width, bands, dst_y, dst_x, fill);
        return;
    }

    let src_x = src_x as usize;
    let src_y = src_y as usize;
    for band in 0..bands {
        let value = src[[band, src_y, src_x]];
        let dst_idx = band * plane_size + dst_y * width + dst_x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = if is_nodata(value, src_nodata) {
                fill
            } else {
                value
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_bilinear_planar<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    px: f64,
    py: f64,
    src_nodata: Option<T>,
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    y: usize,
    x: usize,
    fill: T,
) {
    let (x0, y0, weights) = bilinear_setup(px, py);

    for band in 0..bands {
        let (weighted_sum, weight_sum) =
            sample_2x2_neighborhood::<T, W>(src, x0, y0, band, weights, src_nodata);

        let value = if weight_sum > W::zero() {
            T::from_f64((weighted_sum / weight_sum).to_f64())
        } else {
            fill
        };
        let dst_idx = band * plane_size + y * width + x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = value;
        }
    }
}

fn bilinear_setup(px: f64, py: f64) -> (isize, isize, [f64; 4]) {
    let x0 = (px - 0.5).floor() as isize;
    let y0 = (py - 0.5).floor() as isize;
    let dx = (px - 0.5) - x0 as f64;
    let dy = (py - 0.5) - y0 as f64;
    let weights = [
        (1.0 - dx) * (1.0 - dy), // (x0, y0)
        dx * (1.0 - dy),         // (x0+1, y0)
        (1.0 - dx) * dy,         // (x0, y0+1)
        dx * dy,                 // (x0+1, y0+1)
    ];
    (x0, y0, weights)
}

fn sample_2x2_neighborhood<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    x0: isize,
    y0: isize,
    band: usize,
    weights: [f64; 4],
    src_nodata: Option<T>,
) -> (W, W) {
    let neighbors = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
    let mut weighted_sum = W::zero();
    let mut weight_sum = W::zero();

    for (idx, &(x, y)) in neighbors.iter().enumerate() {
        let weight = weights[idx];
        if weight == 0.0 {
            continue;
        }
        if !in_bounds(src, x, y) {
            continue;
        }
        let value = src[[band, y as usize, x as usize]];
        if is_nodata(value, src_nodata) {
            continue;
        }

        let weight_w = W::from_f64(weight);
        weighted_sum += W::from_f64(value.to_f64()) * weight_w;
        weight_sum += weight_w;
    }

    (weighted_sum, weight_sum)
}

#[allow(clippy::too_many_arguments)]
fn sample_cubic_planar<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    px: f64,
    py: f64,
    src_nodata: Option<T>,
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    y: usize,
    x: usize,
    fill: T,
) {
    let (xs, ys, wx, wy) = cubic_support(px, py);

    for band in 0..bands {
        let mut weighted_sum = W::zero();
        let mut weight_sum = W::zero();
        for (j, &src_y) in ys.iter().enumerate() {
            for (i, &src_x) in xs.iter().enumerate() {
                accumulate_weighted_neighbor::<T, W>(
                    src,
                    src_x,
                    src_y,
                    band,
                    wx[i] * wy[j],
                    src_nodata,
                    &mut weighted_sum,
                    &mut weight_sum,
                );
            }
        }

        let value = if weight_sum.to_f64().abs() > 1e-12 {
            T::from_f64((weighted_sum / weight_sum).to_f64())
        } else {
            fill
        };

        let dst_idx = band * plane_size + y * width + x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = value;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_average_planar<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    px: f64,
    py: f64,
    src_nodata: Option<T>,
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    y: usize,
    x: usize,
    fill: T,
) {
    let x0 = (px - 0.5).floor() as isize;
    let y0 = (py - 0.5).floor() as isize;
    let weights = [1.0; 4];

    for band in 0..bands {
        let (weighted_sum, weight_sum) =
            sample_2x2_neighborhood::<T, W>(src, x0, y0, band, weights, src_nodata);

        let value = if weight_sum > W::zero() {
            T::from_f64((weighted_sum / weight_sum).to_f64())
        } else {
            fill
        };
        let dst_idx = band * plane_size + y * width + x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = value;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_sum_planar<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    px: f64,
    py: f64,
    src_nodata: Option<T>,
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    y: usize,
    x: usize,
    fill: T,
) {
    let x0 = (px - 0.5).floor() as isize;
    let y0 = (py - 0.5).floor() as isize;
    let weights = [1.0; 4];

    for band in 0..bands {
        let (weighted_sum, weight_sum) =
            sample_2x2_neighborhood::<T, W>(src, x0, y0, band, weights, src_nodata);
        let value = if weight_sum > W::zero() {
            T::from_f64(weighted_sum.to_f64())
        } else {
            fill
        };
        let dst_idx = band * plane_size + y * width + x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = value;
        }
    }
}

fn cubic_support(px: f64, py: f64) -> ([isize; 4], [isize; 4], [f64; 4], [f64; 4]) {
    let sample_x = px - 0.5;
    let sample_y = py - 0.5;
    let x_base = sample_x.floor() as isize;
    let y_base = sample_y.floor() as isize;

    let xs = [x_base - 1, x_base, x_base + 1, x_base + 2];
    let ys = [y_base - 1, y_base, y_base + 1, y_base + 2];
    let wx = xs.map(|x| cubic_weight(sample_x - x as f64));
    let wy = ys.map(|y| cubic_weight(sample_y - y as f64));
    (xs, ys, wx, wy)
}

fn cubic_weight(distance: f64) -> f64 {
    let t = distance.abs();
    if t <= 1.0 {
        ((1.5 * t - 2.5) * t) * t + 1.0
    } else if t < 2.0 {
        ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn write_planar_fill<T: Pixel>(
    out_ptr: *mut T,
    plane_size: usize,
    width: usize,
    bands: usize,
    y: usize,
    x: usize,
    fill: T,
) {
    for band in 0..bands {
        let dst_idx = band * plane_size + y * width + x;
        // Safety: each parallel worker owns a unique destination row y, so writes
        // to (band, y, x) are disjoint across workers.
        unsafe {
            *out_ptr.add(dst_idx) = fill;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_weighted_neighbor<T: Pixel, W: Working>(
    src: ArrayView3<'_, T>,
    x: isize,
    y: isize,
    band: usize,
    weight: f64,
    src_nodata: Option<T>,
    weighted_sum: &mut W,
    weight_sum: &mut W,
) {
    if weight == 0.0 || !in_bounds(src, x, y) {
        return;
    }

    let value = src[[band, y as usize, x as usize]];
    if is_nodata(value, src_nodata) {
        return;
    }

    let weight_w = W::from_f64(weight);
    *weighted_sum += W::from_f64(value.to_f64()) * weight_w;
    *weight_sum += weight_w;
}

fn in_bounds<T>(src: ArrayView3<'_, T>, x: isize, y: isize) -> bool {
    let (_, height, width) = src.dim();
    x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height
}

fn is_nodata<T: Pixel>(value: T, nodata: Option<T>) -> bool {
    nodata.is_some_and(|nodata_value| value.nodata_eq(nodata_value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Affine2D;
    use crate::RasterLayout;
    use crate::WorkingType;

    fn reproject(
        src: RasterView<'_>,
        src_grid: &GridSpec,
        dst_grid: &GridSpec,
        resample: Resample,
        dst_to_src: &dyn CoordinateTransform,
        src_nodata: Option<f32>,
    ) -> Result<RasterOwned, WarpError> {
        super::reproject(
            src, src_grid, dst_grid, resample, dst_to_src, src_nodata, None,
        )
    }

    #[test]
    fn identity_nearest() {
        let src_data = vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ];
        let src = RasterView::try_new(&src_data, 3, 2, 1).unwrap();
        let src_grid = GridSpec::new(3, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(3, 2, Affine2D::identity());

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert_eq!(out.data(), src_data.as_slice());
    }

    #[test]
    fn translation_nearest() {
        let src_data = vec![
            10.0, 20.0, 30.0, //
            40.0, 50.0, 60.0,
        ];
        let src = RasterView::try_new(&src_data, 3, 2, 1).unwrap();
        let src_grid = GridSpec::new(3, 2, Affine2D::identity());
        // destination x=0 maps to source x=1
        let dst_grid = GridSpec::new(3, 2, Affine2D::new(1.0, 0.0, 1.0, 0.0, 1.0, 0.0));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            Some(-1.0),
        )
        .unwrap();

        assert_eq!(out.data(), &[20.0, 30.0, -1.0, 50.0, 60.0, -1.0]);
    }

    #[test]
    fn bilinear_center_average() {
        let src_data = vec![
            0.0, 10.0, //
            20.0, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        // sample source at (0.5, 0.5) for the only destination pixel
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert!((out.data()[0] - 15.0).abs() < 1e-6);
    }

    #[test]
    fn cubic_linear_surface_interpolates_expected_value() {
        let mut src_data = Vec::with_capacity(36);
        for y in 0..6 {
            for x in 0..6 {
                src_data.push(x as f32 + 2.0 * y as f32);
            }
        }

        let src = RasterView::try_new(&src_data, 6, 6, 1).unwrap();
        let src_grid = GridSpec::new(6, 6, Affine2D::identity());
        // Produces source pixel coordinate px=2.75, py=2.75 => sample at (2.25, 2.25)
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 2.25, 0.0, 1.0, 2.25));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Cubic,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert!((out.data()[0] - 6.75).abs() < 1e-4);
    }

    #[test]
    fn cubic_ignores_nodata_and_renormalizes() {
        let nodata = -9999.0;
        let mut src_data = Vec::with_capacity(36);
        for y in 0..6 {
            for x in 0..6 {
                src_data.push(x as f32 + 2.0 * y as f32);
            }
        }
        src_data[2 * 6 + 2] = nodata;

        let src = RasterView::try_new(&src_data, 6, 6, 1).unwrap();
        let src_grid = GridSpec::new(6, 6, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 2.25, 0.0, 1.0, 2.25));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Cubic,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert!((out.data()[0] - 9.024366).abs() < 1e-5);
    }

    #[test]
    fn average_center_mean() {
        let src_data = vec![
            0.0, 10.0, //
            20.0, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Average,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert!((out.data()[0] - 15.0).abs() < 1e-6);
    }

    #[test]
    fn average_ignores_nodata() {
        let nodata = -9999.0;
        let src_data = vec![
            0.0, 10.0, //
            nodata, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Average,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert!((out.data()[0] - (40.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn sum_center_total() {
        let src_data = vec![
            0.0, 10.0, //
            20.0, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Sum,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert!((out.data()[0] - 60.0).abs() < 1e-6);
    }

    #[test]
    fn sum_ignores_nodata() {
        let nodata = -9999.0;
        let src_data = vec![
            0.0, 10.0, //
            nodata, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Sum,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert!((out.data()[0] - 40.0).abs() < 1e-6);
    }

    #[test]
    fn bilinear_ignores_nodata_and_renormalizes() {
        let nodata = -9999.0;
        let src_data = vec![
            0.0, 10.0, //
            nodata, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert!((out.data()[0] - (40.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn noninvertible_source_affine_errors() {
        let src_data = vec![1.0];
        let src = RasterView::try_new(&src_data, 1, 1, 1).unwrap();
        // determinant = a*e - b*d = (1*4) - (2*2) = 0
        let src_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 2.0, 0.0, 2.0, 4.0, 0.0));
        let dst_grid = GridSpec::new(1, 1, Affine2D::identity());

        let err = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            None,
        )
        .unwrap_err();

        assert!(matches!(err, WarpError::NonInvertibleSourceAffine));
    }

    #[test]
    fn all_declared_resamplers_are_implemented() {
        for method in Resample::ALL_DECLARED {
            assert!(Resample::ALL.contains(&method));
        }
    }

    #[test]
    fn nearest_multiband_translation_preserves_band_order() {
        // 1 row, 2 columns, 3 bands per pixel: [R,G,B, R,G,B]
        let src_data = vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 1, 3).unwrap();
        let src_grid = GridSpec::new(2, 1, Affine2D::identity());
        // destination x=0 samples source x=1; destination x=1 samples source x=2 (out of bounds)
        let dst_grid = GridSpec::new(2, 1, Affine2D::new(1.0, 0.0, 1.0, 0.0, 1.0, 0.0));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            Some(-1.0),
        )
        .unwrap();

        assert_eq!(out.data(), &[4.0, 5.0, 6.0, -1.0, -1.0, -1.0]);
    }

    #[test]
    fn bilinear_out_of_bounds_uses_valid_neighbors() {
        let src_data = vec![
            0.0, 10.0, //
            20.0, 30.0,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        // sample center at (1.5, 1.5): bilinear needs neighbors outside the 2x2 image.
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 1.5, 0.0, 1.0, 1.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            Some(-7.0),
        )
        .unwrap();

        assert_eq!(out.data(), &[30.0]);
    }

    #[test]
    fn identity_nearest_planar_source() {
        let src_data_planar = vec![
            1.0, 2.0, 3.0, 4.0, //
            10.0, 20.0, 30.0, 40.0,
        ];
        let src = RasterView::try_new_planar(&src_data_planar, 2, 2, 2).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(2, 2, Affine2D::identity());

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert_eq!(out.layout(), RasterLayout::Planar);
        assert_eq!(out.data(), src_data_planar.as_slice());
    }

    #[test]
    fn bilinear_planar_multiband_center_average() {
        let src_data_planar = vec![
            0.0, 10.0, 20.0, 30.0, //
            100.0, 110.0, 120.0, 130.0,
        ];
        let src = RasterView::try_new_planar(&src_data_planar, 2, 2, 2).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            None,
        )
        .unwrap();

        assert_eq!(out.layout(), RasterLayout::Planar);
        // Planar output: first plane then second plane.
        assert!((out.data()[0] - 15.0).abs() < 1e-6);
        assert!((out.data()[1] - 115.0).abs() < 1e-6);
    }

    #[test]
    fn nearest_planar_nodata_is_applied_per_band() {
        let nodata = -9999.0;
        // Planar source: band0=[1.0], band1=[nodata]
        let src_data_planar = vec![1.0, nodata];
        let src = RasterView::try_new_planar(&src_data_planar, 1, 1, 2).unwrap();
        let src_grid = GridSpec::new(1, 1, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::identity());

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert_eq!(out.layout(), RasterLayout::Planar);
        assert_eq!(out.data(), &[1.0, nodata]);
    }

    #[test]
    fn nearest_chunky_keeps_valid_other_bands() {
        let nodata = -9999.0;
        let src_data = vec![7.0, nodata];
        let src = RasterView::try_new_chunky(&src_data, 1, 1, 2).unwrap();
        let src_grid = GridSpec::new(1, 1, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::identity());

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert_eq!(out.data(), &[7.0, nodata]);
    }

    #[test]
    fn nearest_planar_keeps_valid_other_bands() {
        let nodata = -9999.0;
        // Planar source: band0=[7], band1=[nodata]
        let src_data = vec![7.0, nodata];
        let src = RasterView::try_new_planar(&src_data, 1, 1, 2).unwrap();
        let src_grid = GridSpec::new(1, 1, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::identity());

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Nearest,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert_eq!(out.layout(), RasterLayout::Planar);
        assert_eq!(out.data(), &[7.0, nodata]);
    }

    #[test]
    fn bilinear_renormalizes_neighbors() {
        let nodata = -9999.0;
        // 2x2 single band, one nodata corner.
        let src_data = vec![
            0.0, 10.0, //
            nodata, 30.0,
        ];
        let src = RasterView::try_new_chunky(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        // sample source at center (0.5, 0.5)
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert!((out.data()[0] - (40.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn bilinear_multiband_planar_independent_bands() {
        let nodata = -9999.0;
        // band0 valid: [0,10,20,30] -> center average 15
        // band1 one nodata: [100,110,nodata,130] -> weighted center 340/3
        let src_data_planar = vec![
            0.0, 10.0, 20.0, 30.0, //
            100.0, 110.0, nodata, 130.0,
        ];
        let src = RasterView::try_new_planar(&src_data_planar, 2, 2, 2).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            Some(nodata),
        )
        .unwrap();

        assert_eq!(out.layout(), RasterLayout::Planar);
        assert!((out.data()[0] - 15.0).abs() < 1e-6);
        assert!((out.data()[1] - (340.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn bilinear_working_type_can_be_selected() {
        let src_data = vec![
            10_000_000_000.0f64,
            10_000_000_001.0f64,
            10_000_000_002.0f64,
            10_000_000_003.0f64,
        ];
        let src = RasterView::try_new(&src_data, 2, 2, 1).unwrap();
        let src_grid = GridSpec::new(2, 2, Affine2D::identity());
        let dst_grid = GridSpec::new(1, 1, Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5));

        let auto = super::reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            None,
            None,
        )
        .unwrap();
        let _explicit_f32 = super::reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            None,
            Some(WorkingType::F32),
        )
        .unwrap();
        let explicit_f64 = super::reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &crate::IdentityTransform,
            None,
            Some(WorkingType::F64),
        )
        .unwrap();

        assert_eq!(auto.data()[0], explicit_f64.data()[0]);
        assert!((explicit_f64.data()[0] - 10_000_000_001.5).abs() < 1e-6);
    }
}
