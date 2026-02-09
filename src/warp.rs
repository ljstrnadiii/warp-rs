use rayon::prelude::*;

use crate::{CoordinateTransform, GridSpec, RasterLayout, RasterOwned, RasterView, WarpError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    Nearest,
    Bilinear,
}

/// Reproject and resample a source raster into a destination grid.
///
/// This is destination-driven:
/// 1. destination pixel -> destination world (dst affine)
/// 2. destination world -> source world (coordinate transform)
/// 3. source world -> source pixel (inverse src affine)
/// 4. sample source pixels (nearest or bilinear)
pub fn reproject(
    src: RasterView<'_>,
    src_grid: &GridSpec,
    dst_grid: &GridSpec,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
    src_nodata: Option<f32>,
) -> Result<RasterOwned, WarpError> {
    let inv_src_affine = src_grid
        .affine
        .inverse()
        .ok_or(WarpError::NonInvertibleSourceAffine)?;
    if src.bands() == 0 {
        return Ok(RasterOwned::from_filled_with_layout(
            dst_grid.width,
            dst_grid.height,
            0,
            0.0,
            src.layout(),
        ));
    }

    let fill = src_nodata.unwrap_or(f32::NAN);
    let mut out = RasterOwned::from_filled_with_layout(
        dst_grid.width,
        dst_grid.height,
        src.bands(),
        fill,
        src.layout(),
    );
    let out_data = out.data_mut();

    match src.layout() {
        RasterLayout::Chunky => reproject_chunky_out(
            src,
            dst_grid,
            resample,
            dst_to_src,
            src_nodata,
            inv_src_affine,
            fill,
            out_data,
        ),
        RasterLayout::Planar => reproject_planar_out(
            src,
            dst_grid,
            resample,
            dst_to_src,
            src_nodata,
            inv_src_affine,
            fill,
            out_data,
        ),
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn reproject_chunky_out(
    src: RasterView<'_>,
    dst_grid: &GridSpec,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
    src_nodata: Option<f32>,
    inv_src_affine: crate::Affine2D,
    fill: f32,
    out_data: &mut [f32],
) {
    let row_width = dst_grid.width * src.bands();
    out_data
        .par_chunks_mut(row_width)
        .enumerate()
        .for_each(|(y, row)| {
            let mut world_x = dst_grid.affine.b.mul_add(y as f64, dst_grid.affine.c);
            let mut world_y = dst_grid.affine.e.mul_add(y as f64, dst_grid.affine.f);

            for x in 0..dst_grid.width {
                let base = x * src.bands();

                let Some((src_world_x, src_world_y)) = dst_to_src.transform(world_x, world_y)
                else {
                    write_fill(row, base, src.bands(), fill);
                    world_x += dst_grid.affine.a;
                    world_y += dst_grid.affine.d;
                    continue;
                };

                let (src_px_x, src_px_y) = inv_src_affine.map(src_world_x, src_world_y);

                let ok = match resample {
                    Resample::Nearest => {
                        sample_nearest(src, src_px_x, src_px_y, src_nodata, row, base)
                    }
                    Resample::Bilinear => {
                        sample_bilinear(src, src_px_x, src_px_y, src_nodata, row, base)
                    }
                };

                if !ok {
                    write_fill(row, base, src.bands(), fill);
                }

                world_x += dst_grid.affine.a;
                world_y += dst_grid.affine.d;
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn reproject_planar_out(
    src: RasterView<'_>,
    dst_grid: &GridSpec,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
    src_nodata: Option<f32>,
    inv_src_affine: crate::Affine2D,
    fill: f32,
    out_data: &mut [f32],
) {
    let plane_size = dst_grid.width * dst_grid.height;
    out_data
        .par_chunks_mut(plane_size)
        .enumerate()
        .for_each(|(band, plane)| {
            for y in 0..dst_grid.height {
                let mut world_x = dst_grid.affine.b.mul_add(y as f64, dst_grid.affine.c);
                let mut world_y = dst_grid.affine.e.mul_add(y as f64, dst_grid.affine.f);
                let row_start = y * dst_grid.width;

                for x in 0..dst_grid.width {
                    let out_idx = row_start + x;
                    let Some((src_world_x, src_world_y)) = dst_to_src.transform(world_x, world_y)
                    else {
                        plane[out_idx] = fill;
                        world_x += dst_grid.affine.a;
                        world_y += dst_grid.affine.d;
                        continue;
                    };
                    let (src_px_x, src_px_y) = inv_src_affine.map(src_world_x, src_world_y);

                    let value = match resample {
                        Resample::Nearest => {
                            sample_nearest_band_value(src, src_px_x, src_px_y, src_nodata, band)
                        }
                        Resample::Bilinear => {
                            sample_bilinear_band_value(src, src_px_x, src_px_y, src_nodata, band)
                        }
                    };
                    plane[out_idx] = value.unwrap_or(fill);

                    world_x += dst_grid.affine.a;
                    world_y += dst_grid.affine.d;
                }
            }
        });
}

fn sample_nearest(
    src: RasterView<'_>,
    px: f64,
    py: f64,
    src_nodata: Option<f32>,
    out: &mut [f32],
    base: usize,
) -> bool {
    let x = px.round() as isize;
    let y = py.round() as isize;
    if !in_bounds(src, x, y) {
        return false;
    }

    let x = x as usize;
    let y = y as usize;
    for band in 0..src.bands() {
        let value = src.data()[src.index(x, y, band)];
        if is_nodata(value, src_nodata) {
            return false;
        }
        out[base + band] = value;
    }
    true
}

fn sample_bilinear(
    src: RasterView<'_>,
    px: f64,
    py: f64,
    src_nodata: Option<f32>,
    out: &mut [f32],
    base: usize,
) -> bool {
    let x0 = px.floor() as isize;
    let y0 = py.floor() as isize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    if !in_bounds(src, x0, y0)
        || !in_bounds(src, x1, y0)
        || !in_bounds(src, x0, y1)
        || !in_bounds(src, x1, y1)
    {
        return false;
    }

    let x0u = x0 as usize;
    let x1u = x1 as usize;
    let y0u = y0 as usize;
    let y1u = y1 as usize;
    let dx = px - x0 as f64;
    let dy = py - y0 as f64;

    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    for band in 0..src.bands() {
        let v00 = src.data()[src.index(x0u, y0u, band)];
        let v10 = src.data()[src.index(x1u, y0u, band)];
        let v01 = src.data()[src.index(x0u, y1u, band)];
        let v11 = src.data()[src.index(x1u, y1u, band)];

        if is_nodata(v00, src_nodata)
            || is_nodata(v10, src_nodata)
            || is_nodata(v01, src_nodata)
            || is_nodata(v11, src_nodata)
        {
            return false;
        }

        out[base + band] =
            (v00 as f64 * w00 + v10 as f64 * w10 + v01 as f64 * w01 + v11 as f64 * w11) as f32;
    }

    true
}

fn sample_nearest_band_value(
    src: RasterView<'_>,
    px: f64,
    py: f64,
    src_nodata: Option<f32>,
    target_band: usize,
) -> Option<f32> {
    let x = px.round() as isize;
    let y = py.round() as isize;
    if !in_bounds(src, x, y) {
        return None;
    }

    let x = x as usize;
    let y = y as usize;
    let mut out = None;
    for band in 0..src.bands() {
        let value = src.data()[src.index(x, y, band)];
        if is_nodata(value, src_nodata) {
            return None;
        }
        if band == target_band {
            out = Some(value);
        }
    }
    out
}

fn sample_bilinear_band_value(
    src: RasterView<'_>,
    px: f64,
    py: f64,
    src_nodata: Option<f32>,
    target_band: usize,
) -> Option<f32> {
    let x0 = px.floor() as isize;
    let y0 = py.floor() as isize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    if !in_bounds(src, x0, y0)
        || !in_bounds(src, x1, y0)
        || !in_bounds(src, x0, y1)
        || !in_bounds(src, x1, y1)
    {
        return None;
    }

    let x0u = x0 as usize;
    let x1u = x1 as usize;
    let y0u = y0 as usize;
    let y1u = y1 as usize;
    let dx = px - x0 as f64;
    let dy = py - y0 as f64;

    let w00 = (1.0 - dx) * (1.0 - dy);
    let w10 = dx * (1.0 - dy);
    let w01 = (1.0 - dx) * dy;
    let w11 = dx * dy;

    let mut target_value = None;
    for band in 0..src.bands() {
        let v00 = src.data()[src.index(x0u, y0u, band)];
        let v10 = src.data()[src.index(x1u, y0u, band)];
        let v01 = src.data()[src.index(x0u, y1u, band)];
        let v11 = src.data()[src.index(x1u, y1u, band)];

        if is_nodata(v00, src_nodata)
            || is_nodata(v10, src_nodata)
            || is_nodata(v01, src_nodata)
            || is_nodata(v11, src_nodata)
        {
            return None;
        }

        if band == target_band {
            target_value = Some(
                (v00 as f64 * w00 + v10 as f64 * w10 + v01 as f64 * w01 + v11 as f64 * w11) as f32,
            );
        }
    }

    target_value
}

fn in_bounds(src: RasterView<'_>, x: isize, y: isize) -> bool {
    x >= 0 && y >= 0 && (x as usize) < src.width() && (y as usize) < src.height()
}

fn write_fill(dst: &mut [f32], start: usize, bands: usize, fill: f32) {
    for value in &mut dst[start..start + bands] {
        *value = fill;
    }
}

fn is_nodata(value: f32, nodata: Option<f32>) -> bool {
    match nodata {
        None => false,
        Some(n) if n.is_nan() => value.is_nan(),
        Some(n) => value == n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Affine2D;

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
    fn bilinear_nodata_propagates() {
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

        assert_eq!(out.data(), &[nodata]);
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
    fn bilinear_out_of_bounds_uses_fill() {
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

        assert_eq!(out.data(), &[-7.0]);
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
}
