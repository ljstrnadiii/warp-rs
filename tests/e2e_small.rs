use warp_rs::{
    Affine2D, GridSpec, IdentityTransform, NodataPolicy, RasterView, Resample, reproject,
};

fn run_fixture(
    src_data: &[f32],
    src_width: usize,
    src_height: usize,
    src_bands: usize,
    dst_width: usize,
    dst_height: usize,
    dst_affine: Affine2D,
    resample: Resample,
    src_nodata: Option<f32>,
    nodata_policy: NodataPolicy,
) -> Vec<f32> {
    let src = RasterView::try_new(src_data, src_width, src_height, src_bands).unwrap();
    let src_grid = GridSpec::new(src_width, src_height, Affine2D::identity());
    let dst_grid = GridSpec::new(dst_width, dst_height, dst_affine);

    reproject(
        src,
        &src_grid,
        &dst_grid,
        resample,
        &IdentityTransform,
        src_nodata,
        nodata_policy,
    )
    .unwrap()
    .into_inner()
}

#[test]
fn e2e_bilinear_center_value() {
    let src_data = vec![
        0.0, 10.0, //
        20.0, 30.0,
    ];
    let out = run_fixture(
        &src_data,
        2,
        2,
        1,
        1,
        1,
        Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5),
        Resample::Bilinear,
        None,
        NodataPolicy::PixelStrict,
    );
    assert!((out[0] - 15.0).abs() < 1e-6);
}

#[test]
fn e2e_average_and_sum_per_band_weighted_with_nodata() {
    let nodata = -9999.0;
    let src_data = vec![
        0.0, 10.0, //
        nodata, 30.0,
    ];
    let dst_affine = Affine2D::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.5);

    let avg_out = run_fixture(
        &src_data,
        2,
        2,
        1,
        1,
        1,
        dst_affine,
        Resample::Average,
        Some(nodata),
        NodataPolicy::PerBandWeighted,
    );
    let sum_out = run_fixture(
        &src_data,
        2,
        2,
        1,
        1,
        1,
        dst_affine,
        Resample::Sum,
        Some(nodata),
        NodataPolicy::PerBandWeighted,
    );

    assert!((avg_out[0] - (40.0 / 3.0)).abs() < 1e-6);
    assert!((sum_out[0] - 40.0).abs() < 1e-6);
}

#[test]
fn e2e_cubic_on_linear_surface() {
    let mut src_data = Vec::with_capacity(36);
    for y in 0..6 {
        for x in 0..6 {
            src_data.push(x as f32 + 2.0 * y as f32);
        }
    }

    let out = run_fixture(
        &src_data,
        6,
        6,
        1,
        1,
        1,
        // source sample center at (2.25, 2.25)
        Affine2D::new(1.0, 0.0, 2.25, 0.0, 1.0, 2.25),
        Resample::Cubic,
        None,
        NodataPolicy::PixelStrict,
    );
    assert!((out[0] - 6.75).abs() < 1e-4);
}
