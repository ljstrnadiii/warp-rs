use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use warp_rs::{
    Affine2D, GridSpec, NodataPolicy, ProjTransform, RasterLayout, RasterView, Resample, reproject,
};

const WIDTH: usize = 1024;
const HEIGHT: usize = 1024;
const BANDS: usize = 3;

const WEB_MERCATOR_MAX: f64 = 20_037_508.342_789_244;
const WEB_MERCATOR_LAT_MAX: f64 = 85.051_128_78;

fn build_source_data(layout: RasterLayout, width: usize, height: usize, bands: usize) -> Vec<f32> {
    let len = width * height * bands;
    let mut data = vec![0.0_f32; len];
    match layout {
        RasterLayout::Chunky => {
            for y in 0..height {
                for x in 0..width {
                    let base = (y * width + x) * bands;
                    for band in 0..bands {
                        data[base + band] = synthetic_value(x, y, band);
                    }
                }
            }
        }
        RasterLayout::Planar => {
            let plane_size = width * height;
            for y in 0..height {
                for x in 0..width {
                    let pixel = y * width + x;
                    for band in 0..bands {
                        data[band * plane_size + pixel] = synthetic_value(x, y, band);
                    }
                }
            }
        }
    }
    data
}

fn synthetic_value(x: usize, y: usize, band: usize) -> f32 {
    match band {
        0 => x as f32,
        1 => y as f32,
        _ => (x ^ y) as f32,
    }
}

fn bench_reproject_matrix(c: &mut Criterion) {
    let src_affine = Affine2D::new(
        360.0 / WIDTH as f64,
        0.0,
        -180.0,
        0.0,
        -(2.0 * WEB_MERCATOR_LAT_MAX) / HEIGHT as f64,
        WEB_MERCATOR_LAT_MAX,
    );

    let dst_affine = Affine2D::new(
        (2.0 * WEB_MERCATOR_MAX) / WIDTH as f64,
        0.0,
        -WEB_MERCATOR_MAX,
        0.0,
        -(2.0 * WEB_MERCATOR_MAX) / HEIGHT as f64,
        WEB_MERCATOR_MAX,
    );

    let src_grid = GridSpec::new(WIDTH, HEIGHT, src_affine).with_crs("EPSG:4326");
    let dst_grid = GridSpec::new(WIDTH, HEIGHT, dst_affine).with_crs("EPSG:3857");
    let dst_to_src = ProjTransform::new_known_crs("EPSG:3857", "EPSG:4326")
        .expect("valid CRS pair for benchmark");

    let mut group = c.benchmark_group("reproject_4326_to_3857_matrix");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(6));
    group.throughput(Throughput::Elements((WIDTH * HEIGHT) as u64));

    for layout in RasterLayout::ALL {
        let src_data = build_source_data(layout, WIDTH, HEIGHT, BANDS);
        for resample in Resample::ALL {
            let bench_id = BenchmarkId::new(layout.as_str(), resample.as_str());
            group.bench_with_input(bench_id, &resample, |b, &resample| {
                b.iter(|| {
                    let src =
                        RasterView::try_new_with_layout(&src_data, WIDTH, HEIGHT, BANDS, layout)
                            .expect("source raster shape must match benchmark dimensions");
                    let out = reproject(
                        src,
                        &src_grid,
                        &dst_grid,
                        resample,
                        &dst_to_src,
                        None,
                        NodataPolicy::PixelStrict,
                    )
                    .expect("reproject benchmark run succeeds");
                    black_box(out.data()[0]);
                });
            });
        }
    }

    group.finish();
}

criterion_group!(benches, bench_reproject_matrix);
criterion_main!(benches);
