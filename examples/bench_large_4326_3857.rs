#[cfg(not(feature = "proj"))]
fn main() {
    eprintln!("Enable the `proj` feature to run this benchmark example.");
}

#[cfg(feature = "proj")]
fn main() {
    bench::run();
}

#[cfg(feature = "proj")]
mod bench {
    use std::time::Instant;

    use warp_rs::{
        Affine2D, GridSpec, NodataPolicy, ProjTransform, RasterLayout, RasterView, Resample,
        reproject,
    };

    const WIDTH: usize = 10_000;
    const HEIGHT: usize = 10_000;
    const BANDS: usize = 10;

    const WEB_MERCATOR_MAX: f64 = 20_037_508.342_789_244;
    const WEB_MERCATOR_LAT_MAX: f64 = 85.051_128_78;

    struct BenchResult {
        layout: RasterLayout,
        resample: Resample,
        secs: f64,
        mpx_per_sec: f64,
        mb_per_sec: f64,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_benchmark(
        layout: RasterLayout,
        resample: Resample,
        src: RasterView<'_>,
        src_grid: &GridSpec,
        dst_grid: &GridSpec,
        dst_to_src: &ProjTransform,
        pixel_count: usize,
        bytes: usize,
    ) -> BenchResult {
        let started = Instant::now();
        let out = reproject(
            src,
            src_grid,
            dst_grid,
            resample,
            dst_to_src,
            None,
            NodataPolicy::PixelStrict,
        )
        .expect("reproject succeeds");
        let elapsed = started.elapsed();

        // Prevent optimizer from dropping the full warp path in release builds.
        std::hint::black_box(out.data()[0]);

        let secs = elapsed.as_secs_f64();
        BenchResult {
            layout,
            resample,
            secs,
            mpx_per_sec: pixel_count as f64 / secs / 1_000_000.0,
            mb_per_sec: (bytes as f64 / secs) / (1024.0 * 1024.0),
        }
    }

    fn print_result(result: &BenchResult) {
        println!(
            "  {:7}  {:8}  {:8.3} s  {:8.2} MPix/s  {:8.2} MiB/s",
            result.layout.as_str(),
            result.resample.as_str(),
            result.secs,
            result.mpx_per_sec,
            result.mb_per_sec
        );
    }

    fn build_source_data(
        layout: RasterLayout,
        width: usize,
        height: usize,
        bands: usize,
    ) -> Vec<f32> {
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

    pub fn run() {
        let pixel_count = WIDTH * HEIGHT;
        let sample_count = pixel_count * BANDS;
        let bytes = sample_count * std::mem::size_of::<f32>();

        println!("Benchmark config:");
        println!("  bands={}, width={}, height={}", BANDS, WIDTH, HEIGHT);
        println!(
            "  source buffer size: {:.2} MiB",
            bytes as f64 / (1024.0 * 1024.0)
        );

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

        // keep the same resolution and pixel grid.
        let src_grid = GridSpec::new(WIDTH, HEIGHT, src_affine).with_crs("EPSG:4326");
        let dst_grid = GridSpec::new(WIDTH, HEIGHT, dst_affine).with_crs("EPSG:3857");

        // reproject(...) expects destination-world -> source-world.
        let dst_to_src =
            ProjTransform::new_known_crs("EPSG:3857", "EPSG:4326").expect("valid CRS pair");

        println!("Running benchmark matrix: EPSG:4326 -> EPSG:3857");
        let mut results = Vec::with_capacity(RasterLayout::ALL.len() * Resample::ALL.len());
        for layout in RasterLayout::ALL {
            println!();
            println!("Preparing layout: {}", layout.as_str());
            let src_data = build_source_data(layout, WIDTH, HEIGHT, BANDS);
            let src = RasterView::try_new_with_layout(&src_data, WIDTH, HEIGHT, BANDS, layout)
                .expect("valid source raster shape");

            for resample in Resample::ALL {
                let result = run_benchmark(
                    layout,
                    resample,
                    src,
                    &src_grid,
                    &dst_grid,
                    &dst_to_src,
                    pixel_count,
                    bytes,
                );
                print_result(&result);
                results.push(result);
            }
        }

        println!();
        println!("Summary:");
        for result in &results {
            print_result(result);
        }
    }
}
