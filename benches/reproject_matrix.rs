use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use warp_rs::{
    Affine2D, DType, GridSpec, ProjTransform, RasterLayout, RasterView, Resample, reproject,
};

const WIDTH: usize = 1024;
const HEIGHT: usize = 1024;
const BANDS: usize = 3;
const KERNEL_LAYOUT: RasterLayout = RasterLayout::Planar;
const BENCH_DTYPES: [DType; 5] = [DType::U8, DType::U16, DType::F32, DType::F64, DType::Bool];

const WEB_MERCATOR_MAX: f64 = 20_037_508.342_789_244;
const WEB_MERCATOR_LAT_MAX: f64 = 85.051_128_78;

#[derive(Clone, Copy)]
enum ValidityCase {
    FullyValid,
    SparseNoData,
}

impl ValidityCase {
    const ALL: [Self; 2] = [Self::FullyValid, Self::SparseNoData];

    const fn as_str(self) -> &'static str {
        match self {
            Self::FullyValid => "fully_valid",
            Self::SparseNoData => "sparse_nodata",
        }
    }
}

fn dtype_nodata(dtype: DType) -> f32 {
    match dtype {
        DType::U8 => u8::MAX as f32,
        DType::I8 => i8::MIN as f32,
        DType::U16 => u16::MAX as f32,
        DType::I16 => i16::MIN as f32,
        DType::U32 => u32::MAX as f32,
        DType::I32 => i32::MIN as f32,
        DType::U64 => u64::MAX as f32,
        DType::I64 => i64::MIN as f32,
        DType::F32 | DType::F64 => -9999.0,
        DType::Bool => 0.0,
    }
}

fn cast_to_dtype(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::U8 => (value as u8) as f32,
        DType::I8 => (value as i8) as f32,
        DType::U16 => (value as u16) as f32,
        DType::I16 => (value as i16) as f32,
        DType::U32 => (value as u32) as f32,
        DType::I32 => (value as i32) as f32,
        DType::U64 => (value as u64) as f32,
        DType::I64 => (value as i64) as f32,
        DType::F32 => value,
        DType::F64 => (value as f64) as f32,
        DType::Bool => {
            if value == 0.0 {
                0.0
            } else {
                1.0
            }
        }
    }
}

fn build_source_data(
    layout: RasterLayout,
    width: usize,
    height: usize,
    bands: usize,
    dtype: DType,
    validity: ValidityCase,
) -> (Vec<f32>, Option<f32>) {
    let len = width * height * bands;
    let mut data = vec![0.0_f32; len];
    let nodata = dtype_nodata(dtype);

    match layout {
        RasterLayout::Chunky => {
            for y in 0..height {
                for x in 0..width {
                    let base = (y * width + x) * bands;
                    for band in 0..bands {
                        data[base + band] = cast_to_dtype(synthetic_value(x, y, band), dtype);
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
                        data[band * plane_size + pixel] =
                            cast_to_dtype(synthetic_value(x, y, band), dtype);
                    }
                }
            }
        }
    }

    if matches!(validity, ValidityCase::SparseNoData) {
        let stride = 37usize;
        for y in (0..height).step_by(stride) {
            for x in (0..width).step_by(stride) {
                for band in 0..bands {
                    let idx = match layout {
                        RasterLayout::Chunky => (y * width + x) * bands + band,
                        RasterLayout::Planar => band * (width * height) + y * width + x,
                    };
                    data[idx] = nodata;
                }
            }
        }
        (data, Some(nodata))
    } else {
        (data, None)
    }
}

fn synthetic_value(x: usize, y: usize, band: usize) -> f32 {
    let seed = (x as u32)
        .wrapping_mul(31)
        .wrapping_add((y as u32).wrapping_mul(17))
        .wrapping_add((band as u32).wrapping_mul(13));
    (seed % 200 + 1) as f32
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

    for dtype in BENCH_DTYPES {
        for validity in ValidityCase::ALL {
            let (src_data, src_nodata) =
                build_source_data(KERNEL_LAYOUT, WIDTH, HEIGHT, BANDS, dtype, validity);
            let src =
                RasterView::try_new_with_layout(&src_data, WIDTH, HEIGHT, BANDS, KERNEL_LAYOUT)
                    .expect("source raster shape must match benchmark dimensions");

            for resample in Resample::ALL {
                let bench_id = BenchmarkId::from_parameter(format!(
                    "{}/{}/{}/{}",
                    KERNEL_LAYOUT.as_str(),
                    dtype.as_str(),
                    validity.as_str(),
                    resample.as_str(),
                ));
                group.bench_with_input(
                    bench_id,
                    &(resample, src_nodata),
                    |b, &(resample, src_nodata)| {
                        b.iter(|| {
                            let out = reproject(
                                src,
                                &src_grid,
                                &dst_grid,
                                resample,
                                &dst_to_src,
                                src_nodata,
                                None,
                            )
                            .expect("reproject benchmark run succeeds");
                            black_box(out.data()[0]);
                        });
                    },
                );
            }
        }
    }

    group.finish();
}

criterion_group!(benches, bench_reproject_matrix);
criterion_main!(benches);
