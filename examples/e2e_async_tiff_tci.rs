// Download `TCI.tif` locally with:
// s5cmd cp s3://sentinel-cogs/sentinel-s2-l2a-cogs/12/S/UF/2022/6/S2B_12SUF_20220609_0_L2A/TCI.tif .
//
#[cfg(not(feature = "e2e-tiff"))]
fn main() {
    eprintln!("Enable feature `e2e-tiff` to run this example.");
}

#[cfg(feature = "e2e-tiff")]
fn main() {
    if let Err(err) = e2e::run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "e2e-tiff")]
mod e2e {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use async_tiff::decoder::DecoderRegistry;
    use async_tiff::metadata::TiffMetadataReader;
    use async_tiff::metadata::cache::ReadaheadMetadataCache;
    use async_tiff::reader::ObjectReader;
    use async_tiff::tags::PlanarConfiguration;
    use async_tiff::{ImageFileDirectory, Tile, TypedArray};
    use object_store::local::LocalFileSystem;
    use object_store::path::Path as ObjectPath;
    use warp_rs::{
        Affine2D, CoordinateTransform, GridSpec, NodataPolicy, ProjTransform, RasterLayout,
        RasterOwned, RasterView, Resample, reproject,
    };

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let input_path = std::env::args()
            .nth(1)
            .unwrap_or_else(|| "TCI.tif".to_string());
        let input_path = PathBuf::from(input_path);
        let output_path = std::env::args()
            .nth(2)
            .map(PathBuf::from)
            .unwrap_or_else(|| default_output_path(&input_path));

        let max_dim = std::env::var("WARP_E2E_MAX_DIM")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0);

        println!("Reading GeoTIFF: {}", input_path.display());
        let started = Instant::now();
        let (ifd, tiles) = load_ifd_and_tiles(&input_path)?;
        let fetch_elapsed = started.elapsed();

        let width = ifd.image_width() as usize;
        let height = ifd.image_height() as usize;
        let bands = ifd.samples_per_pixel() as usize;

        let src_layout = match ifd.planar_configuration() {
            PlanarConfiguration::Chunky => RasterLayout::Chunky,
            PlanarConfiguration::Planar => RasterLayout::Planar,
            _ => return Err("unsupported PlanarConfiguration variant".into()),
        };

        println!(
            "Loaded metadata: {}x{} px, {} bands, layout={}, tiles={}",
            width,
            height,
            bands,
            src_layout.as_str(),
            tiles.len()
        );

        let src_crs = infer_crs(&ifd)?;
        let src_affine = infer_affine(&ifd)?;
        let src_grid = GridSpec::new(width, height, src_affine).with_crs(src_crs.clone());

        let nodata = ifd.gdal_nodata().and_then(parse_nodata);
        if let Some(n) = nodata {
            println!("Detected GDAL nodata: {n}");
        }

        let decode_started = Instant::now();
        let src_data = decode_and_stitch_tiles(&ifd, tiles, src_layout)?;
        let decode_elapsed = decode_started.elapsed();

        let src = RasterView::try_new_with_layout(&src_data, width, height, bands, src_layout)?;

        // Keep destination shape manageable when desired.
        let (dst_width, dst_height) = choose_destination_shape(width, height, max_dim);
        let dst_affine = infer_dst_3857_affine(&src_grid, dst_width, dst_height)?;
        let dst_grid = GridSpec::new(dst_width, dst_height, dst_affine).with_crs("EPSG:3857");

        let dst_to_src = ProjTransform::new_known_crs("EPSG:3857", &src_crs)?;

        let warp_started = Instant::now();
        let out = reproject(
            src,
            &src_grid,
            &dst_grid,
            Resample::Bilinear,
            &dst_to_src,
            nodata,
            NodataPolicy::PixelStrict,
        )?;
        let warp_elapsed = warp_started.elapsed();

        let write_started = Instant::now();
        write_tiff_u8(&output_path, &out, &dst_grid)?;
        let write_elapsed = write_started.elapsed();

        println!();
        println!("E2E summary:");
        println!("  source CRS: {src_crs}");
        println!("  source size: {}x{}x{}", width, height, bands);
        println!(
            "  dst CRS: {}",
            dst_grid.crs.as_deref().unwrap_or("unknown")
        );
        println!("  destination size: {}x{}x{}", dst_width, dst_height, bands);
        println!("  metadata+tile fetch: {:.3}s", fetch_elapsed.as_secs_f64());
        println!("  decode+stitch: {:.3}s", decode_elapsed.as_secs_f64());
        println!("  warp: {:.3}s", warp_elapsed.as_secs_f64());
        println!("  write tiff: {:.3}s", write_elapsed.as_secs_f64());
        println!("  output layout: {}", out.layout().as_str());
        println!("  output path: {}", output_path.display());
        println!(
            "  output first sample: {}",
            out.data().first().copied().unwrap_or(0.0)
        );
        println!("  output tags: GeoTIFF (ModelTransformation + GeoKeyDirectory)");

        // Planner integration is intentionally omitted in this first E2E example.
        Ok(())
    }

    fn default_output_path(input_path: &Path) -> PathBuf {
        let stem = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let mut out = input_path.to_path_buf();
        out.set_file_name(format!("{stem}_3857_warped.tif"));
        out
    }

    fn load_ifd_and_tiles(
        path: &Path,
    ) -> Result<(ImageFileDirectory, Vec<Tile>), Box<dyn std::error::Error>> {
        let abs = path.canonicalize()?;
        let parent = abs
            .parent()
            .ok_or_else(|| format!("input path has no parent: {}", abs.display()))?;
        let filename = abs
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid UTF-8 filename: {}", abs.display()))?;

        let store = Arc::new(LocalFileSystem::new_with_prefix(parent)?);
        let reader = ObjectReader::new(store, ObjectPath::from(filename));
        let cached = ReadaheadMetadataCache::new(reader.clone());

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;

        let (ifd, tiles) = runtime.block_on(async {
            let mut metadata_reader = TiffMetadataReader::try_open(&cached).await?;
            let mut ifds = metadata_reader.read_all_ifds(&cached).await?;
            let ifd = ifds.drain(..).next().ok_or_else(|| {
                async_tiff::error::AsyncTiffError::General("no IFD in TIFF".to_string())
            })?;

            let (x_count, y_count) = ifd.tile_count().ok_or_else(|| {
                async_tiff::error::AsyncTiffError::General(
                    "image is not tiled; this E2E example currently expects tiled TIFF".to_string(),
                )
            })?;

            let tile_ids: Vec<(usize, usize)> = (0..x_count)
                .flat_map(|x| (0..y_count).map(move |y| (x, y)))
                .collect();
            let (x_ids, y_ids): (Vec<usize>, Vec<usize>) = tile_ids.into_iter().unzip();

            let tiles = ifd.fetch_tiles(&x_ids, &y_ids, &reader).await?;
            Ok::<_, async_tiff::error::AsyncTiffError>((ifd, tiles))
        })?;

        Ok((ifd, tiles))
    }

    fn infer_crs(ifd: &ImageFileDirectory) -> Result<String, Box<dyn std::error::Error>> {
        let epsg = ifd
            .geo_key_directory()
            .and_then(|g| g.epsg_code())
            .ok_or_else(|| "missing GeoKeyDirectory EPSG code".to_string())?;
        Ok(format!("EPSG:{epsg}"))
    }

    fn infer_affine(ifd: &ImageFileDirectory) -> Result<Affine2D, Box<dyn std::error::Error>> {
        if let Some(transform) = ifd.model_transformation() {
            if transform.len() >= 16 {
                return Ok(Affine2D::new(
                    transform[0],
                    transform[1],
                    transform[3],
                    transform[4],
                    transform[5],
                    transform[7],
                ));
            }
            return Err("ModelTransformation tag has insufficient length".into());
        }

        let scale = ifd
            .model_pixel_scale()
            .ok_or_else(|| "missing ModelPixelScale and ModelTransformation tags".to_string())?;
        let tie = ifd
            .model_tiepoint()
            .ok_or_else(|| "missing ModelTiepoint and ModelTransformation tags".to_string())?;

        if scale.len() < 2 || tie.len() < 6 {
            return Err("invalid ModelPixelScale/ModelTiepoint length".into());
        }

        let sx = scale[0];
        let sy = scale[1];
        let tie_i = tie[0];
        let tie_j = tie[1];
        let tie_x = tie[3];
        let tie_y = tie[4];

        let c = tie_x - tie_i * sx;
        let f = tie_y + tie_j * sy;
        Ok(Affine2D::new(sx, 0.0, c, 0.0, -sy, f))
    }

    fn parse_nodata(value: &str) -> Option<f32> {
        if value.eq_ignore_ascii_case("nan") {
            Some(f32::NAN)
        } else {
            value.parse::<f32>().ok()
        }
    }

    fn choose_destination_shape(
        width: usize,
        height: usize,
        max_dim: Option<usize>,
    ) -> (usize, usize) {
        let Some(max_dim) = max_dim else {
            return (width, height);
        };

        if width <= max_dim && height <= max_dim {
            return (width, height);
        }

        let scale = (width.max(height) as f64) / (max_dim as f64);
        let out_w = ((width as f64) / scale).round().max(1.0) as usize;
        let out_h = ((height as f64) / scale).round().max(1.0) as usize;
        (out_w, out_h)
    }

    fn infer_dst_3857_affine(
        src_grid: &GridSpec,
        dst_width: usize,
        dst_height: usize,
    ) -> Result<Affine2D, Box<dyn std::error::Error>> {
        let src_to_dst = ProjTransform::new_known_crs(
            src_grid
                .crs
                .as_deref()
                .ok_or_else(|| "source CRS missing on grid".to_string())?,
            "EPSG:3857",
        )?;

        let corners = [
            src_grid.affine.map(0.0, 0.0),
            src_grid.affine.map(src_grid.width as f64, 0.0),
            src_grid.affine.map(0.0, src_grid.height as f64),
            src_grid
                .affine
                .map(src_grid.width as f64, src_grid.height as f64),
        ];

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (x, y) in corners {
            let (dx, dy) = src_to_dst
                .transform(x, y)
                .ok_or_else(|| "failed to transform source extent corner".to_string())?;
            min_x = min_x.min(dx);
            min_y = min_y.min(dy);
            max_x = max_x.max(dx);
            max_y = max_y.max(dy);
        }

        if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
            return Err("non-finite destination extent".into());
        }
        if max_x <= min_x || max_y <= min_y {
            return Err("invalid destination extent".into());
        }

        Ok(Affine2D::new(
            (max_x - min_x) / dst_width as f64,
            0.0,
            min_x,
            0.0,
            -(max_y - min_y) / dst_height as f64,
            max_y,
        ))
    }

    fn decode_and_stitch_tiles(
        ifd: &ImageFileDirectory,
        tiles: Vec<Tile>,
        layout: RasterLayout,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let width = ifd.image_width() as usize;
        let height = ifd.image_height() as usize;
        let bands = ifd.samples_per_pixel() as usize;
        let tile_width = ifd.tile_width().unwrap_or(ifd.image_width()) as usize;
        let tile_height = ifd.tile_height().unwrap_or(ifd.image_height()) as usize;
        let plane_size = width * height;

        let mut out = vec![0.0f32; width * height * bands];
        let decoder_registry = DecoderRegistry::default();

        for tile in tiles {
            let tx = tile.x();
            let ty = tile.y();
            let decoded = tile.decode(&decoder_registry)?;
            let shape = decoded.shape();

            let (tile_h, tile_w, data_layout) = if shape[0] == bands {
                // planar decoded tile shape: [bands, h, w]
                (shape[1], shape[2], RasterLayout::Planar)
            } else {
                // chunky decoded tile shape: [h, w, bands]
                (shape[0], shape[1], RasterLayout::Chunky)
            };

            let x_off = tx * tile_width;
            let y_off = ty * tile_height;
            if x_off >= width || y_off >= height {
                continue;
            }
            let copy_w = tile_w.min(width - x_off);
            let copy_h = tile_h.min(height - y_off);

            for row in 0..copy_h {
                for col in 0..copy_w {
                    for band in 0..bands {
                        let src_idx = match data_layout {
                            RasterLayout::Chunky => (row * tile_w + col) * bands + band,
                            RasterLayout::Planar => band * (tile_h * tile_w) + row * tile_w + col,
                        };
                        let value = typed_to_f32(decoded.data(), src_idx);
                        let gx = x_off + col;
                        let gy = y_off + row;
                        let dst_idx = match layout {
                            RasterLayout::Chunky => (gy * width + gx) * bands + band,
                            RasterLayout::Planar => band * plane_size + gy * width + gx,
                        };
                        out[dst_idx] = value;
                    }
                }
            }
        }

        Ok(out)
    }

    fn typed_to_f32(data: &TypedArray, idx: usize) -> f32 {
        match data {
            TypedArray::UInt8(v) => v[idx] as f32,
            TypedArray::UInt16(v) => v[idx] as f32,
            TypedArray::UInt32(v) => v[idx] as f32,
            TypedArray::UInt64(v) => v[idx] as f32,
            TypedArray::Int8(v) => v[idx] as f32,
            TypedArray::Int16(v) => v[idx] as f32,
            TypedArray::Int32(v) => v[idx] as f32,
            TypedArray::Int64(v) => v[idx] as f32,
            TypedArray::Float32(v) => v[idx],
            TypedArray::Float64(v) => v[idx] as f32,
        }
    }

    fn write_tiff_u8(
        path: &Path,
        raster: &RasterOwned,
        dst_grid: &GridSpec,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let width = raster.width();
        let height = raster.height();
        let bands = raster.bands();

        if !(bands == 1 || bands == 3) {
            return Err(format!(
                "TIFF writer currently supports 1-band (gray) or 3-band (RGB) output; got {bands}"
            )
            .into());
        }

        let len = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(bands))
            .ok_or_else(|| "output raster too large to encode".to_string())?;
        let mut interleaved = vec![0u8; len];

        match raster.layout() {
            RasterLayout::Chunky => {
                for (dst, src) in interleaved.iter_mut().zip(raster.data().iter().copied()) {
                    *dst = f32_to_u8(src);
                }
            }
            RasterLayout::Planar => {
                for y in 0..height {
                    for x in 0..width {
                        for band in 0..bands {
                            let src_idx = band * (width * height) + y * width + x;
                            let dst_idx = (y * width + x) * bands + band;
                            interleaved[dst_idx] = f32_to_u8(raster.data()[src_idx]);
                        }
                    }
                }
            }
        }

        write_geotiff_u8(path, width, height, bands, &interleaved, dst_grid)
    }

    fn f32_to_u8(v: f32) -> u8 {
        if !v.is_finite() {
            return 0;
        }
        v.round().clamp(0.0, 255.0) as u8
    }

    fn write_geotiff_u8(
        path: &Path,
        width: usize,
        height: usize,
        bands: usize,
        pixels: &[u8],
        dst_grid: &GridSpec,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(bands))
            .ok_or_else(|| "TIFF shape overflow".to_string())?;
        if pixels.len() != expected {
            return Err(format!(
                "TIFF data length mismatch: expected {}, got {}",
                expected,
                pixels.len()
            )
            .into());
        }

        let epsg = parse_epsg_code(dst_grid.crs.as_deref())
            .ok_or_else(|| "destination CRS must be EPSG:<code> for GeoTIFF output".to_string())?;

        let data_offset = 8usize;
        let ifd_offset = data_offset
            .checked_add(pixels.len())
            .ok_or_else(|| "TIFF offset overflow".to_string())?;
        let width_u32 = u32::try_from(width).map_err(|_| "width exceeds TIFF u32 limit")?;
        let height_u32 = u32::try_from(height).map_err(|_| "height exceeds TIFF u32 limit")?;
        let bytes_u32 =
            u32::try_from(pixels.len()).map_err(|_| "pixel data exceeds TIFF u32 limit")?;
        let photometric = if bands == 1 { 1u32 } else { 2u32 }; // 1=BlackIsZero, 2=RGB

        let mut entries = Vec::<IfdEntry>::new();
        entries.push(IfdEntry::new(256, 4, 1, width_u32)); // ImageWidth
        entries.push(IfdEntry::new(257, 4, 1, height_u32)); // ImageLength
        entries.push(IfdEntry::new(
            259, 3, 1, 1, // Compression=None
        ));
        entries.push(IfdEntry::new(262, 3, 1, photometric)); // PhotometricInterpretation
        entries.push(IfdEntry::new(273, 4, 1, 8)); // StripOffsets
        entries.push(IfdEntry::new(
            277,
            3,
            1,
            u32::try_from(bands).map_err(|_| "bands exceeds u32 limit")?,
        )); // SamplesPerPixel
        entries.push(IfdEntry::new(278, 4, 1, height_u32)); // RowsPerStrip
        entries.push(IfdEntry::new(279, 4, 1, bytes_u32)); // StripByteCounts
        entries.push(IfdEntry::new(284, 3, 1, 1)); // PlanarConfiguration=Chunky

        let geokeys = build_geo_key_directory(epsg);
        let model_transform = affine_to_model_transformation(dst_grid.affine);

        // BitsPerSample is inline for gray, out-of-line for RGB.
        let bits_count = u32::try_from(bands).map_err(|_| "bands exceeds u32 limit")?;
        entries.push(IfdEntry::new(258, 3, bits_count, 8));
        // ModelTransformationTag and GeoKeyDirectoryTag payloads are always out-of-line.
        entries.push(IfdEntry::new(
            34264, 12, 16, 0, // patched below
        ));
        entries.push(IfdEntry::new(
            34735,
            3,
            u32::try_from(geokeys.len()).map_err(|_| "GeoKeyDirectory too large")?,
            0, // patched below
        ));

        entries.sort_by_key(|e| e.tag);

        let entry_count =
            u16::try_from(entries.len()).map_err(|_| "too many IFD entries for classic TIFF")?;
        let ifd_size = 2usize + usize::from(entry_count) * 12 + 4;

        let mut extra = Vec::<u8>::new();

        let mut push_extra =
            |bytes: &[u8], align: usize| -> Result<u32, Box<dyn std::error::Error>> {
                while align > 1 && (extra.len() % align != 0) {
                    extra.push(0);
                }
                let absolute = ifd_offset
                    .checked_add(ifd_size)
                    .and_then(|v| v.checked_add(extra.len()))
                    .ok_or_else(|| "TIFF extra-data offset overflow".to_string())?;
                let absolute_u32 = u32::try_from(absolute)
                    .map_err(|_| "TIFF too large for classic 32-bit offsets")?;
                extra.extend_from_slice(bytes);
                Ok(absolute_u32)
            };

        if bands == 3 {
            let mut bits_bytes = Vec::with_capacity(6);
            for _ in 0..3 {
                bits_bytes.extend_from_slice(&8u16.to_le_bytes());
            }
            let bits_offset = push_extra(&bits_bytes, 2)?;
            let bits_entry = entries
                .iter_mut()
                .find(|e| e.tag == 258)
                .ok_or_else(|| "internal error: missing BitsPerSample entry".to_string())?;
            bits_entry.value_or_offset = bits_offset;
        }

        let mut transform_bytes = Vec::with_capacity(16 * 8);
        for value in model_transform {
            transform_bytes.extend_from_slice(&value.to_le_bytes());
        }
        let transform_offset = push_extra(&transform_bytes, 8)?;
        let transform_entry = entries
            .iter_mut()
            .find(|e| e.tag == 34264)
            .ok_or_else(|| "internal error: missing ModelTransformation entry".to_string())?;
        transform_entry.value_or_offset = transform_offset;

        let mut geokey_bytes = Vec::with_capacity(geokeys.len() * 2);
        for key in geokeys {
            geokey_bytes.extend_from_slice(&key.to_le_bytes());
        }
        let geokey_offset = push_extra(&geokey_bytes, 2)?;
        let geokey_entry = entries
            .iter_mut()
            .find(|e| e.tag == 34735)
            .ok_or_else(|| "internal error: missing GeoKeyDirectory entry".to_string())?;
        geokey_entry.value_or_offset = geokey_offset;

        let ifd_offset_u32 =
            u32::try_from(ifd_offset).map_err(|_| "TIFF too large for classic 32-bit offsets")?;

        let mut writer = BufWriter::new(File::create(path)?);

        // TIFF header ("II", magic 42, offset to first IFD)
        writer.write_all(b"II")?;
        write_u16_le(&mut writer, 42)?;
        write_u32_le(&mut writer, ifd_offset_u32)?;

        // Single-strip uncompressed pixel data
        writer.write_all(pixels)?;

        write_u16_le(&mut writer, entry_count)?;
        for entry in entries {
            write_ifd_entry(
                &mut writer,
                entry.tag,
                entry.field_type,
                entry.count,
                entry.value_or_offset,
            )?;
        }
        write_u32_le(&mut writer, 0)?; // no next IFD
        writer.write_all(&extra)?;
        writer.flush()?;
        Ok(())
    }

    #[derive(Clone, Copy)]
    struct IfdEntry {
        tag: u16,
        field_type: u16,
        count: u32,
        value_or_offset: u32,
    }

    impl IfdEntry {
        fn new(tag: u16, field_type: u16, count: u32, value_or_offset: u32) -> Self {
            Self {
                tag,
                field_type,
                count,
                value_or_offset,
            }
        }
    }

    fn parse_epsg_code(crs: Option<&str>) -> Option<u16> {
        let crs = crs?;
        let code = crs.strip_prefix("EPSG:")?;
        code.parse::<u16>().ok()
    }

    fn build_geo_key_directory(epsg: u16) -> Vec<u16> {
        // GeoKeyDirectoryTag header: [KeyDirectoryVersion, KeyRevision, MinorRevision, NumberOfKeys]
        // Then 4-tuples: [KeyID, TIFFTagLocation, Count, Value_Offset].
        //
        // Keep this minimal but standards-compliant: model type, raster type, and EPSG code key.
        let is_geographic = (4000..5000).contains(&epsg);
        if is_geographic {
            vec![
                1, 1, 0, 3, // header
                1024, 0, 1, 2, // GTModelTypeGeoKey = Geographic
                1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
                2048, 0, 1, epsg, // GeographicTypeGeoKey
            ]
        } else {
            vec![
                1, 1, 0, 3, // header
                1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
                1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
                3072, 0, 1, epsg, // ProjectedCSTypeGeoKey
            ]
        }
    }

    fn affine_to_model_transformation(affine: Affine2D) -> [f64; 16] {
        [
            affine.a, affine.b, 0.0, affine.c, affine.d, affine.e, 0.0, affine.f, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn write_ifd_entry<W: Write>(
        writer: &mut W,
        tag: u16,
        field_type: u16,
        count: u32,
        value_or_offset: u32,
    ) -> std::io::Result<()> {
        write_u16_le(writer, tag)?;
        write_u16_le(writer, field_type)?;
        write_u32_le(writer, count)?;
        write_u32_le(writer, value_or_offset)?;
        Ok(())
    }

    fn write_u16_le<W: Write>(writer: &mut W, value: u16) -> std::io::Result<()> {
        writer.write_all(&value.to_le_bytes())
    }

    fn write_u32_le<W: Write>(writer: &mut W, value: u32) -> std::io::Result<()> {
        writer.write_all(&value.to_le_bytes())
    }
}
