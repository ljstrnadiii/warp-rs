use std::collections::BTreeSet;

use crate::{CoordinateTransform, GridSpec, Resample, WarpError};

/// Source raster tile storage layout.
///
/// `Chunky` matches pixel-interleaved tiles (`[y][x][band]`).
/// `Planar` matches band-separated tiles (`[band][y][x]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTileLayout {
    Chunky,
    Planar,
}

/// Source tile geometry and layout metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceTiling {
    pub tile_width: usize,
    pub tile_height: usize,
    pub layout: SourceTileLayout,
}

impl SourceTiling {
    pub const fn new(tile_width: usize, tile_height: usize, layout: SourceTileLayout) -> Self {
        Self {
            tile_width,
            tile_height,
            layout,
        }
    }

    /// Build tiling metadata from TIFF-like metadata fields.
    ///
    /// If `tile_width` and `tile_height` are present, this is tiled imagery.
    /// Otherwise it is treated as stripped imagery with tile width = `image_width` and
    /// tile height = `rows_per_strip.unwrap_or(image_height)`.
    pub fn from_tiff_like(
        image_width: usize,
        image_height: usize,
        tile_width: Option<usize>,
        tile_height: Option<usize>,
        rows_per_strip: Option<usize>,
        layout: SourceTileLayout,
    ) -> Self {
        match (tile_width, tile_height) {
            (Some(w), Some(h)) => Self::new(w.max(1), h.max(1), layout),
            _ => {
                let h = rows_per_strip.unwrap_or(image_height).max(1);
                Self::new(image_width.max(1), h, layout)
            }
        }
    }
}

/// A rectangular pixel window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelWindow {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl PixelWindow {
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn x_end(self) -> usize {
        self.x + self.width
    }

    pub const fn y_end(self) -> usize {
        self.y + self.height
    }
}

/// A destination work tile and its conservative required source window.
///
/// `src_window = None` means no source samples are reachable for this destination tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarpWorkTile {
    pub dst_x: usize,
    pub dst_y: usize,
    pub dst_width: usize,
    pub dst_height: usize,
    pub src_window: Option<PixelWindow>,
}

impl WarpWorkTile {
    /// Compute source tile cache keys required by this work tile.
    ///
    /// `band_count` is used only for `Planar` layout.
    pub fn source_tile_keys(
        &self,
        tiling: SourceTiling,
        band_count: usize,
    ) -> Vec<SourceTileCacheKey> {
        let Some(window) = self.src_window else {
            return Vec::new();
        };
        let tile_w = tiling.tile_width.max(1);
        let tile_h = tiling.tile_height.max(1);

        if window.width == 0 || window.height == 0 {
            return Vec::new();
        }

        let tx0 = window.x / tile_w;
        let ty0 = window.y / tile_h;
        let tx1 = (window.x_end() - 1) / tile_w;
        let ty1 = (window.y_end() - 1) / tile_h;

        let mut out = Vec::new();
        match tiling.layout {
            SourceTileLayout::Chunky => {
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        out.push(SourceTileCacheKey::Chunky {
                            tile_x: tx,
                            tile_y: ty,
                        });
                    }
                }
            }
            SourceTileLayout::Planar => {
                for band in 0..band_count {
                    for ty in ty0..=ty1 {
                        for tx in tx0..=tx1 {
                            out.push(SourceTileCacheKey::Planar {
                                band,
                                tile_x: tx,
                                tile_y: ty,
                            });
                        }
                    }
                }
            }
        }
        out
    }
}

/// Cache key for a source tile payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SourceTileCacheKey {
    Chunky {
        tile_x: usize,
        tile_y: usize,
    },
    Planar {
        band: usize,
        tile_x: usize,
        tile_y: usize,
    },
}

/// Build destination work tiles with conservative source pixel windows.
///
/// The source window estimate samples the destination tile perimeter and expands by
/// resampling support. This is intended for I/O planning and caching, not exact clipping.
pub fn plan_reproject_work(
    src_grid: &GridSpec,
    dst_grid: &GridSpec,
    dst_tile_width: usize,
    dst_tile_height: usize,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
) -> Result<Vec<WarpWorkTile>, WarpError> {
    let inv_src_affine = src_grid
        .affine
        .inverse()
        .ok_or(WarpError::NonInvertibleSourceAffine)?;

    let tile_w = dst_tile_width.max(1);
    let tile_h = dst_tile_height.max(1);

    let mut out = Vec::new();
    let mut y = 0usize;
    while y < dst_grid.height {
        let h = tile_h.min(dst_grid.height - y);
        let mut x = 0usize;
        while x < dst_grid.width {
            let w = tile_w.min(dst_grid.width - x);
            let src_window = estimate_source_window(
                src_grid,
                dst_grid,
                inv_src_affine,
                x,
                y,
                w,
                h,
                resample,
                dst_to_src,
            );
            out.push(WarpWorkTile {
                dst_x: x,
                dst_y: y,
                dst_width: w,
                dst_height: h,
                src_window,
            });
            x += tile_w;
        }
        y += tile_h;
    }

    Ok(out)
}

/// Collect unique source tile cache keys for a batch of work tiles.
pub fn collect_source_tile_cache_keys(
    work_tiles: &[WarpWorkTile],
    tiling: SourceTiling,
    band_count: usize,
) -> Vec<SourceTileCacheKey> {
    let mut set = BTreeSet::new();
    for tile in work_tiles {
        for key in tile.source_tile_keys(tiling, band_count) {
            set.insert(key);
        }
    }
    set.into_iter().collect()
}

#[allow(clippy::too_many_arguments)]
fn estimate_source_window(
    src_grid: &GridSpec,
    dst_grid: &GridSpec,
    inv_src_affine: crate::Affine2D,
    dst_x: usize,
    dst_y: usize,
    dst_w: usize,
    dst_h: usize,
    resample: Resample,
    dst_to_src: &dyn CoordinateTransform,
) -> Option<PixelWindow> {
    if dst_w == 0 || dst_h == 0 {
        return None;
    }

    let x0 = dst_x;
    let y0 = dst_y;
    let x1 = dst_x + dst_w - 1;
    let y1 = dst_y + dst_h - 1;

    let mut min_px = f64::INFINITY;
    let mut min_py = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    let mut max_py = f64::NEG_INFINITY;
    let mut seen = false;

    for x in x0..=x1 {
        sample_point(
            dst_grid,
            inv_src_affine,
            dst_to_src,
            x,
            y0,
            &mut min_px,
            &mut min_py,
            &mut max_px,
            &mut max_py,
            &mut seen,
        );
        if y1 != y0 {
            sample_point(
                dst_grid,
                inv_src_affine,
                dst_to_src,
                x,
                y1,
                &mut min_px,
                &mut min_py,
                &mut max_px,
                &mut max_py,
                &mut seen,
            );
        }
    }

    if y1 > y0 + 1 {
        for y in (y0 + 1)..=(y1 - 1) {
            sample_point(
                dst_grid,
                inv_src_affine,
                dst_to_src,
                x0,
                y,
                &mut min_px,
                &mut min_py,
                &mut max_px,
                &mut max_py,
                &mut seen,
            );
            if x1 != x0 {
                sample_point(
                    dst_grid,
                    inv_src_affine,
                    dst_to_src,
                    x1,
                    y,
                    &mut min_px,
                    &mut min_py,
                    &mut max_px,
                    &mut max_py,
                    &mut seen,
                );
            }
        }
    }

    if !seen {
        return None;
    }

    let support = match resample {
        Resample::Nearest => 0.5,
        Resample::Bilinear => 1.0,
        // Conservative placeholder support for staged methods.
        // Average/Sum support is scale-dependent in full implementations.
        Resample::Cubic => 2.0,
        Resample::Average | Resample::Sum => 1.0,
    };

    let src_x0 = (min_px - support).floor() as isize;
    let src_y0 = (min_py - support).floor() as isize;
    let src_x1 = (max_px + support).ceil() as isize;
    let src_y1 = (max_py + support).ceil() as isize;

    let x_start = src_x0.max(0) as usize;
    let y_start = src_y0.max(0) as usize;
    let x_end = (src_x1 + 1).max(0).min(src_grid.width as isize) as usize;
    let y_end = (src_y1 + 1).max(0).min(src_grid.height as isize) as usize;

    if x_end <= x_start || y_end <= y_start {
        return None;
    }

    Some(PixelWindow::new(
        x_start,
        y_start,
        x_end - x_start,
        y_end - y_start,
    ))
}

#[allow(clippy::too_many_arguments)]
fn sample_point(
    dst_grid: &GridSpec,
    inv_src_affine: crate::Affine2D,
    dst_to_src: &dyn CoordinateTransform,
    x: usize,
    y: usize,
    min_px: &mut f64,
    min_py: &mut f64,
    max_px: &mut f64,
    max_py: &mut f64,
    seen: &mut bool,
) {
    let (world_x, world_y) = dst_grid.affine.map(x as f64 + 0.5, y as f64 + 0.5);
    let Some((src_world_x, src_world_y)) = dst_to_src.transform(world_x, world_y) else {
        return;
    };
    let (src_px_x, src_px_y) = inv_src_affine.map(src_world_x, src_world_y);
    *min_px = min_px.min(src_px_x);
    *min_py = min_py.min(src_px_y);
    *max_px = max_px.max(src_px_x);
    *max_py = max_py.max(src_px_y);
    *seen = true;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Affine2D, IdentityTransform};

    #[derive(Debug)]
    struct NoopNoneTransform;

    impl CoordinateTransform for NoopNoneTransform {
        fn transform(&self, _x: f64, _y: f64) -> Option<(f64, f64)> {
            None
        }
    }

    #[test]
    fn work_tile_keys_chunky_cover_expected_tile_range() {
        let tile = WarpWorkTile {
            dst_x: 0,
            dst_y: 0,
            dst_width: 256,
            dst_height: 256,
            src_window: Some(PixelWindow::new(256, 256, 300, 260)),
        };

        let keys = tile.source_tile_keys(SourceTiling::new(256, 256, SourceTileLayout::Chunky), 3);
        assert_eq!(
            keys,
            vec![
                SourceTileCacheKey::Chunky {
                    tile_x: 1,
                    tile_y: 1
                },
                SourceTileCacheKey::Chunky {
                    tile_x: 2,
                    tile_y: 1
                },
                SourceTileCacheKey::Chunky {
                    tile_x: 1,
                    tile_y: 2
                },
                SourceTileCacheKey::Chunky {
                    tile_x: 2,
                    tile_y: 2
                },
            ]
        );
    }

    #[test]
    fn work_tile_keys_planar_include_bands() {
        let tile = WarpWorkTile {
            dst_x: 0,
            dst_y: 0,
            dst_width: 256,
            dst_height: 256,
            src_window: Some(PixelWindow::new(0, 0, 256, 256)),
        };
        let keys = tile.source_tile_keys(SourceTiling::new(256, 256, SourceTileLayout::Planar), 2);
        assert_eq!(
            keys,
            vec![
                SourceTileCacheKey::Planar {
                    band: 0,
                    tile_x: 0,
                    tile_y: 0
                },
                SourceTileCacheKey::Planar {
                    band: 1,
                    tile_x: 0,
                    tile_y: 0
                },
            ]
        );
    }

    #[test]
    fn collect_keys_deduplicates() {
        let tiles = vec![
            WarpWorkTile {
                dst_x: 0,
                dst_y: 0,
                dst_width: 1,
                dst_height: 1,
                src_window: Some(PixelWindow::new(0, 0, 256, 256)),
            },
            WarpWorkTile {
                dst_x: 1,
                dst_y: 0,
                dst_width: 1,
                dst_height: 1,
                src_window: Some(PixelWindow::new(0, 0, 128, 128)),
            },
        ];
        let keys = collect_source_tile_cache_keys(
            &tiles,
            SourceTiling::new(256, 256, SourceTileLayout::Chunky),
            1,
        );
        assert_eq!(
            keys,
            vec![SourceTileCacheKey::Chunky {
                tile_x: 0,
                tile_y: 0
            }]
        );
    }

    #[test]
    fn planner_identity_produces_expected_tile_count() {
        let src_grid = GridSpec::new(512, 512, Affine2D::identity());
        let dst_grid = GridSpec::new(512, 512, Affine2D::identity());
        let tiles = plan_reproject_work(
            &src_grid,
            &dst_grid,
            256,
            256,
            Resample::Nearest,
            &IdentityTransform,
        )
        .unwrap();
        assert_eq!(tiles.len(), 4);
        assert!(tiles.iter().all(|t| t.src_window.is_some()));
    }

    #[test]
    fn planner_no_reachable_source_produces_empty_source_windows() {
        let src_grid = GridSpec::new(128, 128, Affine2D::identity());
        let dst_grid = GridSpec::new(128, 128, Affine2D::identity());
        let tiles = plan_reproject_work(
            &src_grid,
            &dst_grid,
            64,
            64,
            Resample::Nearest,
            &NoopNoneTransform,
        )
        .unwrap();
        assert_eq!(tiles.len(), 4);
        assert!(tiles.iter().all(|t| t.src_window.is_none()));
    }

    #[test]
    fn tiff_like_tiling_handles_tiled_and_stripped_inputs() {
        let tiled = SourceTiling::from_tiff_like(
            4096,
            4096,
            Some(512),
            Some(512),
            None,
            SourceTileLayout::Chunky,
        );
        assert_eq!(tiled.tile_width, 512);
        assert_eq!(tiled.tile_height, 512);

        let stripped = SourceTiling::from_tiff_like(
            4096,
            4096,
            None,
            None,
            Some(128),
            SourceTileLayout::Chunky,
        );
        assert_eq!(stripped.tile_width, 4096);
        assert_eq!(stripped.tile_height, 128);
    }
}
