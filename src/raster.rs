use crate::WarpError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterLayout {
    /// Pixel-interleaved: [y][x][band]
    Chunky,
    /// Band-interleaved planes: [band][y][x]
    Planar,
}

impl RasterLayout {
    pub const ALL: [Self; 2] = [Self::Chunky, Self::Planar];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chunky => "Chunky",
            Self::Planar => "Planar",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RasterView<'a> {
    data: &'a [f32],
    width: usize,
    height: usize,
    bands: usize,
    layout: RasterLayout,
}

impl<'a> RasterView<'a> {
    pub fn try_new(
        data: &'a [f32],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_with_layout(
        data: &'a [f32],
        width: usize,
        height: usize,
        bands: usize,
        layout: RasterLayout,
    ) -> Result<Self, WarpError> {
        let expected = width.saturating_mul(height).saturating_mul(bands);
        let actual = data.len();
        if expected != actual {
            return Err(WarpError::SourceShapeMismatch { expected, actual });
        }

        Ok(Self {
            data,
            width,
            height,
            bands,
            layout,
        })
    }

    pub fn try_new_chunky(
        data: &'a [f32],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_planar(
        data: &'a [f32],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Planar)
    }

    pub fn data(&self) -> &'a [f32] {
        self.data
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn bands(&self) -> usize {
        self.bands
    }

    pub fn layout(&self) -> RasterLayout {
        self.layout
    }

    pub fn index(&self, x: usize, y: usize, band: usize) -> usize {
        match self.layout {
            RasterLayout::Chunky => (y * self.width + x) * self.bands + band,
            RasterLayout::Planar => band * (self.width * self.height) + y * self.width + x,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RasterOwned {
    data: Vec<f32>,
    width: usize,
    height: usize,
    bands: usize,
    layout: RasterLayout,
}

impl RasterOwned {
    pub fn try_new(
        data: Vec<f32>,
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_with_layout(
        data: Vec<f32>,
        width: usize,
        height: usize,
        bands: usize,
        layout: RasterLayout,
    ) -> Result<Self, WarpError> {
        let expected = width.saturating_mul(height).saturating_mul(bands);
        let actual = data.len();
        if expected != actual {
            return Err(WarpError::SourceShapeMismatch { expected, actual });
        }

        Ok(Self {
            data,
            width,
            height,
            bands,
            layout,
        })
    }

    pub fn from_filled(width: usize, height: usize, bands: usize, fill: f32) -> Self {
        Self::from_filled_with_layout(width, height, bands, fill, RasterLayout::Chunky)
    }

    pub fn from_filled_with_layout(
        width: usize,
        height: usize,
        bands: usize,
        fill: f32,
        layout: RasterLayout,
    ) -> Self {
        let len: usize = width.saturating_mul(height).saturating_mul(bands);
        Self {
            data: vec![fill; len],
            width,
            height,
            bands,
            layout,
        }
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_inner(self) -> Vec<f32> {
        self.data
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn bands(&self) -> usize {
        self.bands
    }

    pub fn layout(&self) -> RasterLayout {
        self.layout
    }

    pub fn index(&self, x: usize, y: usize, band: usize) -> usize {
        match self.layout {
            RasterLayout::Chunky => (y * self.width + x) * self.bands + band,
            RasterLayout::Planar => band * (self.width * self.height) + y * self.width + x,
        }
    }

    pub fn view(&self) -> RasterView<'_> {
        RasterView {
            data: &self.data,
            width: self.width,
            height: self.height,
            bands: self.bands,
            layout: self.layout,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunky_and_planar_indexing_match_same_logical_pixel_values() {
        // logical image: width=2, height=2, bands=2
        // pixel order values:
        // (0,0): [1,10], (1,0): [2,20], (0,1): [3,30], (1,1): [4,40]
        let chunky = vec![
            1.0, 10.0, 2.0, 20.0, //
            3.0, 30.0, 4.0, 40.0,
        ];
        let planar = vec![
            1.0, 2.0, 3.0, 4.0, //
            10.0, 20.0, 30.0, 40.0,
        ];

        let view_chunky = RasterView::try_new_chunky(&chunky, 2, 2, 2).unwrap();
        let view_planar = RasterView::try_new_planar(&planar, 2, 2, 2).unwrap();

        for y in 0..2 {
            for x in 0..2 {
                for b in 0..2 {
                    let a = view_chunky.data()[view_chunky.index(x, y, b)];
                    let p = view_planar.data()[view_planar.index(x, y, b)];
                    assert_eq!(a, p);
                }
            }
        }
    }

    #[test]
    fn raster_view_is_zero_copy_borrow_for_planar() {
        let src = vec![1.0, 2.0, 3.0, 4.0];
        let view = RasterView::try_new_planar(&src, 2, 2, 1).unwrap();
        assert_eq!(view.data().as_ptr(), src.as_ptr());
    }

    #[test]
    fn owned_layout_controls_indexing() {
        let data_planar = vec![
            1.0, 2.0, 3.0, 4.0, //
            10.0, 20.0, 30.0, 40.0,
        ];
        let r =
            RasterOwned::try_new_with_layout(data_planar, 2, 2, 2, RasterLayout::Planar).unwrap();
        assert_eq!(r.layout(), RasterLayout::Planar);
        assert_eq!(r.data()[r.index(1, 1, 0)], 4.0);
        assert_eq!(r.data()[r.index(1, 1, 1)], 40.0);
    }
}
