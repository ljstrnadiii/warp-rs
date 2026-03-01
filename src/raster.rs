use crate::{ToF32, WarpError};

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

    pub fn as_ndarray_bhw(&self) -> ndarray::ArrayView3<'a, f32> {
        match self.layout {
            RasterLayout::Planar => {
                ndarray::ArrayView3::from_shape((self.bands, self.height, self.width), self.data)
                    .expect("RasterView shape was validated at construction")
            }
            RasterLayout::Chunky => {
                ndarray::ArrayView3::from_shape((self.height, self.width, self.bands), self.data)
                    .expect("RasterView shape was validated at construction")
                    .permuted_axes([2, 0, 1])
            }
        }
    }

    pub fn to_ndarray_bhw_owned(&self) -> ndarray::Array3<f32> {
        self.as_ndarray_bhw().to_owned()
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

    pub fn try_new_typed<T: ToF32>(
        data: &[T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_typed_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_typed_with_layout<T: ToF32>(
        data: &[T],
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

        let casted = data.iter().copied().map(ToF32::to_f32).collect();
        Self::try_new_with_layout(casted, width, height, bands, layout)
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

    pub fn as_ndarray_bhw(&self) -> ndarray::ArrayView3<'_, f32> {
        self.view().as_ndarray_bhw()
    }

    pub fn to_ndarray_bhw_owned(&self) -> ndarray::Array3<f32> {
        self.as_ndarray_bhw().to_owned()
    }

    pub fn as_ndarray_bhw_mut(&mut self) -> ndarray::ArrayViewMut3<'_, f32> {
        match self.layout {
            RasterLayout::Planar => ndarray::ArrayViewMut3::from_shape(
                (self.bands, self.height, self.width),
                self.data.as_mut_slice(),
            )
            .expect("RasterOwned shape was validated at construction"),
            RasterLayout::Chunky => ndarray::ArrayViewMut3::from_shape(
                (self.height, self.width, self.bands),
                self.data.as_mut_slice(),
            )
            .expect("RasterOwned shape was validated at construction")
            .permuted_axes([2, 0, 1]),
        }
    }

    pub fn from_ndarray_bhw(data: ndarray::Array3<f32>, layout: RasterLayout) -> Self {
        let (bands, height, width) = data.dim();
        let flat = match layout {
            RasterLayout::Planar => data.into_iter().collect(),
            RasterLayout::Chunky => {
                let mut out = Vec::with_capacity(width * height * bands);
                for y in 0..height {
                    for x in 0..width {
                        for band in 0..bands {
                            out.push(data[[band, y, x]]);
                        }
                    }
                }
                out
            }
        };

        Self {
            data: flat,
            width,
            height,
            bands,
            layout,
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

    #[test]
    fn ndarray_adapter_planar_has_expected_shape_and_values() {
        let planar = vec![
            1.0, 2.0, 3.0, 4.0, //
            10.0, 20.0, 30.0, 40.0,
        ];
        let view = RasterView::try_new_planar(&planar, 2, 2, 2).unwrap();
        let arr = view.as_ndarray_bhw();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[0, 1, 1]], 4.0);
        assert_eq!(arr[[1, 1, 0]], 30.0);
        assert_eq!(arr.as_ptr(), planar.as_ptr());
    }

    #[test]
    fn ndarray_adapter_chunky_maps_to_bhw_view() {
        let chunky = vec![
            1.0, 10.0, 2.0, 20.0, //
            3.0, 30.0, 4.0, 40.0,
        ];
        let view = RasterView::try_new_chunky(&chunky, 2, 2, 2).unwrap();
        let arr = view.as_ndarray_bhw();
        assert_eq!(arr.shape(), &[2, 2, 2]);
        assert_eq!(arr[[0, 0, 1]], 2.0);
        assert_eq!(arr[[1, 1, 0]], 30.0);
    }

    #[test]
    fn raster_owned_from_ndarray_chunky_roundtrip() {
        let arr = ndarray::Array3::from_shape_vec(
            (2, 2, 2),
            vec![
                1.0, 2.0, 3.0, 4.0, //
                10.0, 20.0, 30.0, 40.0,
            ],
        )
        .unwrap();

        let owned = RasterOwned::from_ndarray_bhw(arr.clone(), RasterLayout::Chunky);
        assert_eq!(
            owned.data(),
            &[
                1.0, 10.0, 2.0, 20.0, //
                3.0, 30.0, 4.0, 40.0
            ]
        );
        assert_eq!(owned.to_ndarray_bhw_owned(), arr);
    }

    #[test]
    fn typed_constructor_supports_f32() {
        let src = [1.0f32, 2.0, 3.0, 4.0];
        let owned = RasterOwned::try_new_typed(&src, 2, 2, 1).unwrap();
        assert_eq!(owned.data(), &src);
    }

    #[test]
    fn typed_constructor_supports_integer_family() {
        let u8_src = [1u8, 2, 3, 4];
        let i16_src = [-1i16, 2, -3, 4];

        let u8_owned = RasterOwned::try_new_typed(&u8_src, 2, 2, 1).unwrap();
        let i16_owned = RasterOwned::try_new_typed(&i16_src, 2, 2, 1).unwrap();

        assert_eq!(u8_owned.data(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(i16_owned.data(), &[-1.0, 2.0, -3.0, 4.0]);
    }

    #[test]
    fn typed_constructor_supports_f64() {
        let src = [1.25f64, 2.5, -3.75, 4.0];
        let owned = RasterOwned::try_new_typed(&src, 2, 2, 1).unwrap();
        assert_eq!(owned.data(), &[1.25, 2.5, -3.75, 4.0]);
    }

    #[test]
    fn typed_constructor_supports_bool() {
        let src = [true, false, true, false];
        let owned = RasterOwned::try_new_typed(&src, 2, 2, 1).unwrap();
        assert_eq!(owned.data(), &[1.0, 0.0, 1.0, 0.0]);
    }
}
