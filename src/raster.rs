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

fn expected_len(width: usize, height: usize, bands: usize) -> usize {
    width.saturating_mul(height).saturating_mul(bands)
}

fn shape_for_layout(
    width: usize,
    height: usize,
    bands: usize,
    layout: RasterLayout,
) -> (usize, usize, usize) {
    match layout {
        RasterLayout::Chunky => (height, width, bands),
        RasterLayout::Planar => (bands, height, width),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RasterView<'a, T = f32> {
    data: ndarray::ArrayView3<'a, T>,
    layout: RasterLayout,
}

impl<'a, T> RasterView<'a, T> {
    pub fn try_new(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_with_layout(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
        layout: RasterLayout,
    ) -> Result<Self, WarpError> {
        let expected = expected_len(width, height, bands);
        let actual = data.len();
        if expected != actual {
            return Err(WarpError::SourceShapeMismatch { expected, actual });
        }

        let shaped =
            ndarray::ArrayView3::from_shape(shape_for_layout(width, height, bands, layout), data)
                .expect("RasterView shape was validated at construction");

        Ok(Self {
            data: shaped,
            layout,
        })
    }

    pub fn try_new_chunky(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_planar(
        data: &'a [T],
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Planar)
    }

    pub fn data(&self) -> &[T] {
        self.data
            .as_slice_memory_order()
            .expect("RasterView storage must be contiguous")
    }

    pub fn width(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().1,
            RasterLayout::Planar => self.data.dim().2,
        }
    }

    pub fn height(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().0,
            RasterLayout::Planar => self.data.dim().1,
        }
    }

    pub fn bands(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().2,
            RasterLayout::Planar => self.data.dim().0,
        }
    }

    pub fn layout(&self) -> RasterLayout {
        self.layout
    }

    pub fn as_ndarray_bhw(&self) -> ndarray::ArrayView3<'a, T> {
        match self.layout {
            RasterLayout::Planar => self.data,
            RasterLayout::Chunky => self.data.permuted_axes([2, 0, 1]),
        }
    }

    pub fn to_ndarray_bhw_owned(&self) -> ndarray::Array3<T>
    where
        T: Clone,
    {
        self.as_ndarray_bhw().to_owned()
    }

    pub fn index(&self, x: usize, y: usize, band: usize) -> usize {
        match self.layout {
            RasterLayout::Chunky => (y * self.width() + x) * self.bands() + band,
            RasterLayout::Planar => band * (self.width() * self.height()) + y * self.width() + x,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RasterOwned<T = f32> {
    data: ndarray::Array3<T>,
    layout: RasterLayout,
}

impl<T> RasterOwned<T> {
    pub fn try_new(
        data: Vec<T>,
        width: usize,
        height: usize,
        bands: usize,
    ) -> Result<Self, WarpError> {
        Self::try_new_with_layout(data, width, height, bands, RasterLayout::Chunky)
    }

    pub fn try_new_with_layout(
        data: Vec<T>,
        width: usize,
        height: usize,
        bands: usize,
        layout: RasterLayout,
    ) -> Result<Self, WarpError> {
        let expected = expected_len(width, height, bands);
        let actual = data.len();
        if expected != actual {
            return Err(WarpError::SourceShapeMismatch { expected, actual });
        }

        let shaped =
            ndarray::Array3::from_shape_vec(shape_for_layout(width, height, bands, layout), data)
                .expect("RasterOwned shape was validated at construction");

        Ok(Self {
            data: shaped,
            layout,
        })
    }

    pub fn data(&self) -> &[T] {
        self.data
            .as_slice_memory_order()
            .expect("RasterOwned storage must be contiguous")
    }

    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
            .as_slice_memory_order_mut()
            .expect("RasterOwned storage must be contiguous")
    }

    pub fn into_inner(self) -> Vec<T> {
        let (data, offset) = self.data.into_raw_vec_and_offset();
        debug_assert_eq!(offset, Some(0));
        data
    }

    pub fn width(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().1,
            RasterLayout::Planar => self.data.dim().2,
        }
    }

    pub fn height(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().0,
            RasterLayout::Planar => self.data.dim().1,
        }
    }

    pub fn bands(&self) -> usize {
        match self.layout {
            RasterLayout::Chunky => self.data.dim().2,
            RasterLayout::Planar => self.data.dim().0,
        }
    }

    pub fn layout(&self) -> RasterLayout {
        self.layout
    }

    pub fn index(&self, x: usize, y: usize, band: usize) -> usize {
        match self.layout {
            RasterLayout::Chunky => (y * self.width() + x) * self.bands() + band,
            RasterLayout::Planar => band * (self.width() * self.height()) + y * self.width() + x,
        }
    }

    pub fn view(&self) -> RasterView<'_, T> {
        RasterView {
            data: self.data.view(),
            layout: self.layout,
        }
    }

    pub fn as_ndarray_bhw(&self) -> ndarray::ArrayView3<'_, T> {
        self.view().as_ndarray_bhw()
    }

    pub fn as_ndarray_bhw_mut(&mut self) -> ndarray::ArrayViewMut3<'_, T> {
        match self.layout {
            RasterLayout::Planar => self.data.view_mut(),
            RasterLayout::Chunky => self.data.view_mut().permuted_axes([2, 0, 1]),
        }
    }
}

impl<T> RasterOwned<T>
where
    T: Clone,
{
    pub fn from_filled(width: usize, height: usize, bands: usize, fill: T) -> Self {
        Self::from_filled_with_layout(width, height, bands, fill, RasterLayout::Chunky)
    }

    pub fn from_filled_with_layout(
        width: usize,
        height: usize,
        bands: usize,
        fill: T,
        layout: RasterLayout,
    ) -> Self {
        let data = ndarray::Array3::from_elem(shape_for_layout(width, height, bands, layout), fill);
        Self { data, layout }
    }

    pub fn to_ndarray_bhw_owned(&self) -> ndarray::Array3<T> {
        self.as_ndarray_bhw().to_owned()
    }

    pub fn from_ndarray_bhw(data: ndarray::Array3<T>, layout: RasterLayout) -> Self {
        let data = match layout {
            RasterLayout::Planar => data,
            RasterLayout::Chunky => {
                let (bands, height, width) = data.dim();
                let mut flat =
                    Vec::with_capacity(width.saturating_mul(height).saturating_mul(bands));
                for y in 0..height {
                    for x in 0..width {
                        for band in 0..bands {
                            flat.push(data[[band, y, x]].clone());
                        }
                    }
                }
                ndarray::Array3::from_shape_vec((height, width, bands), flat)
                    .expect("chunky shape is derived from ndarray dimensions")
            }
        };

        Self { data, layout }
    }
}

impl RasterOwned<f32> {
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
        let expected = expected_len(width, height, bands);
        let actual = data.len();
        if expected != actual {
            return Err(WarpError::SourceShapeMismatch { expected, actual });
        }

        let casted = data.iter().copied().map(ToF32::to_f32).collect();
        Self::try_new_with_layout(casted, width, height, bands, layout)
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
