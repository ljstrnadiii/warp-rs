use crate::Affine2D;

#[derive(Debug, Clone, PartialEq)]
pub struct GridSpec {
    pub width: usize,
    pub height: usize,
    pub affine: Affine2D,
    pub crs: Option<String>,
}

impl GridSpec {
    pub fn new(width: usize, height: usize, affine: Affine2D) -> Self {
        Self {
            width,
            height,
            affine,
            crs: None,
        }
    }

    pub fn with_crs(mut self, crs: impl Into<String>) -> Self {
        self.crs = Some(crs.into());
        self
    }
}
