use thiserror::Error;

#[derive(Debug, Error)]
pub enum WarpError {
    #[error("source raster shape mismatch: expected {expected} values, got {actual}")]
    SourceShapeMismatch { expected: usize, actual: usize },

    #[error("source and destination band counts differ: src={src_bands}, dst={dst_bands}")]
    BandCountMismatch { src_bands: usize, dst_bands: usize },

    #[error("source affine transform is non-invertible")]
    NonInvertibleSourceAffine,

    #[error("failed to construct PROJ transform: {0}")]
    #[cfg(feature = "proj")]
    ProjCreate(String),
}
