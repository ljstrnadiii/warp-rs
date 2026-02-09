#[cfg(feature = "proj")]
use std::cell::RefCell;
#[cfg(feature = "proj")]
use std::collections::HashMap;
#[cfg(feature = "proj")]
use std::collections::hash_map::Entry;

/// Maps destination world coordinates into source world coordinates.
pub trait CoordinateTransform: Send + Sync {
    fn transform(&self, x: f64, y: f64) -> Option<(f64, f64)>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityTransform;

impl CoordinateTransform for IdentityTransform {
    fn transform(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        Some((x, y))
    }
}

#[cfg(feature = "proj")]
#[derive(Debug)]
pub struct ProjTransform {
    from_crs: String,
    to_crs: String,
}

#[cfg(feature = "proj")]
impl ProjTransform {
    pub fn new_known_crs(from_crs: &str, to_crs: &str) -> Result<Self, crate::WarpError> {
        // Validate early so invalid CRS pairs fail at construction time.
        let _ = proj::Proj::new_known_crs(from_crs, to_crs, None)
            .map_err(|e| crate::WarpError::ProjCreate(e.to_string()))?;
        Ok(Self {
            from_crs: from_crs.to_string(),
            to_crs: to_crs.to_string(),
        })
    }
}

#[cfg(feature = "proj")]
impl CoordinateTransform for ProjTransform {
    fn transform(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        thread_local! {
            static PROJ_CACHE: RefCell<HashMap<(String, String), proj::Proj>> = RefCell::new(HashMap::new());
        }

        PROJ_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            let key = (self.from_crs.clone(), self.to_crs.clone());
            let proj = match cache.entry(key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let proj =
                        proj::Proj::new_known_crs(&self.from_crs, &self.to_crs, None).ok()?;
                    entry.insert(proj)
                }
            };

            proj.convert((x, y)).ok()
        })
    }
}

#[cfg(all(test, feature = "proj"))]
mod tests {
    use super::*;

    #[test]
    fn proj_transform_identity_crs_maps_same_point() {
        // EPSG:3857 has x/y axis order and avoids EPSG:4326 axis-order surprises.
        let tfm = ProjTransform::new_known_crs("EPSG:3857", "EPSG:3857").unwrap();
        let (x, y) = tfm.transform(1_234_567.0, -987_654.0).unwrap();
        assert!((x - 1_234_567.0).abs() < 1e-9);
        assert!((y - -987_654.0).abs() < 1e-9);
    }

    #[test]
    fn proj_transform_rejects_invalid_crs() {
        // NUL triggers argument validation before PROJ parser logging.
        let err = ProjTransform::new_known_crs("\0", "EPSG:3857").unwrap_err();
        assert!(matches!(err, crate::WarpError::ProjCreate(_)));
    }
}
