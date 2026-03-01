#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Bool,
}

impl DType {
    pub const ALL: [Self; 11] = [
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::U64,
        Self::I64,
        Self::F32,
        Self::F64,
        Self::Bool,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypePolicy {
    pub output: DType,
    pub working: WorkingType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkingType {
    Auto,
    F32,
    F64,
}

impl Default for WorkingType {
    fn default() -> Self {
        Self::Auto
    }
}

impl Default for TypePolicy {
    fn default() -> Self {
        Self {
            output: DType::F32,
            working: WorkingType::Auto,
        }
    }
}

impl TypePolicy {
    pub fn new(output: DType, working: WorkingType) -> Self {
        Self { output, working }
    }
}

pub trait Pixel: Copy + Send + Sync + 'static {
    const DTYPE: DType;

    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
    fn nodata_eq(self, nodata: Self) -> bool;
    fn default_fill() -> Self;
}

impl Pixel for f32 {
    const DTYPE: DType = DType::F32;

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn nodata_eq(self, nodata: Self) -> bool {
        if nodata.is_nan() {
            self.is_nan()
        } else {
            self == nodata
        }
    }

    fn default_fill() -> Self {
        f32::NAN
    }
}

impl Pixel for f64 {
    const DTYPE: DType = DType::F64;

    fn to_f64(self) -> f64 {
        self
    }

    fn from_f64(value: f64) -> Self {
        value
    }

    fn nodata_eq(self, nodata: Self) -> bool {
        if nodata.is_nan() {
            self.is_nan()
        } else {
            self == nodata
        }
    }

    fn default_fill() -> Self {
        f64::NAN
    }
}

impl Pixel for bool {
    const DTYPE: DType = DType::Bool;

    fn to_f64(self) -> f64 {
        if self { 1.0 } else { 0.0 }
    }

    fn from_f64(value: f64) -> Self {
        value.is_finite() && value != 0.0
    }

    fn nodata_eq(self, nodata: Self) -> bool {
        self == nodata
    }

    fn default_fill() -> Self {
        false
    }
}

macro_rules! impl_pixel_int {
    ($(($t:ty, $dtype:expr)),* $(,)?) => {
        $(
            impl Pixel for $t {
                const DTYPE: DType = $dtype;

                fn to_f64(self) -> f64 {
                    self as f64
                }

                fn from_f64(value: f64) -> Self {
                    if value.is_nan() {
                        0
                    } else {
                        let min = <$t>::MIN as f64;
                        let max = <$t>::MAX as f64;
                        value.round().clamp(min, max) as $t
                    }
                }

                fn nodata_eq(self, nodata: Self) -> bool {
                    self == nodata
                }

                fn default_fill() -> Self {
                    0
                }
            }
        )*
    };
}

impl_pixel_int!(
    (u8, DType::U8),
    (i8, DType::I8),
    (u16, DType::U16),
    (i16, DType::I16),
    (u32, DType::U32),
    (i32, DType::I32),
    (u64, DType::U64),
    (i64, DType::I64),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_is_f32() {
        assert_eq!(TypePolicy::default().output, DType::F32);
        assert_eq!(TypePolicy::default().working, WorkingType::Auto);
    }

    #[test]
    fn explicit_working_type_is_stored() {
        let policy = TypePolicy::new(DType::U8, WorkingType::F64);
        assert_eq!(policy.output, DType::U8);
        assert_eq!(policy.working, WorkingType::F64);
    }

    #[test]
    fn integer_pixel_impls_expose_expected_dtype() {
        assert_eq!(<u8 as Pixel>::DTYPE, DType::U8);
        assert_eq!(<i8 as Pixel>::DTYPE, DType::I8);
        assert_eq!(<u16 as Pixel>::DTYPE, DType::U16);
        assert_eq!(<i16 as Pixel>::DTYPE, DType::I16);
        assert_eq!(<u32 as Pixel>::DTYPE, DType::U32);
        assert_eq!(<i32 as Pixel>::DTYPE, DType::I32);
        assert_eq!(<u64 as Pixel>::DTYPE, DType::U64);
        assert_eq!(<i64 as Pixel>::DTYPE, DType::I64);
    }

    #[test]
    fn bool_pixel_conversion_behaves_as_expected() {
        assert_eq!(<bool as Pixel>::from_f64(0.0), false);
        assert_eq!(<bool as Pixel>::from_f64(2.0), true);
        assert_eq!(<bool as Pixel>::DTYPE, DType::Bool);
    }

    #[test]
    fn float_nodata_nan_comparison_matches_nan_values() {
        assert!(<f32 as Pixel>::nodata_eq(f32::NAN, f32::NAN));
        assert!(!<f32 as Pixel>::nodata_eq(1.0, f32::NAN));
        assert!(<f64 as Pixel>::nodata_eq(f64::NAN, f64::NAN));
    }
}
