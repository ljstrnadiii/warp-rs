use crate::WarpError;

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
    pub working: DType,
}

impl Default for TypePolicy {
    fn default() -> Self {
        Self {
            output: DType::F32,
            working: DType::F32,
        }
    }
}

impl TypePolicy {
    pub fn new(output: DType, working: DType) -> Result<Self, WarpError> {
        if working != DType::F32 {
            return Err(WarpError::UnsupportedWorkingDType(working));
        }
        Ok(Self { output, working })
    }
}

pub trait ToF32: Copy {
    const DTYPE: DType;
    fn to_f32(self) -> f32;
}

impl ToF32 for f32 {
    const DTYPE: DType = DType::F32;

    fn to_f32(self) -> f32 {
        self
    }
}

impl ToF32 for f64 {
    const DTYPE: DType = DType::F64;

    fn to_f32(self) -> f32 {
        self as f32
    }
}

impl ToF32 for bool {
    const DTYPE: DType = DType::Bool;

    fn to_f32(self) -> f32 {
        if self { 1.0 } else { 0.0 }
    }
}

macro_rules! impl_to_f32_int {
    ($(($t:ty, $dtype:expr)),* $(,)?) => {
        $(
            impl ToF32 for $t {
                const DTYPE: DType = $dtype;

                fn to_f32(self) -> f32 {
                    self as f32
                }
            }
        )*
    };
}

impl_to_f32_int!(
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
        assert_eq!(TypePolicy::default().working, DType::F32);
    }

    #[test]
    fn non_f32_working_type_is_rejected_for_now() {
        let err = TypePolicy::new(DType::U8, DType::F64).unwrap_err();
        assert!(matches!(
            err,
            WarpError::UnsupportedWorkingDType(DType::F64)
        ));
    }

    #[test]
    fn integer_to_f32_impls_expose_expected_dtype() {
        assert_eq!(<u8 as ToF32>::DTYPE, DType::U8);
        assert_eq!(<i8 as ToF32>::DTYPE, DType::I8);
        assert_eq!(<u16 as ToF32>::DTYPE, DType::U16);
        assert_eq!(<i16 as ToF32>::DTYPE, DType::I16);
        assert_eq!(<u32 as ToF32>::DTYPE, DType::U32);
        assert_eq!(<i32 as ToF32>::DTYPE, DType::I32);
        assert_eq!(<u64 as ToF32>::DTYPE, DType::U64);
        assert_eq!(<i64 as ToF32>::DTYPE, DType::I64);
    }

    #[test]
    fn f64_to_f32_impl_exposes_expected_dtype() {
        assert_eq!(<f64 as ToF32>::DTYPE, DType::F64);
    }

    #[test]
    fn bool_to_f32_impl_exposes_expected_dtype() {
        assert_eq!(<bool as ToF32>::DTYPE, DType::Bool);
    }
}
