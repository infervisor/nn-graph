//! Element data types.

use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E5M2,
    I32,
    I64,
    Bool,
    /// Block-quantized weights (e.g. DeepSeek fp8 / GGUF). Bit width is the
    /// effective bits-per-weight; exact scheme is carried by the loader, not
    /// the graph.
    Quant {
        bits: u8,
    },
}

impl DType {
    /// Bytes per element for the unquantized types; `None` for block-quantized.
    pub fn byte_size(self) -> Option<u32> {
        Some(match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::F8E4M3 | DType::F8E5M2 => 1,
            DType::I64 => 8,
            DType::Bool => 1,
            DType::Quant { .. } => return None,
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::F16 => write!(f, "f16"),
            DType::BF16 => write!(f, "bf16"),
            DType::F8E4M3 => write!(f, "f8e4m3"),
            DType::F8E5M2 => write!(f, "f8e5m2"),
            DType::I32 => write!(f, "i32"),
            DType::I64 => write!(f, "i64"),
            DType::Bool => write!(f, "bool"),
            DType::Quant { bits } => write!(f, "q{}", bits),
        }
    }
}
