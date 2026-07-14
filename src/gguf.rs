//! GGUF file format parser.
//!
//! Parses the GGUF container (header + tensor metadata) without loading weight
//! bytes into memory. The tensor table provides per-weight dtype + shape info
//! which feeds graph construction; actual bytes stay mmap'd by the runtime.
//!
//! Reference: <https://github.com/ggerganov/ggml/blob/master/docs/gguf.md>

use crate::DType;
use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

/// GGUF magic number: `GGUF` in little-endian.
const GGUF_MAGIC: u32 = 0x46475547; // "GGUF" LE

/// GGUF metadata value types.
#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// Try to read as u32.
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U32(v) => Some(*v),
            GgufValue::I32(v) => Some(*v as u32),
            GgufValue::U64(v) => Some(*v as u32),
            GgufValue::I64(v) => Some(*v as u32),
            _ => None,
        }
    }

    /// Try to read as u64.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U64(v) => Some(*v),
            GgufValue::I64(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::I32(v) => Some(*v as u64),
            _ => None,
        }
    }

    /// Try to read as f32.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// Try to read as string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }
}

/// One tensor's metadata from the GGUF file (no data bytes).
#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: DType,
    /// Byte offset from the start of the data section.
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Total number of logical elements.
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product::<u64>().max(1)
    }

    /// Size in bytes (accounting for block-quant packing).
    pub fn size_bytes(&self) -> u64 {
        self.dtype.tile_bytes(self.n_elements())
    }
}

/// Parsed GGUF file: metadata + tensor table (no weight bytes).
#[derive(Clone, Debug)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    /// Byte offset where the data section begins in the file.
    pub data_offset: u64,
}

impl GgufFile {
    /// Get a metadata value by key.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Model architecture string (e.g. "llama", "gemma").
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture")?.as_str()
    }

    /// Get an architecture-prefixed metadata key (e.g. "llama.block_count").
    pub fn arch_get(&self, key: &str) -> Option<&GgufValue> {
        let arch = self.architecture()?;
        self.get(&format!("{arch}.{key}"))
    }
}

/// Error from GGUF parsing.
#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    BadMagic(u32),
    UnsupportedVersion(u32),
    UnknownDType(u32),
    InvalidString,
    UnknownValueType(u32),
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e)
    }
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "GGUF I/O: {e}"),
            GgufError::BadMagic(m) => write!(f, "bad GGUF magic: 0x{m:08x}"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            GgufError::UnknownDType(t) => write!(f, "unknown GGUF tensor type: {t}"),
            GgufError::InvalidString => write!(f, "invalid UTF-8 in GGUF string"),
            GgufError::UnknownValueType(t) => write!(f, "unknown GGUF value type: {t}"),
        }
    }
}

impl std::error::Error for GgufError {}

/// Parse a GGUF file header and tensor table from a path.
pub fn parse_gguf(path: &Path) -> Result<GgufFile, GgufError> {
    let file = std::fs::File::open(path)?;
    let mut r = io::BufReader::new(file);
    parse_gguf_reader(&mut r)
}

/// Parse from any seekable reader.
pub fn parse_gguf_reader<R: Read + Seek>(r: &mut R) -> Result<GgufFile, GgufError> {
    // Header: magic(u32) + version(u32) + tensor_count(u64) + metadata_kv_count(u64)
    let magic = read_u32(r)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }
    let version = read_u32(r)?;
    if version < 2 || version > 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = read_u64(r)?;
    let metadata_kv_count = read_u64(r)?;

    // Parse metadata key-value pairs
    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = read_string(r)?;
        let value = read_value(r)?;
        metadata.insert(key, value);
    }

    // Parse tensor info table
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_string(r)?;
        let n_dims = read_u32(r)?;
        let mut shape = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            shape.push(read_u64(r)?);
        }
        let type_id = read_u32(r)?;
        let dtype = DType::from_gguf_type(type_id).ok_or(GgufError::UnknownDType(type_id))?;
        let offset = read_u64(r)?;
        tensors.push(GgufTensorInfo {
            name,
            shape,
            dtype,
            offset,
        });
    }

    // Data offset: aligned to 32 bytes after header + metadata + tensor table
    let pos = r.stream_position()?;
    let data_offset = (pos + 31) & !31; // align to 32

    Ok(GgufFile {
        version,
        metadata,
        tensors,
        data_offset,
    })
}

// --- Low-level readers -------------------------------------------------------

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_i8<R: Read>(r: &mut R) -> io::Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_i16<R: Read>(r: &mut R) -> io::Result<i16> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf)?;
    Ok(i16::from_le_bytes(buf))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidString)
}

fn read_value<R: Read>(r: &mut R) -> Result<GgufValue, GgufError> {
    let vtype = read_u32(r)?;
    match vtype {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_i8(r)?)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_i16(r)?)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_i32(r)?)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r)?)),
        9 => {
            // Array: element_type(u32) + count(u64) + values
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            let mut arr = Vec::with_capacity(count);
            for _ in 0..count {
                arr.push(read_array_element(r, elem_type)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_i64(r)?)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        _ => Err(GgufError::UnknownValueType(vtype)),
    }
}

fn read_array_element<R: Read>(r: &mut R, vtype: u32) -> Result<GgufValue, GgufError> {
    match vtype {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_i8(r)?)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_i16(r)?)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_i32(r)?)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::String(read_string(r)?)),
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_i64(r)?)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        _ => Err(GgufError::UnknownValueType(vtype)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Build a minimal valid GGUF v3 file in memory and parse it.
    #[test]
    fn parse_minimal_gguf() {
        let mut buf = Vec::new();
        // Magic
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        // Version 3
        buf.extend_from_slice(&3u32.to_le_bytes());
        // tensor_count = 1
        buf.extend_from_slice(&1u64.to_le_bytes());
        // metadata_kv_count = 1
        buf.extend_from_slice(&1u64.to_le_bytes());

        // One metadata kv: "general.architecture" = "llama"
        write_string(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // type = String
        write_string(&mut buf, "llama");

        // One tensor: "blk.0.attn_q.weight" shape=[128, 64] type=Q4_K offset=0
        write_string(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes()); // n_dims = 2
        buf.extend_from_slice(&128u64.to_le_bytes()); // dim 0
        buf.extend_from_slice(&64u64.to_le_bytes()); // dim 1
        buf.extend_from_slice(&12u32.to_le_bytes()); // type = Q4_K
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0

        let mut cursor = Cursor::new(buf);
        let gguf = parse_gguf_reader(&mut cursor).expect("parse");

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.architecture(), Some("llama"));
        assert_eq!(gguf.tensors.len(), 1);
        assert_eq!(gguf.tensors[0].name, "blk.0.attn_q.weight");
        assert_eq!(gguf.tensors[0].shape, vec![128, 64]);
        assert_eq!(gguf.tensors[0].dtype, DType::Q4_K);
        assert_eq!(gguf.tensors[0].n_elements(), 128 * 64);
    }

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
}
