//! `nn-graph` — symbolic neural-network operator graph IR.
//!
//! Stage-1 frontend IR from the Infervisor compiler design. This crate is
//! model-agnostic: it builds full operator graphs, runs symbolic shape
//! inference, specializes shapes to concrete batch/resolution parameters,
//! visualizes the network, and enumerates the per-op weights a loader parses at
//! later stages. Architecture-specific builders (which HF model → which ops)
//! live in the downstream `frontend` crate.
//!
//! Pipeline position:
//!
//! ```text
//! GraphBuilder/Nn ──▶ Graph ──(infer_shapes)──▶ symbolic Graph
//!                                   │
//!                          (bind: B/S/L params)──▶ concrete Graph
//!                                   │
//!                            weight_manifest
//! ```

pub mod bind;
pub mod builder;
pub mod dim;
pub mod dtype;
pub mod graph;
pub mod infer;
#[cfg(feature = "models")]
pub mod models;
pub mod op;
pub mod shape;
pub mod gguf;

pub use bind::Bindings;
pub use builder::Nn;
pub use dim::{Dim, SymId, SymbolTable};
pub use dtype::DType;
pub use graph::{Graph, GraphBuilder, Node, NodeId, Origin, TensorId, TensorInfo, WeightSpec};
pub use infer::{infer_shapes, InferError};
pub use op::{ActKind, EwKind, Op, ReduceKind};
pub use shape::Shape;
