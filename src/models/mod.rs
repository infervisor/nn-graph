//! Network definitions: HuggingFace configs → symbolic operator graphs.
//!
//! Each architecture builder (gemma, deepseek, siglip, qwen_vl, qwen_image_*)
//! consumes a typed config (see [`config`]) and emits a [`crate::Graph`] over
//! the IR. This is the model zoo layer of `nn-graph`; it is gated behind the
//! `models` feature so the pure IR can be used without `serde`. Resolving a
//! model *identifier* over the network lives downstream (the `hub` layer), not
//! here.

pub mod config;

mod deepseek;
mod gemma;
mod gemma4_multimodal;
mod glm;
mod llama;
mod qwen_image_dit;
mod qwen_image_vae;
mod qwen_vl;
mod siglip;

pub use config::{ConfigError, ModelConfig};

use crate::{infer_shapes, Graph, InferError};

#[derive(thiserror::Error, Debug)]
pub enum BuildError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Infer(#[from] InferError),
}

/// Compile-time shape bucket. Text models keep batch/sequence symbolic and
/// ignore this; diffusion models (Qwen-Image VAE/DiT) are specialized to a
/// concrete image resolution — compiling at a different resolution produces a
/// different graph, as the design's shape-bucket scheme intends.
#[derive(Clone, Copy, Debug)]
pub struct ShapeBucket {
    pub image_height: i64,
    pub image_width: i64,
}

impl ShapeBucket {
    pub fn square(size: i64) -> ShapeBucket {
        ShapeBucket {
            image_height: size,
            image_width: size,
        }
    }
}

impl Default for ShapeBucket {
    fn default() -> Self {
        ShapeBucket::square(1024)
    }
}

/// Build a shape-inferred operator graph from a parsed config, specialized to
/// `bucket` (used only by the resolution-dependent diffusion models).
pub fn build_graph(cfg: &ModelConfig, bucket: &ShapeBucket) -> Result<Graph, BuildError> {
    let mut graph = match cfg {
        ModelConfig::Gemma(c) => gemma::build(c),
        ModelConfig::Gemma4Multimodal(c) => gemma4_multimodal::build(c),
        ModelConfig::Glm(c) => glm::build(c),
        ModelConfig::Llama(c) => llama::build(c),
        ModelConfig::DeepSeek(c) => deepseek::build(c),
        ModelConfig::Siglip(c) => siglip::build(c),
        ModelConfig::QwenVl(c) => qwen_vl::build(c),
        ModelConfig::QwenImageDit(c) => qwen_image_dit::build(c, bucket),
        ModelConfig::QwenImageVae(c) => qwen_image_vae::build(c, bucket),
    };
    infer_shapes(&mut graph)?;
    Ok(graph)
}

/// Parse a `config.json` string and build the graph at the default resolution
/// bucket.
pub fn build_from_config_json(json: &str) -> Result<Graph, BuildError> {
    build_from_config_json_at(json, &ShapeBucket::default())
}

/// Parse a `config.json` string and build the graph specialized to `bucket`.
pub fn build_from_config_json_at(json: &str, bucket: &ShapeBucket) -> Result<Graph, BuildError> {
    let cfg = ModelConfig::from_json(json)?;
    build_graph(&cfg, bucket)
}
