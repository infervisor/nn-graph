//! Operator definitions for the frontend IR.
//!
//! Granularity is operator-level (a whole GEMM, a whole attention), matching
//! the design doc's Stage-1 frontend IR. Weights are explicit input tensors
//! (not attributes) so they become DMA-in nodes when the graph is later lowered
//! to tiles. Shape-inference rules for each op live in [`crate::infer`].

/// Pointwise activation functions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActKind {
    Silu,
    Gelu,
    GeluTanh,
    Relu,
    Sigmoid,
    QuickGelu,
}

/// Binary elementwise operations (numpy broadcasting).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EwKind {
    Add,
    Sub,
    Mul,
    Div,
}

/// Reductions over a single axis.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReduceKind {
    Mean,
    Sum,
    Max,
}

/// The operators of the graph. Each is single-output; multi-output structures
/// (e.g. separate Q/K/V projections) are expressed as separate nodes.
#[derive(Clone, Debug)]
pub enum Op {
    /// `[.., in] · W[out, in] (+ bias[out]) -> [.., out]`.
    /// Inputs: `[x, weight]` or `[x, weight, bias]`.
    Linear { out_features: i64, bias: bool },

    /// Batched matmul `[.., m, k] · [.., k, n] -> [.., m, n]`. Inputs `[a, b]`.
    /// Used for attention score/context products where both operands are
    /// activations.
    MatMul,

    /// RMSNorm over the last axis. Inputs `[x, weight]`. Shape-preserving.
    RmsNorm { eps: f32 },

    /// LayerNorm over the last axis. Inputs `[x, weight, bias]`. Shape-preserving.
    LayerNorm { eps: f32 },

    /// Rotary position embedding over `[.., heads, head_dim]`. Inputs `[x]`.
    /// Shape-preserving. `dim` rotated may be < head_dim (partial RoPE).
    /// `interleave`: when true, pairs (x[0],x[1]), (x[2],x[3])... (GLM-style);
    /// when false, pairs (x[0],x[d/2]), (x[1],x[d/2+1])... (Llama-style).
    Rope { dim: u32, theta: f32, interleave: bool },

    /// Pointwise activation. Inputs `[x]`. Shape-preserving.
    Act(ActKind),

    /// Binary elementwise with broadcasting. Inputs `[a, b]`.
    Elementwise(EwKind),

    /// Multiply by a compile-time scalar (e.g. Gemma's `sqrt(hidden)` embedding
    /// scale, attention `1/sqrt(d)`). Inputs `[x]`. Shape-preserving.
    Scale(f32),

    /// Softmax along `axis`. Inputs `[x]`. Shape-preserving.
    Softmax { axis: i32 },

    /// Scaled-dot-product / flash attention. Inputs `[q, k, v]` (optionally a
    /// 4th mask tensor). Output shape is Q with its last dim replaced by V's
    /// last dim (these differ for MLA where `qk_head_dim != v_head_dim`).
    /// Attributes drive lowering and document the variant.
    Attention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        causal: bool,
        /// Sliding-window width for local attention layers (Gemma), else None.
        sliding_window: Option<u32>,
        /// Tanh logit soft-cap (Gemma2). Documentational for shape inference.
        logit_softcap: Option<f32>,
    },

    /// Token-embedding lookup. Inputs `[ids, table]` with `table: [vocab, H]`.
    /// Output: `ids.shape ++ [H]`.
    Embedding,

    /// 2D convolution, NCHW. Inputs `[x, weight]` or `[x, weight, bias]` with
    /// `weight: [out_c, in_c, kh, kw]`. Used for ViT patch embedding.
    Conv2d {
        stride: (u32, u32),
        padding: (u32, u32),
    },

    /// 3D convolution, NCDHW. Inputs `[x, weight]` or `[x, weight, bias]` with
    /// `weight: [out_c, in_c, kd, kh, kw]`. Used by the Qwen-Image 3D causal
    /// VAE. Spatial dims must be statically known (per shape bucket).
    Conv3d {
        stride: (u32, u32, u32),
        padding: (u32, u32, u32),
    },

    /// GroupNorm over the channel axis (axis 1, NCHW/NCDHW). Inputs
    /// `[x, weight, bias]`. Shape-preserving.
    GroupNorm { groups: u32, eps: f32 },

    /// Reshape to an explicit (possibly symbolic) target shape. Inputs `[x]`.
    Reshape { shape: crate::Shape },

    /// Permute axes. Inputs `[x]`.
    Transpose { perm: Vec<u32> },

    /// Broadcast size-1 axes up to an explicit target shape (numpy `expand`).
    /// Inputs `[x]`. Each input dim must be 1 or already equal the target.
    /// Used e.g. to share MLA's rotary key across attention heads.
    Broadcast { shape: crate::Shape },

    /// Concatenate along `axis`. Inputs `[a, b, ...]` (>= 2).
    Concat { axis: i32 },

    /// Slice `len` elements starting at `start` along `axis`. Inputs `[x]`.
    /// `start`/`len` are symbolic dims (MMDiT splits a joint sequence of
    /// symbolic length back into its text/image parts).
    Slice {
        axis: i32,
        start: crate::Dim,
        len: crate::Dim,
    },

    /// Axis reduction. Inputs `[x]`.
    Reduce {
        kind: ReduceKind,
        axis: i32,
        keepdim: bool,
    },

    /// MoE routing gate: `[.., H] · W[E, H] -> [.., E]` then top-k selection.
    /// Modeled as producing per-token expert logits `[.., num_experts]`.
    /// Inputs `[x, weight]`. The actual dispatch/combine is data-dependent and
    /// handled at runtime via indirection; for the static graph the routed
    /// expert FFN output is shape-equal to its input.
    MoeRouter { num_experts: u32, top_k: u32 },
}

impl Op {
    /// Human-readable opcode name for dumps/visualization.
    pub fn name(&self) -> &'static str {
        match self {
            Op::Linear { .. } => "linear",
            Op::MatMul => "matmul",
            Op::RmsNorm { .. } => "rmsnorm",
            Op::LayerNorm { .. } => "layernorm",
            Op::Rope { .. } => "rope",
            Op::Act(_) => "act",
            Op::Elementwise(_) => "elementwise",
            Op::Scale(_) => "scale",
            Op::Softmax { .. } => "softmax",
            Op::Attention { .. } => "attention",
            Op::Embedding => "embedding",
            Op::Conv2d { .. } => "conv2d",
            Op::Conv3d { .. } => "conv3d",
            Op::GroupNorm { .. } => "groupnorm",
            Op::Reshape { .. } => "reshape",
            Op::Transpose { .. } => "transpose",
            Op::Broadcast { .. } => "broadcast",
            Op::Concat { .. } => "concat",
            Op::Slice { .. } => "slice",
            Op::Reduce { .. } => "reduce",
            Op::MoeRouter { .. } => "moe_router",
        }
    }
}
