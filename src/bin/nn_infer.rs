//! `nn-infer` — resolve a HuggingFace model, run symbolic shape inference at
//! the given batch/resolution params, and print each op with its tensor shapes.
//!
//! The positional argument may be a local `config.json` path (offline) or an HF
//! slug like `google/gemma-3-4b-it`. Diffusers components live in subfolders,
//! e.g. `--subfolder transformer` for a Qwen-Image DiT.

use clap::Parser;
use nn_graph::models::config::ModelConfig;
use nn_graph::models::{build_graph, ShapeBucket};
use nn_graph::{Bindings, Graph, Origin};

/// Resolve an HF model, infer shapes at the given params, print each op.
#[derive(Parser)]
#[command(name = "nn-infer", version)]
struct Args {
    /// HF slug (e.g. google/gemma-4-12B) or a local config.json path.
    source: String,

    /// Diffusers component subfolder (e.g. `transformer`, `vae`).
    #[arg(long)]
    subfolder: Option<String>,

    /// Batch size — binds symbol `B`.
    #[arg(short, long)]
    batch: Option<i64>,

    /// Sequence length — binds symbol `S`.
    #[arg(short, long)]
    seq: Option<i64>,

    /// Text length — binds symbol `L` (joint-attention text stream).
    #[arg(short = 'l', long = "text-len")]
    text_len: Option<i64>,

    /// Square image size for diffusion (sets both height and width).
    #[arg(long)]
    image: Option<i64>,

    /// Image height for the diffusion shape bucket.
    #[arg(long, default_value_t = 1024)]
    height: i64,

    /// Image width for the diffusion shape bucket.
    #[arg(long, default_value_t = 1024)]
    width: i64,

    /// Print only this block/layer index instead of the whole graph.
    #[arg(short = 'L', long, alias = "block")]
    layer: Option<u32>,
}

impl Args {
    /// Name→value bindings for the symbolic dims, from the supplied params.
    fn bindings(&self) -> Vec<(String, i64)> {
        let mut b = Vec::new();
        if let Some(v) = self.batch {
            b.push(("B".to_string(), v));
        }
        if let Some(v) = self.seq {
            b.push(("S".to_string(), v));
        }
        if let Some(v) = self.text_len {
            b.push(("L".to_string(), v));
        }
        b
    }

    /// Resolution bucket (`--image` overrides height/width).
    fn bucket(&self) -> ShapeBucket {
        match self.image {
            Some(n) => ShapeBucket::square(n),
            None => ShapeBucket {
                image_height: self.height,
                image_width: self.width,
            },
        }
    }
}

fn main() {
    if let Err(e) = run(Args::parse()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), String> {
    let json = load_config(&args.source, args.subfolder.as_deref())?;
    let cfg = ModelConfig::from_json(&json).map_err(|e| e.to_string())?;
    let bucket = args.bucket();

    let mut g = build_graph(&cfg, &bucket).map_err(|e| e.to_string())?;
    let binds_list = args.bindings();
    let mut binds = Bindings::new();
    for (name, val) in &binds_list {
        binds.insert(name, *val);
    }
    g.bind(&binds);

    print_report(
        &args.source,
        family(&cfg),
        &bucket,
        &binds_list,
        args.layer,
        &g,
    );
    Ok(())
}

fn family(cfg: &ModelConfig) -> &'static str {
    match cfg {
        ModelConfig::Gemma(_) => "Gemma",
        ModelConfig::Gemma4Multimodal(_) => "Gemma4 Multimodal",
        ModelConfig::Llama(_) => "Llama",
        ModelConfig::DeepSeek(_) => "DeepSeek",
        ModelConfig::Siglip(_) => "SigLIP",
        ModelConfig::QwenVl(_) => "Qwen-VL vision",
        ModelConfig::QwenImageDit(_) => "Qwen-Image DiT",
        ModelConfig::QwenImageVae(_) => "Qwen-Image VAE",
    }
}

fn shape_of(g: &Graph, t: nn_graph::TensorId) -> String {
    match &g.tensor(t).shape {
        Some(s) => s.display_with(&g.syms),
        None => "?".to_string(),
    }
}

fn print_report(
    source: &str,
    family: &str,
    bucket: &ShapeBucket,
    binds: &[(String, i64)],
    layer: Option<u32>,
    g: &Graph,
) {
    let mut params: Vec<String> = binds.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let is_diffusion = family.starts_with("Qwen-Image");
    if is_diffusion {
        params.push(format!(
            "image={}x{}",
            bucket.image_height, bucket.image_width
        ));
    }
    println!("model:  {}  [{}]", source, family);
    println!(
        "params: {}",
        if params.is_empty() {
            "(none — fully symbolic)".into()
        } else {
            params.join("  ")
        }
    );
    println!(
        "graph:  {} ops, {} weights, {} blocks\n",
        g.nodes.len(),
        g.weight_manifest().len(),
        g.blocks.len()
    );

    // Single-block view: layers are structurally identical, so this is the
    // useful read for big models.
    if let Some(li) = layer {
        let label = match g.block_label(li) {
            Some(l) => l,
            None => {
                eprintln!(
                    "no block #{li} (graph has {} blocks: 0..{})",
                    g.blocks.len(),
                    g.blocks.len()
                );
                std::process::exit(1);
            }
        };
        println!("block #{li}  [{label}]:");
        for (ni, node) in g.block_nodes(li) {
            println!("  {}", op_line(g, ni.0 as usize, node));
        }
        return;
    }

    // Graph inputs.
    println!("inputs:");
    for &id in &g.inputs {
        let name = g.tensor(id).name.as_deref().unwrap_or("input");
        println!(
            "  {:<24} {:<22} {}",
            name,
            shape_of(g, id),
            g.tensor(id).dtype
        );
    }

    // Per-op listing.
    println!("\nops:");
    for (ni, node) in g.nodes.iter().enumerate() {
        println!("  {}", op_line(g, ni, node));
    }

    // Graph outputs.
    println!("\noutputs:");
    for &id in &g.outputs {
        println!("  {}", shape_of(g, id));
    }

    if g.blocks.len() > 1 {
        println!(
            "\n(tip: --layer N prints just one of the {} blocks)",
            g.blocks.len()
        );
    }
}

/// One formatted op line: `#idx op -> out  in: ...` (weights show name+dtype).
fn op_line(g: &Graph, ni: usize, node: &nn_graph::Node) -> String {
    let ins: Vec<String> = node
        .inputs
        .iter()
        .map(|&id| {
            let t = g.tensor(id);
            match (&t.origin, &t.name) {
                (Origin::Weight, Some(n)) => format!("{n}{}:{}", shape_of(g, id), t.dtype),
                _ => shape_of(g, id),
            }
        })
        .collect();
    format!(
        "#{:<4} {:<11} -> {:<24} {}",
        ni,
        node.op.name(),
        shape_of(g, node.output),
        if ins.is_empty() {
            String::new()
        } else {
            format!("in: {}", ins.join(", "))
        },
    )
}

// --- config loading ---------------------------------------------------------

fn load_config(source: &str, subfolder: Option<&str>) -> Result<String, String> {
    if std::path::Path::new(source).is_file() {
        return std::fs::read_to_string(source).map_err(|e| e.to_string());
    }
    fetch_from_hub(source, subfolder)
}

/// Fetch `config.json` directly from the HF resolve endpoint. ureq follows the
/// redirect chain and resolves HF's relative `Location` headers against the
/// base (which hf-hub 0.3 does not). Honors `HF_ENDPOINT` and `HF_TOKEN` (the
/// latter is required for gated repos like gemma-4).
fn fetch_from_hub(slug: &str, subfolder: Option<&str>) -> Result<String, String> {
    let endpoint =
        std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".to_string());
    let file = match subfolder {
        Some(dir) => format!("{dir}/config.json"),
        None => "config.json".to_string(),
    };
    let url = format!("{endpoint}/{slug}/resolve/main/{file}");

    let mut req = ureq::get(&url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        req = req.set("Authorization", &format!("Bearer {token}"));
    }
    match req.call() {
        Ok(resp) => resp.into_string().map_err(|e| e.to_string()),
        Err(ureq::Error::Status(401, _)) | Err(ureq::Error::Status(403, _)) => Err(format!(
            "{slug}: access denied (gated repo?) — accept the license on HuggingFace and set HF_TOKEN"
        )),
        Err(ureq::Error::Status(404, _)) => {
            Err(format!("{slug}: config.json not found (wrong slug, or needs --subfolder?)"))
        }
        Err(e) => Err(e.to_string()),
    }
}
