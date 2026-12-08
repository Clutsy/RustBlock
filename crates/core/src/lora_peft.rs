//! Native PEFT LoRA -> GGUF adapter conversion.
//!
//! PEFT stores a LoRA as two matrices per targeted linear layer:
//! `lora_A.weight` with shape `[rank, in_features]` and `lora_B.weight` with
//! shape `[out_features, rank]`. The GGUF adapter format used by
//! `llama-export-lora` stores the same values as `<base>.lora_a` and
//! `<base>.lora_b`; `GgufBuilder` writes their dimensions in GGUF order, which
//! is `[in_features, rank]` and `[rank, out_features]`.
//!
//! This module reads `adapter_config.json` and `adapter_model.safetensors`
//! directly, maps the Hugging Face layer names through the base GGUF tensor
//! names and writes a temporary GGUF adapter. No Python or PEFT install is
//! needed; the base model supplies the architecture and validates every
//! matrix shape before anything is written.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use pmetal_gguf::{GgufBuilder, MetadataValue};
use serde_json::Value;
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::gguf::Gguf;
use crate::safetensors_gguf::map_source_name;
use crate::safetensors_native::{decode_floats, element_count, Entry, NativeError, Reader};

#[derive(Debug, Error)]
pub enum PeftLoraError {
    #[error("I/O error: {0}")]
    Io(String),
    #[error("invalid adapter_config.json: {0}")]
    Config(String),
    #[error("PEFT adapter is not supported: {0}")]
    Unsupported(String),
    #[error("cannot read the base model: {0}")]
    Base(String),
    #[error("safetensors: {0}")]
    Safetensors(#[from] NativeError),
    #[error("tensor '{name}' has shape {actual:?}, expected {expected:?}")]
    Shape {
        name: String,
        actual: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error("the adapter contains no LoRA tensors")]
    Empty,
    #[error("output already exists: {0}")]
    OutputExists(String),
    #[error("written GGUF adapter is invalid: {0}")]
    InvalidOutput(String),
}

#[derive(Debug, Clone)]
pub struct PeftLoraReport {
    pub input: String,
    pub output: String,
    pub architecture: String,
    pub alpha: f32,
    pub rank: u64,
    pub tensors: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    A,
    B,
}

#[derive(Debug, Clone)]
struct Pair {
    dest: String,
    a_name: String,
    b_name: String,
    a: Entry,
    b: Entry,
    rank: u64,
    in_features: u64,
    out_features: u64,
}

#[derive(Debug, Default)]
struct PendingPair {
    a: Option<(String, Entry)>,
    b: Option<(String, Entry)>,
}

#[derive(Debug)]
struct LoraConfig {
    alpha: f32,
    rank: Option<u64>,
}

fn io_error(path: &Path, error: std::io::Error) -> PeftLoraError {
    PeftLoraError::Io(format!("{}: {error}", path.display()))
}

fn read_config(path: &Path) -> Result<LoraConfig, PeftLoraError> {
    let text = fs::read_to_string(path).map_err(|error| io_error(path, error))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| PeftLoraError::Config(format!("{}: {error}", path.display())))?;
    let object = value
        .as_object()
        .ok_or_else(|| PeftLoraError::Config("the adapter config is not an object".into()))?;

    let peft_type = object
        .get("peft_type")
        .and_then(Value::as_str)
        .unwrap_or("LORA");
    if !peft_type.eq_ignore_ascii_case("LORA") {
        return Err(PeftLoraError::Unsupported(format!(
            "PEFT type '{peft_type}' is not a LoRA"
        )));
    }
    if object.get("use_dora").and_then(Value::as_bool) == Some(true) {
        return Err(PeftLoraError::Unsupported(
            "DoRA adapters are not supported; use a plain LoRA".into(),
        ));
    }
    if object.get("use_rslora").and_then(Value::as_bool) == Some(true) {
        return Err(PeftLoraError::Unsupported(
            "rsLoRA adapters are not supported; use a plain LoRA".into(),
        ));
    }
    if object
        .get("fan_in_fan_out")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(PeftLoraError::Unsupported(
            "fan_in_fan_out adapters are not supported".into(),
        ));
    }
    for key in ["alpha_pattern", "rank_pattern"] {
        if object
            .get(key)
            .and_then(Value::as_object)
            .is_some_and(|pattern| !pattern.is_empty())
        {
            return Err(PeftLoraError::Unsupported(format!(
                "'{key}' adapters are not supported"
            )));
        }
    }
    if object
        .get("modules_to_save")
        .and_then(Value::as_array)
        .is_some_and(|modules| !modules.is_empty())
    {
        return Err(PeftLoraError::Unsupported(
            "adapters with modules_to_save are not supported".into(),
        ));
    }
    if object
        .get("lora_bias")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(PeftLoraError::Unsupported(
            "LoRA adapters with trained biases are not supported".into(),
        ));
    }

    let alpha = object
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .filter(|alpha| alpha.is_finite())
        .ok_or_else(|| PeftLoraError::Config("missing finite 'lora_alpha'".into()))?;
    let rank = object.get("r").and_then(Value::as_u64);
    if rank == Some(0) {
        return Err(PeftLoraError::Config(
            "'r' must be greater than zero".into(),
        ));
    }
    Ok(LoraConfig {
        alpha: alpha as f32,
        rank,
    })
}

fn resolve_inputs(input: &Path) -> Result<(PathBuf, PathBuf), PeftLoraError> {
    if input.is_dir() {
        let config = input.join("adapter_config.json");
        let standard = input.join("adapter_model.safetensors");
        let weights = if standard.is_file() {
            standard
        } else {
            let mut found = fs::read_dir(input)
                .map_err(|error| io_error(input, error))?
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                })
                .collect::<Vec<_>>();
            found.sort();
            match found.as_slice() {
                [only] => only.clone(),
                [] => {
                    return Err(PeftLoraError::Unsupported(format!(
                        "{} has no adapter_model.safetensors or other .safetensors file",
                        input.display()
                    )))
                }
                _ => {
                    return Err(PeftLoraError::Unsupported(format!(
                        "{} has multiple .safetensors files; use a PEFT directory with adapter_model.safetensors",
                        input.display()
                    )))
                }
            }
        };
        if !config.is_file() {
            return Err(PeftLoraError::Unsupported(format!(
                "{} has no adapter_config.json",
                input.display()
            )));
        }
        Ok((weights, config))
    } else if input
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
    {
        let parent = input.parent().unwrap_or_else(|| Path::new("."));
        let config = parent.join("adapter_config.json");
        if !config.is_file() {
            return Err(PeftLoraError::Unsupported(format!(
                "{} has no adapter_config.json next to it",
                input.display()
            )));
        }
        Ok((input.to_path_buf(), config))
    } else {
        Err(PeftLoraError::Unsupported(format!(
            "{} is neither a GGUF adapter, a PEFT directory, nor a .safetensors file",
            input.display()
        )))
    }
}

fn split_lora_name(name: &str) -> Option<(&str, Side)> {
    let name = name.strip_prefix("base_model.model.").unwrap_or(name);
    if let Some(base) = name.strip_suffix(".lora_A.default.weight") {
        return Some((base, Side::A));
    }
    if let Some(base) = name.strip_suffix(".lora_B.default.weight") {
        return Some((base, Side::B));
    }
    if let Some(base) = name.strip_suffix(".lora_A.weight") {
        return Some((base, Side::A));
    }
    if let Some(base) = name.strip_suffix(".lora_B.weight") {
        return Some((base, Side::B));
    }
    if let Some(base) = name.strip_suffix(".lora_embedding_A") {
        return Some((base, Side::A));
    }
    if let Some(base) = name.strip_suffix(".lora_embedding_B") {
        return Some((base, Side::B));
    }
    None
}

fn base_layers(base: &Gguf) -> u64 {
    base.tensors
        .iter()
        .filter_map(|tensor| tensor.name.strip_prefix("blk."))
        .filter_map(|rest| rest.split_once('.').map(|(layer, _)| layer))
        .filter_map(|layer| layer.parse::<u64>().ok())
        .max()
        .map(|layer| layer + 1)
        .unwrap_or(0)
}

fn pair_shape(entry: &Entry, name: &str) -> Result<(u64, u64), PeftLoraError> {
    if entry.shape.len() != 2 {
        return Err(PeftLoraError::Unsupported(format!(
            "tensor '{name}' has shape {:?}; only two-dimensional linear LoRA matrices are supported",
            entry.shape
        )));
    }
    Ok((entry.shape[0], entry.shape[1]))
}

/// Convert a PEFT LoRA directory or `.safetensors` file into a GGUF adapter.
pub fn convert_peft_lora(
    input: &Path,
    base: &Path,
    output: &Path,
    force: bool,
) -> Result<PeftLoraReport, PeftLoraError> {
    if input == output || base == output {
        return Err(PeftLoraError::Unsupported(
            "input, base and output must be different files".into(),
        ));
    }
    if output.exists() && !force {
        return Err(PeftLoraError::OutputExists(output.display().to_string()));
    }

    let (weights, config_path) = resolve_inputs(input)?;
    let config = read_config(&config_path)?;
    let base_model = Gguf::open(base).map_err(|error| PeftLoraError::Base(error.to_string()))?;
    let architecture = base_model
        .architecture()
        .ok_or_else(|| PeftLoraError::Base("base model has no general.architecture".into()))?;
    let layers = base_layers(&base_model);
    let base_tensors: HashMap<&str, &crate::gguf::TensorInfo> = base_model
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();

    let mut reader = Reader::open(&weights)?;
    let mut pending: BTreeMap<String, PendingPair> = BTreeMap::new();
    for (name, entry) in &reader.entries {
        let Some((base_name, side)) = split_lora_name(name) else {
            if name.contains(".lora_") || name.contains("lora_magnitude") {
                return Err(PeftLoraError::Unsupported(format!(
                    "adapter tensor '{name}' cannot be merged by llama-export-lora"
                )));
            }
            return Err(PeftLoraError::Unsupported(format!(
                "adapter tensor '{name}' is not a LoRA A/B matrix"
            )));
        };
        if base_name == "model.embed_tokens" {
            return Err(PeftLoraError::Unsupported(
                "embedding LoRA tensors are not supported; only linear layers can be merged".into(),
            ));
        }
        let source_name = format!("{base_name}.weight");
        let dest = map_source_name(&source_name, layers)
            .map_err(|error| PeftLoraError::Unsupported(error.to_string()))?
            .ok_or_else(|| {
                PeftLoraError::Unsupported(format!(
                    "cannot map adapter target '{base_name}' to a base GGUF tensor"
                ))
            })?;
        let slot = pending.entry(dest).or_default();
        let target = match side {
            Side::A => &mut slot.a,
            Side::B => &mut slot.b,
        };
        if target.is_some() {
            return Err(PeftLoraError::Unsupported(format!(
                "duplicate LoRA {} tensor for '{base_name}'",
                match side {
                    Side::A => "A",
                    Side::B => "B",
                }
            )));
        }
        *target = Some((name.clone(), entry.clone()));
    }

    let mut pairs = Vec::new();
    for (dest, pair) in pending {
        let PendingPair { a, b } = pair;
        let (a_name, a_entry) = a.ok_or_else(|| {
            PeftLoraError::Unsupported(format!("LoRA target '{dest}' has no lora_A tensor"))
        })?;
        let (b_name, b_entry) = b.ok_or_else(|| {
            PeftLoraError::Unsupported(format!("LoRA target '{dest}' has no lora_B tensor"))
        })?;
        let (rank, in_features) = pair_shape(&a_entry, &a_name)?;
        let (out_features, b_rank) = pair_shape(&b_entry, &b_name)?;
        if rank != b_rank {
            return Err(PeftLoraError::Shape {
                name: b_name,
                actual: vec![out_features, b_rank],
                expected: vec![out_features, rank],
            });
        }
        let Some(base_tensor) = base_tensors.get(dest.as_str()) else {
            return Err(PeftLoraError::Unsupported(format!(
                "base model has no tensor '{dest}' for this adapter"
            )));
        };
        if base_tensor.dims.len() != 2 {
            return Err(PeftLoraError::Unsupported(format!(
                "base tensor '{dest}' has shape {:?}; only two-dimensional linear layers are supported",
                base_tensor.dims
            )));
        }
        let expected = vec![in_features, out_features];
        if base_tensor.dims != expected {
            return Err(PeftLoraError::Shape {
                name: dest.clone(),
                actual: base_tensor.dims.clone(),
                expected,
            });
        }
        if let Some(config_rank) = config.rank {
            if rank != config_rank {
                return Err(PeftLoraError::Unsupported(format!(
                    "tensor '{a_name}' has rank {rank}, but adapter_config.json says r={config_rank}"
                )));
            }
        }
        pairs.push(Pair {
            dest,
            a_name,
            b_name,
            a: a_entry,
            b: b_entry,
            rank,
            in_features,
            out_features,
        });
    }
    if pairs.is_empty() {
        return Err(PeftLoraError::Empty);
    }

    let mut builder = GgufBuilder::new();
    builder.add_metadata(
        "general.architecture",
        MetadataValue::String(architecture.clone()),
    );
    builder.add_metadata("general.type", MetadataValue::String("adapter".to_string()));
    builder.add_metadata("adapter.type", MetadataValue::String("lora".to_string()));
    builder.add_metadata("adapter.lora.alpha", MetadataValue::Float32(config.alpha));
    builder.add_metadata("general.file_type", MetadataValue::Uint32(0));
    let name = input
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("PEFT LoRA");
    builder.add_metadata("general.name", MetadataValue::String(name.to_string()));

    for pair in &pairs {
        let a_values = decode_floats(
            &pair.a_name,
            &pair.a.dtype,
            &reader.bytes(&pair.a_name)?,
            element_count(&pair.a.shape)?,
        )?;
        let b_values = decode_floats(
            &pair.b_name,
            &pair.b.dtype,
            &reader.bytes(&pair.b_name)?,
            element_count(&pair.b.shape)?,
        )?;
        if a_values.len() as u64 != pair.in_features.saturating_mul(pair.rank)
            || b_values.len() as u64 != pair.out_features.saturating_mul(pair.rank)
        {
            return Err(PeftLoraError::Unsupported(format!(
                "tensor '{}' does not contain the expected number of values",
                pair.a_name
            )));
        }
        // GgufBuilder expects Hugging Face/torch order and reverses it in the
        // header, exactly like llama.cpp's GGUF writer.
        builder.add_f32_tensor(
            format!("{}.lora_a", pair.dest),
            vec![pair.rank, pair.in_features],
            a_values,
        );
        builder.add_f32_tensor(
            format!("{}.lora_b", pair.dest),
            vec![pair.out_features, pair.rank],
            b_values,
        );
    }

    let parent = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    let mut temporary = NamedTempFile::new_in(parent).map_err(|error| io_error(parent, error))?;
    builder
        .write(temporary.as_file_mut())
        .map_err(|error| PeftLoraError::Io(error.to_string()))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|error| io_error(output, error))?;
    let written = Gguf::open(temporary.path())
        .map_err(|error| PeftLoraError::InvalidOutput(error.to_string()))?;
    if !written.is_lora_adapter()
        || written.architecture().as_deref() != Some(architecture.as_str())
    {
        return Err(PeftLoraError::InvalidOutput(
            "the generated file is not a LoRA adapter for the base architecture".into(),
        ));
    }
    if output.exists() {
        fs::remove_file(output).map_err(|error| io_error(output, error))?;
    }
    temporary
        .persist(output)
        .map_err(|error| io_error(output, error.error))?;

    Ok(PeftLoraReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        architecture,
        alpha: config.alpha,
        rank: pairs[0].rank,
        tensors: pairs.len() * 2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    use pmetal_gguf::MetadataValue;
    use serde_json::json;

    fn write_safetensors(path: &Path, tensors: &[(&str, Vec<u64>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for value in values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let mut raw_header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !raw_header.len().is_multiple_of(8) {
            raw_header.push(b' ');
        }
        let mut file = File::create(path).unwrap();
        file.write_all(&(raw_header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&raw_header).unwrap();
        file.write_all(&data).unwrap();
    }

    fn base_model(path: &Path) {
        let mut builder = GgufBuilder::new();
        builder.add_metadata(
            "general.architecture",
            MetadataValue::String("llama".to_string()),
        );
        builder.add_metadata("llama.block_count", MetadataValue::Uint32(1));
        // Torch shape [out, in]; the GGUF header stores [in, out] = [4, 8].
        builder.add_f32_tensor("blk.0.attn_q.weight", vec![8, 4], vec![0.0; 32]);
        let mut file = File::create(path).unwrap();
        builder.write(&mut file).unwrap();
        file.sync_all().unwrap();
    }

    fn adapter(dir: &Path, a_shape: Vec<u64>, b_shape: Vec<u64>) {
        fs::write(
            dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
        )
        .unwrap();
        let a_count = a_shape.iter().product::<u64>() as usize;
        let b_count = b_shape.iter().product::<u64>() as usize;
        write_safetensors(
            &dir.join("adapter_model.safetensors"),
            &[
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                    a_shape,
                    vec![1.0; a_count],
                ),
                (
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                    b_shape,
                    vec![0.5; b_count],
                ),
            ],
        );
    }

    #[test]
    fn converts_peft_matrices_to_gguf_adapter_shapes() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.gguf");
        let output = dir.path().join("adapter.gguf");
        base_model(&base);
        adapter(dir.path(), vec![2, 4], vec![8, 2]);

        let report = convert_peft_lora(dir.path(), &base, &output, false).unwrap();
        assert_eq!(report.architecture, "llama");
        assert_eq!(report.rank, 2);
        assert_eq!(report.tensors, 2);

        let parsed = Gguf::open(&output).unwrap();
        assert!(parsed.is_lora_adapter());
        assert_eq!(parsed.architecture().as_deref(), Some("llama"));
        let a = parsed
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight.lora_a")
            .unwrap();
        let b = parsed
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight.lora_b")
            .unwrap();
        assert_eq!(a.dims, vec![4, 2]);
        assert_eq!(b.dims, vec![2, 8]);
        let alpha = parsed
            .metadata_summary(32)
            .into_iter()
            .find(|(key, _)| key == "adapter.lora.alpha")
            .unwrap()
            .1;
        assert_eq!(alpha, "4");

        let direct = dir.path().join("direct.gguf");
        let report = convert_peft_lora(
            &dir.path().join("adapter_model.safetensors"),
            &base,
            &direct,
            false,
        )
        .unwrap();
        assert_eq!(report.tensors, 2);
        assert!(Gguf::open(&direct).unwrap().is_lora_adapter());
    }

    #[test]
    fn rejects_a_matrix_that_does_not_match_the_base_layer() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.gguf");
        let output = dir.path().join("adapter.gguf");
        base_model(&base);
        adapter(dir.path(), vec![2, 8], vec![4, 2]);

        let error = convert_peft_lora(dir.path(), &base, &output, false).unwrap_err();
        assert!(error.to_string().contains("expected [8, 4]"), "{error}");
        assert!(!output.exists());
    }

    #[test]
    fn rejects_dora_instead_of_producing_an_incorrect_merge() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("base.gguf");
        let output = dir.path().join("adapter.gguf");
        base_model(&base);
        adapter(dir.path(), vec![2, 4], vec![4, 2]);
        fs::write(
            dir.path().join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#,
        )
        .unwrap();

        let error = convert_peft_lora(dir.path(), &base, &output, false).unwrap_err();
        assert!(error.to_string().contains("DoRA"), "{error}");
    }
}
