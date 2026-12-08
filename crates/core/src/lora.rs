//! Merge a GGUF or PEFT LoRA adapter into a base model.
//!
//! PEFT directories and `.safetensors` files are converted natively to a
//! temporary GGUF adapter first. The merge itself is delegated to llama.cpp's
//! `llama-export-lora`, the same tool documented by the GGUF LoRA converter.
//! RustBlock validates both files first so a model is never passed where an
//! adapter is required (or the other way around), and keeps the base model
//! read-only.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use thiserror::Error;

use crate::gguf::Gguf;
use crate::imatrix::find_tool;
use crate::lora_peft::convert_peft_lora;

#[derive(Debug, Error)]
pub enum LoraError {
    #[error("llama-export-lora was not found; install llama.cpp or set LLAMA_EXPORT_LORA")]
    MissingTool,
    #[error("cannot read the base model: {0}")]
    BaseGguf(String),
    #[error("cannot read the LoRA adapter: {0}")]
    AdapterGguf(String),
    #[error("the base model is itself a LoRA adapter; choose the original model")]
    BaseIsAdapter,
    #[error("the adapter is not a GGUF LoRA adapter (missing general.type=adapter and adapter.type=lora)")]
    NotLora,
    #[error("cannot convert the PEFT adapter: {0}")]
    Peft(String),
    #[error("architecture mismatch: base is {base}, adapter is {adapter}")]
    ArchitectureMismatch { base: String, adapter: String },
    #[error("the scale must be a finite number")]
    InvalidScale,
    #[error("the output already exists: {0}")]
    OutputExists(String),
    #[error("the output must differ from the base model and the adapter")]
    OutputEqualsInput,
    #[error("llama-export-lora failed: {0}")]
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct MergeReport {
    pub base: PathBuf,
    pub adapter: PathBuf,
    pub output: PathBuf,
    pub scale: f32,
    pub bytes: u64,
    pub seconds: f64,
    pub command: String,
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

/// Merge one GGUF or PEFT LoRA adapter into `base` and write a new model to
/// `output`. PEFT inputs are converted in Rust before the external merge, so no
/// Python or PEFT install is required. `llama-export-lora` is searched through
/// `LLAMA_EXPORT_LORA`, `PATH`, and the same `RUSTBLOCK_*` overrides as the
/// other llama.cpp tools.
pub fn merge_lora(
    base: &Path,
    adapter: &Path,
    output: &Path,
    scale: f32,
    force: bool,
) -> Result<MergeReport, LoraError> {
    if !scale.is_finite() {
        return Err(LoraError::InvalidScale);
    }
    if output == base || output == adapter {
        return Err(LoraError::OutputEqualsInput);
    }
    if output.exists() && !force {
        return Err(LoraError::OutputExists(output.display().to_string()));
    }

    let base_model = Gguf::open(base).map_err(|error| LoraError::BaseGguf(error.to_string()))?;
    if base_model.is_lora_adapter() {
        return Err(LoraError::BaseIsAdapter);
    }
    let peft = adapter.is_dir()
        || adapter
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"));
    // A PEFT adapter is not a GGUF yet. Convert it to a temporary GGUF adapter
    // so the merge still goes through llama.cpp's tested exporter, without
    // making Python or PEFT a requirement. The directory owns the file and is
    // dropped after the external command finishes.
    let mut _temporary_adapter: Option<tempfile::TempDir> = None;
    let adapter_gguf = if peft {
        let temporary = tempfile::Builder::new()
            .prefix("rustblock-lora-")
            .tempdir()
            .map_err(|error| LoraError::Peft(error.to_string()))?;
        let path = temporary.path().join("adapter.gguf");
        convert_peft_lora(adapter, base, &path, true)
            .map_err(|error| LoraError::Peft(error.to_string()))?;
        _temporary_adapter = Some(temporary);
        path
    } else {
        adapter.to_path_buf()
    };
    let adapter_model =
        Gguf::open(&adapter_gguf).map_err(|error| LoraError::AdapterGguf(error.to_string()))?;
    if !adapter_model.is_lora_adapter() {
        return Err(LoraError::NotLora);
    }
    if let (Some(base_arch), Some(adapter_arch)) =
        (base_model.architecture(), adapter_model.architecture())
    {
        if base_arch != adapter_arch {
            return Err(LoraError::ArchitectureMismatch {
                base: base_arch,
                adapter: adapter_arch,
            });
        }
    }

    let tool = find_tool("llama-export-lora").ok_or(LoraError::MissingTool)?;
    let started = Instant::now();
    // llama.cpp splits --lora-scaled on ':', so a Windows drive letter cannot
    // be part of the value. Run from the adapter folder and pass its bare file
    // name; the base and output stay absolute so the changed working directory
    // cannot redirect them.
    let adapter_path = absolute_path(&adapter_gguf);
    let adapter_dir = adapter_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let adapter_name = adapter_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| adapter_path.display().to_string());
    let base_path = absolute_path(base);
    let output_path = absolute_path(output);
    let (lora_flag, lora_arg) = if (scale - 1.0).abs() < f32::EPSILON {
        ("--lora", adapter_name.clone())
    } else {
        ("--lora-scaled", format!("{adapter_name}:{scale}"))
    };
    let result = crate::hidden_command(&tool)
        .current_dir(&adapter_dir)
        .arg("-m")
        .arg(&base_path)
        .arg(lora_flag)
        .arg(&lora_arg)
        .arg("-o")
        .arg(&output_path)
        .output()
        .map_err(|error| LoraError::Failed(format!("{}: {error}", tool.display())))?;
    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        let stdout = String::from_utf8_lossy(&result.stdout);
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(LoraError::Failed(if detail.is_empty() {
            format!("{} exited with status {}", tool.display(), result.status)
        } else {
            detail.to_string()
        }));
    }
    let bytes = fs::metadata(output)
        .map_err(|error| LoraError::Failed(format!("{}: {error}", output.display())))?
        .len();
    if bytes == 0 {
        return Err(LoraError::Failed(format!(
            "{} created an empty output",
            tool.display()
        )));
    }

    Ok(MergeReport {
        base: base.to_path_buf(),
        adapter: adapter.to_path_buf(),
        output: output.to_path_buf(),
        scale,
        bytes,
        seconds: started.elapsed().as_secs_f64(),
        command: format!(
            "(cd {} && {} -m {} {lora_flag} {} -o {})",
            adapter_dir.display(),
            tool.display(),
            base_path.display(),
            lora_arg,
            output_path.display()
        ),
    })
}
