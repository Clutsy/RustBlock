//! UI data model, analysis helpers and filesystem utilities.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rustblock_core::{
    estimate_fit, source_supported, type_info, type_name, FitEstimate, FitRequest, Gguf, Hardware,
    Phase, Report, Target, VerifyMode, TY_PTQ1_0, TY_Q2_0,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Pq2,
    Q2,
    Float,
    Quantized,
    Mixed,
    Ptq1,
    Lora,
    Other,
    Invalid,
}

#[derive(Debug, Clone)]
pub struct Analysis {
    pub version: u32,
    pub file_len: u64,
    pub alignment: u64,
    pub tensors: usize,
    pub pq2: usize,
    pub ptq1: usize,
    pub types: Vec<(u32, usize)>,
    pub supported: bool,
    pub kind: FileKind,
    /// True when the GGUF declares itself a LoRA adapter and must be applied
    /// to a base model rather than converted as a standalone model.
    pub lora: bool,
    /// True for any `general.type=adapter` GGUF, including adapters that are
    /// not LoRA and therefore cannot be merged here.
    pub adapter: bool,
    pub fit: Option<FitEstimate>,
    pub error: Option<String>,
}

impl Analysis {
    pub fn invalid(file_len: u64, error: String) -> Self {
        Self {
            version: 0,
            file_len,
            alignment: 0,
            tensors: 0,
            pq2: 0,
            ptq1: 0,
            types: Vec::new(),
            supported: false,
            kind: FileKind::Invalid,
            lora: false,
            adapter: false,
            fit: None,
            error: Some(error),
        }
    }

    pub fn can_target(&self, target: Target) -> bool {
        if self.error.is_some() || self.adapter {
            return false;
        }
        if target == Target::Reblock {
            self.pq2 + self.ptq1 > 0
        } else {
            self.ptq1 == 0 && self.supported
        }
    }

    /// Prism `PQ2_0`/`PTQ1_0` sources always use the lossless Reblock target.
    pub fn is_prism_ternary(&self) -> bool {
        self.pq2 > 0 || self.ptq1 > 0
    }

    pub fn default_target(&self) -> Target {
        if self.pq2 > 0 || self.ptq1 > 0 {
            Target::Reblock
        } else if matches!(self.kind, FileKind::Float) {
            Target::Q4KM
        } else if matches!(self.kind, FileKind::Quantized | FileKind::Mixed) {
            Target::F16
        } else {
            Target::Q4KM
        }
    }

    pub fn type_summary(&self) -> String {
        let mut parts = Vec::new();
        for (ty, count) in self.types.iter().take(4) {
            parts.push(format!("{} x{}", type_name(*ty), count));
        }
        if self.types.len() > 4 {
            parts.push(format!("+{} types", self.types.len() - 4));
        }
        if parts.is_empty() {
            "no tensors".to_string()
        } else {
            parts.join(" · ")
        }
    }

    pub fn kind_label(&self) -> &'static str {
        if self.adapter && !self.lora {
            return "GGUF adapter (not LoRA)";
        }
        match self.kind {
            FileKind::Pq2 => "PQ2_0 ternary",
            FileKind::Q2 => "Q2_0 ternary",
            FileKind::Float => "float GGUF",
            FileKind::Quantized => "quantized GGUF",
            FileKind::Mixed => "mixed GGUF",
            FileKind::Ptq1 => "PTQ1_0 ternary",
            FileKind::Lora => "LoRA adapter",
            FileKind::Other => "other GGUF",
            FileKind::Invalid => "invalid file",
        }
    }

    /// True when the file already contains compressed weights. Requantizing
    /// such a file cannot recover information that was lost earlier.
    pub fn is_quantized(&self) -> bool {
        matches!(
            self.kind,
            FileKind::Pq2 | FileKind::Q2 | FileKind::Quantized | FileKind::Mixed | FileKind::Ptq1
        )
    }
}

/// Best-effort detection from a file name. Hugging Face exposes sibling names
/// without downloading the tensors, so this is used for the pre-download
/// warning; the actual tensor types are checked again after the file arrives.
/// Prism ternary layouts have a lossless `Q2_0` reblock, so they must not be
/// presented with the requantization warning shown for ordinary quantized
/// GGUFs.
pub fn looks_prism_ternary_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("ptq1") || lower.contains("pq2")
}

/// LoRA adapters are usually published as `...-LoRA-...gguf` or
/// `adapter_model.gguf`. This only decides whether a name should be offered
/// for download; the GGUF metadata is checked after the file arrives.
pub fn looks_lora_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| matches!(token, "lora" | "adapter"))
}

pub fn looks_quantized_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| {
            let bytes = token.as_bytes();
            let starts_q_digit = bytes.len() > 1 && bytes[0] == b'q' && bytes[1].is_ascii_digit();
            let starts_iq_digit =
                bytes.len() > 2 && &bytes[..2] == b"iq" && bytes[2].is_ascii_digit();
            let starts_tq_digit =
                bytes.len() > 2 && &bytes[..2] == b"tq" && bytes[2].is_ascii_digit();
            starts_q_digit
                || starts_iq_digit
                || starts_tq_digit
                || matches!(token, "mxfp4" | "nvfp4" | "pq2" | "ptq1")
        })
}

pub fn analyze(path: &Path, hardware: Hardware) -> Analysis {
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let g = match Gguf::open(path) {
        Ok(g) => g,
        Err(e) => return Analysis::invalid(file_len, e.to_string()),
    };

    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for t in &g.tensors {
        *counts.entry(t.ty).or_insert(0) += 1;
    }
    let types: Vec<(u32, usize)> = counts.iter().map(|(k, v)| (*k, *v)).collect();
    let supported = g.tensors.iter().all(|t| source_supported(t.ty));
    let pq2 = g.pq2_count();
    let ptq1 = g.tensors.iter().filter(|t| t.ty == TY_PTQ1_0).count();
    let q2 = g.tensors.iter().filter(|t| t.ty == TY_Q2_0).count();
    let all_float = g.tensors.iter().all(|t| matches!(t.ty, 0 | 1 | 30));
    let any_quant = g.tensors.iter().any(|t| {
        matches!(
            t.ty,
            2 | 3
                | 6
                | 7
                | 8
                | 9
                | 10
                | 11
                | 12
                | 13
                | 14
                | 15
                | 16
                | 17
                | 18
                | 19
                | 20
                | 21
                | 22
                | 23
                | 29
                | 34
                | 35
                | 39
                | 40
                | 41
                | 42
        )
    });

    let adapter = g.is_adapter();
    let lora = g.is_lora_adapter();
    let kind = if lora {
        FileKind::Lora
    } else if ptq1 > 0 {
        FileKind::Ptq1
    } else if pq2 > 0 {
        FileKind::Pq2
    } else if !supported {
        FileKind::Other
    } else if q2 > 0 && types.len() == 1 {
        FileKind::Q2
    } else if q2 > 0 {
        FileKind::Mixed
    } else if all_float {
        FileKind::Float
    } else if any_quant {
        FileKind::Quantized
    } else {
        FileKind::Other
    };

    let fit = rustblock_core::estimate_fit(
        path,
        FitRequest {
            hardware: Some(hardware),
            ..FitRequest::default()
        },
    )
    .ok();

    Analysis {
        version: g.version,
        file_len: g.file_len,
        alignment: g.alignment,
        tensors: g.tensors.len(),
        pq2,
        ptq1,
        types,
        supported,
        kind,
        lora,
        adapter,
        fit,
        error: None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyKind {
    Exact,
    Structure,
}

#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    pub tensors: usize,
    pub kind: VerifyKind,
    pub label: String,
}

#[derive(Debug, Clone)]
pub struct RunState {
    pub phase: Phase,
    pub done: u64,
    pub total: u64,
    pub speed: f64,
    pub current_tensor: String,
    pub tensor_index: usize,
    pub tensors_total: usize,
    last_time: Instant,
    last_done: u64,
}

impl RunState {
    pub fn new(total: u64) -> Self {
        Self {
            phase: Phase::Converting,
            done: 0,
            total: total.max(1),
            speed: 0.0,
            current_tensor: String::new(),
            tensor_index: 0,
            tensors_total: 0,
            last_time: Instant::now(),
            last_done: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        phase: Phase,
        done: u64,
        total: u64,
        tensor_index: usize,
        tensor_name: String,
        tensors_total: usize,
    ) {
        let now = Instant::now();
        let reset = phase != self.phase || done < self.last_done;
        if reset {
            self.speed = 0.0;
            self.last_done = done;
            self.last_time = now;
        } else {
            let dt = now.duration_since(self.last_time).as_secs_f64();
            if dt >= 0.02 {
                let inst = (done - self.last_done) as f64 / dt;
                self.speed = if self.speed <= 0.0 {
                    inst
                } else {
                    self.speed * 0.78 + inst * 0.22
                };
                self.last_done = done;
                self.last_time = now;
            }
        }
        self.phase = phase;
        self.done = done;
        self.total = total.max(1);
        self.current_tensor = tensor_name;
        self.tensor_index = tensor_index;
        self.tensors_total = tensors_total;
    }

    pub fn fraction(&self) -> f32 {
        (self.done as f64 / self.total as f64).clamp(0.0, 1.0) as f32
    }

    pub fn eta(&self) -> Option<Duration> {
        if self.speed < 1.0 || self.done >= self.total {
            return None;
        }
        let secs = (self.total - self.done) as f64 / self.speed;
        if secs.is_finite() && secs < 86_400.0 * 30.0 {
            Some(Duration::from_secs_f64(secs))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub enum JobStatus {
    Ready,
    Running(RunState),
    Done {
        report: Report,
        target: Target,
    },
    Verified {
        outcome: VerifyOutcome,
        elapsed: Duration,
    },
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct Job {
    pub id: u64,
    pub input: PathBuf,
    pub analysis: Analysis,
    pub status: JobStatus,
    pub target: Target,
    /// Checked in the conversion queue; only checked files run.
    pub selected: bool,
}

impl Job {
    pub fn file_name(&self) -> String {
        self.input
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.input.display().to_string())
    }

    /// The output path the job will produce (or produced), given the mode.
    pub fn planned_output(&self, mode: &OutputMode) -> PathBuf {
        output_path(&self.input, self.target, mode)
    }

    /// The output path of a finished job, if it is done and the file exists.
    pub fn done_output(&self) -> Option<PathBuf> {
        match &self.status {
            JobStatus::Done { report, .. } => report.output.exists().then(|| report.output.clone()),
            _ => None,
        }
    }
}

/// One tensor (block) as listed and edited by the inspector.
#[derive(Debug, Clone)]
pub struct InspectorBlock {
    pub name: String,
    pub ty: u32,
    pub type_name: &'static str,
    pub dims: Vec<u64>,
    pub elements: u64,
    /// On-disk bytes, or 0 for a type this build cannot size.
    pub bytes: u64,
    /// Absolute offset of the payload in the file.
    pub offset: u64,
    /// Elements and bytes per stored block (0 when the layout is unknown).
    pub block: u64,
    pub block_bytes: u64,
    pub bits_per_weight: f64,
    /// Fraction of all tensor bytes in the file.
    pub share: f32,
}

impl InspectorBlock {
    /// Case-insensitive name/type match for the inspector filter.
    pub fn matches(&self, filter: &str) -> bool {
        let filter = filter.trim().to_ascii_lowercase();
        filter.is_empty()
            || self.name.to_ascii_lowercase().contains(&filter)
            || self.type_name.to_ascii_lowercase().contains(&filter)
    }
}

/// Right pane of the Inspector: the file report with the security scan, or
/// the editor for the selected block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorPane {
    Report,
    Block,
}

/// A loaded GGUF for the inspector view: facts, metadata, tensor histogram
/// and the memory estimate. `open` returns `None` for unreadable files.
#[derive(Debug, Clone)]
pub struct InspectorData {
    pub path: PathBuf,
    pub version: u32,
    pub file_len: u64,
    pub alignment: u64,
    pub data_start: u64,
    pub tensors: usize,
    /// Every tensor in header order, with its layout and size.
    pub blocks: Vec<InspectorBlock>,
    pub pq2: usize,
    pub ptq1: usize,
    pub file_type: Option<u32>,
    /// Up to 12 `(key, value)` metadata entries, in header order.
    pub metadata: Vec<(String, String)>,
    /// `(type name, count, bytes on disk)` sorted by disk size, biggest first.
    pub histogram: Vec<(String, usize, u64)>,
    pub weights_bytes: u64,
    pub fit: Option<FitEstimate>,
    /// Static metadata problems from `rustblock_core::validate_metadata` as
    /// `(key, message)`. Empty when every check passes.
    pub metadata_checks: Vec<(String, String)>,
    /// Why the checks could not run, when validation failed to read the file.
    pub metadata_check_error: Option<String>,
    /// Static malware scan of the chat template, padding and trailing bytes.
    pub security: Option<rustblock_core::SecurityReport>,
    /// Why the security scan could not run.
    pub security_error: Option<String>,
}

impl InspectorData {
    pub fn open(path: &Path) -> Option<Self> {
        let g = Gguf::open(path).ok()?;
        let (metadata_checks, metadata_check_error) = match rustblock_core::validate_metadata(path)
        {
            Ok(report) => (
                report
                    .issues
                    .into_iter()
                    .map(|issue| (issue.key, issue.message))
                    .collect(),
                None,
            ),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
        let (security, security_error) = match rustblock_core::scan_security(path) {
            Ok(report) => (Some(report), None),
            Err(error) => (None, Some(error.to_string())),
        };
        let fit = estimate_fit(
            path,
            FitRequest {
                hardware: Some(Hardware::default()),
                ..FitRequest::default()
            },
        )
        .ok();
        let weights_bytes: u64 = g.tensors.iter().filter_map(|t| t.size).sum();
        let blocks: Vec<InspectorBlock> = g
            .tensors
            .iter()
            .map(|tensor| {
                let info = type_info(tensor.ty);
                let bytes = tensor.size.unwrap_or(0);
                InspectorBlock {
                    name: tensor.name.clone(),
                    ty: tensor.ty,
                    type_name: type_name(tensor.ty),
                    dims: tensor.dims.clone(),
                    elements: tensor.element_count(),
                    bytes,
                    offset: g.data_start + tensor.offset,
                    block: info.map(|info| info.block).unwrap_or(0),
                    block_bytes: info.map(|info| info.bytes).unwrap_or(0),
                    bits_per_weight: info
                        .map(|info| info.bytes as f64 * 8.0 / info.block as f64)
                        .unwrap_or(0.0),
                    share: if weights_bytes > 0 {
                        bytes as f32 / weights_bytes as f32
                    } else {
                        0.0
                    },
                }
            })
            .collect();
        let mut by_type: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
        for tensor in &g.tensors {
            let entry = by_type.entry(tensor.ty).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += tensor.size.unwrap_or(0);
        }
        let mut histogram: Vec<(String, usize, u64)> = by_type
            .into_iter()
            .map(|(ty, (count, bytes))| (type_name(ty).to_string(), count, bytes))
            .collect();
        histogram.sort_by_key(|(_, _, bytes)| std::cmp::Reverse(*bytes));
        Some(Self {
            path: path.to_path_buf(),
            version: g.version,
            file_len: g.file_len,
            alignment: g.alignment,
            data_start: g.data_start,
            tensors: g.tensors.len(),
            blocks,
            pq2: g.pq2_count(),
            ptq1: g.tensors.iter().filter(|t| t.ty == TY_PTQ1_0).count(),
            file_type: g.file_type,
            metadata: g.metadata_summary(12),
            histogram,
            weights_bytes,
            fit,
            metadata_checks,
            metadata_check_error,
            security,
            security_error,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputMode {
    NextToInput,
    Custom(PathBuf),
}

/// Where Discover looks for models. ModelScope is link-driven because its
/// public search endpoint is not available to every network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    HuggingFace,
    ModelScope,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Self::HuggingFace => "Hugging Face",
            Self::ModelScope => "ModelScope",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadState {
    Queued,
    Running,
    Paused,
    Done,
    Failed,
    Cancelled,
}

impl DownloadState {
    pub fn is_finished(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub target: Target,
    pub verify: VerifyMode,
    pub overwrite: bool,
    pub output_mode: OutputMode,
    pub download_dir: PathBuf,
    /// Model source used by Discover.
    pub source: Source,
    /// Queue a finished download automatically.
    pub auto_add_downloads: bool,
    /// Read the whole download back to check its SHA-256. Off skips that pass
    /// on slow disks, so only the published size is checked.
    pub verify_downloads: bool,
    /// Ask before converting an already quantized model again.
    pub confirm_requantize: bool,
    /// Loop the bundled startup clip while the loading screen is visible.
    pub startup_sound: bool,
    /// Hub endpoint; `https://hf-mirror.com` works as a drop-in mirror.
    pub hf_endpoint: String,
    /// Runtime model folders used by the deploy dialog.
    pub lmstudio_dir: PathBuf,
    pub jan_dir: PathBuf,
    pub prism_dir: PathBuf,
    /// Most recently inspected models, newest first.
    pub recent_inspected: Vec<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            target: Target::Q4KM,
            verify: VerifyMode::Structure,
            overwrite: false,
            output_mode: OutputMode::NextToInput,
            download_dir: default_download_dir(),
            source: Source::HuggingFace,
            auto_add_downloads: true,
            verify_downloads: true,
            confirm_requantize: true,
            startup_sound: true,
            hf_endpoint: "https://huggingface.co".to_string(),
            lmstudio_dir: home_dir()
                .map(|home| home.join(".lmstudio").join("models"))
                .unwrap_or_else(|| PathBuf::from(".lmstudio/models")),
            jan_dir: std::env::var_os("APPDATA")
                .map(|appdata| PathBuf::from(appdata).join("Jan").join("data"))
                .or_else(|| home_dir().map(|home| home.join("Jan").join("data")))
                .unwrap_or_else(|| PathBuf::from("Jan/data")),
            prism_dir: home_dir()
                .map(|home| home.join(".prism").join("models"))
                .unwrap_or_else(|| PathBuf::from(".prism/models")),
            recent_inspected: Vec::new(),
        }
    }
}

impl Settings {
    /// Read the settings file, falling back to defaults field by field so a
    /// partial or hand-edited file never prevents the app from starting.
    pub fn load() -> Self {
        let mut settings = Self::default();
        let Ok(text) = std::fs::read_to_string(settings_path()) else {
            return settings;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            return settings;
        };
        if let Some(target) = value.get("target").and_then(|v| v.as_str()) {
            if let Some(found) = Target::ALL
                .iter()
                .copied()
                .find(|candidate| candidate.short() == target)
            {
                settings.target = found;
            }
        }
        if let Some(mode) = value.get("verify").and_then(|v| v.as_str()) {
            settings.verify = match mode {
                "none" => VerifyMode::None,
                "full" => VerifyMode::Full,
                _ => VerifyMode::Structure,
            };
        }
        settings.overwrite = value
            .get("overwrite")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.overwrite);
        if let Some(path) = value.get("output_dir").and_then(|v| v.as_str()) {
            if !path.trim().is_empty() {
                settings.output_mode = OutputMode::Custom(PathBuf::from(path));
            }
        }
        for (key, slot) in [
            ("download_dir", &mut settings.download_dir),
            ("lmstudio_dir", &mut settings.lmstudio_dir),
            ("jan_dir", &mut settings.jan_dir),
            ("prism_dir", &mut settings.prism_dir),
        ] {
            if let Some(path) = value.get(key).and_then(|v| v.as_str()) {
                if !path.trim().is_empty() {
                    *slot = PathBuf::from(path);
                }
            }
        }
        if let Some(source) = value.get("source").and_then(|v| v.as_str()) {
            settings.source = match source {
                "modelscope" => Source::ModelScope,
                _ => Source::HuggingFace,
            };
        }
        settings.auto_add_downloads = value
            .get("auto_add_downloads")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.auto_add_downloads);
        settings.verify_downloads = value
            .get("verify_downloads")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.verify_downloads);
        settings.confirm_requantize = value
            .get("confirm_requantize")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.confirm_requantize);
        settings.startup_sound = value
            .get("startup_sound")
            .and_then(|v| v.as_bool())
            .unwrap_or(settings.startup_sound);
        if let Some(items) = value.get("recent_inspected").and_then(|v| v.as_array()) {
            settings.recent_inspected = items
                .iter()
                .filter_map(|item| item.as_str())
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(PathBuf::from)
                .take(8)
                .collect();
        }
        if let Some(endpoint) = value.get("hf_endpoint").and_then(|v| v.as_str()) {
            if endpoint.starts_with("http") {
                settings.hf_endpoint = endpoint.trim_end_matches('/').to_string();
            }
        }
        settings
    }

    /// Persist the settings. Failures are silent: the app works with the
    /// in-memory values even when the config directory is read-only.
    pub fn save(&self) {
        let value = serde_json::json!({
            "target": self.target.short(),
            "verify": match self.verify {
                VerifyMode::None => "none",
                VerifyMode::Structure => "structure",
                VerifyMode::Full => "full",
            },
            "overwrite": self.overwrite,
            "output_dir": match &self.output_mode {
                OutputMode::NextToInput => serde_json::Value::Null,
                OutputMode::Custom(path) => serde_json::Value::String(path.display().to_string()),
            },
            "download_dir": self.download_dir.display().to_string(),
            "source": match self.source {
                Source::HuggingFace => "huggingface",
                Source::ModelScope => "modelscope",
            },
            "auto_add_downloads": self.auto_add_downloads,
            "verify_downloads": self.verify_downloads,
            "confirm_requantize": self.confirm_requantize,
            "startup_sound": self.startup_sound,
            "hf_endpoint": self.hf_endpoint,
            "lmstudio_dir": self.lmstudio_dir.display().to_string(),
            "jan_dir": self.jan_dir.display().to_string(),
            "prism_dir": self.prism_dir.display().to_string(),
            "recent_inspected": self
                .recent_inspected
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>(),
        });
        if let Ok(text) = serde_json::to_string_pretty(&value) {
            let dir = config_dir();
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(dir.join("settings.json"), text);
        }
    }
}

pub fn config_dir() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(|appdata| PathBuf::from(appdata).join("RustBlock"))
        .or_else(|| home_dir().map(|home| home.join(".config").join("rustblock")))
        .unwrap_or_else(|| PathBuf::from(".rustblock"))
}

pub fn settings_path() -> PathBuf {
    config_dir().join("settings.json")
}

pub fn default_download_dir() -> PathBuf {
    home_dir()
        .map(|h| h.join("Downloads").join("RustBlock"))
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_default()
                .join("RustBlock-models")
        })
}

pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

pub fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| h[i..i + n.len()].eq_ignore_ascii_case(n))
}

fn strip_quant_suffix(base: &str) -> &str {
    if let Some(pos) = base.rfind(['-', '.', '_']) {
        let tail = &base[pos + 1..];
        let upper = tail.to_ascii_uppercase();
        if upper.starts_with('Q')
            || upper.starts_with("IQ")
            || upper.starts_with("TQ")
            || upper.starts_with("PQ2")
            || upper.starts_with("PTQ1")
            || upper.starts_with("BF16")
            || upper.starts_with("F16")
            || upper.starts_with("F32")
        {
            return &base[..pos];
        }
    }
    base
}

pub fn output_path(input: &Path, target: Target, mode: &OutputMode) -> PathBuf {
    let file_name = input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model.gguf".to_string());
    let lower = file_name.to_ascii_lowercase();
    let stem = if lower.ends_with(".gguf") {
        &file_name[..file_name.len() - 5]
    } else {
        &file_name[..]
    };

    let new_name = if target == Target::Reblock {
        if let Some(pos) = find_ascii_case_insensitive(&file_name, "PQ2_0") {
            format!("{}Q2_0{}", &file_name[..pos], &file_name[pos + 5..])
        } else if let Some(pos) = find_ascii_case_insensitive(&file_name, "PTQ1_0") {
            format!("{}Q2_0{}", &file_name[..pos], &file_name[pos + 6..])
        } else {
            format!("{}-Q2_0.gguf", strip_quant_suffix(stem))
        }
    } else {
        format!("{}-{}.gguf", strip_quant_suffix(stem), target.short())
    };

    match mode {
        OutputMode::NextToInput => input.with_file_name(new_name),
        OutputMode::Custom(dir) if !dir.as_os_str().is_empty() => dir.join(new_name),
        OutputMode::Custom(_) => input.with_file_name(new_name),
    }
}

#[cfg(windows)]
pub fn path_key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

#[cfg(not(windows))]
pub fn path_key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else if value < 10.0 {
        format!("{value:.2} {}", UNITS[unit])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

pub fn human_speed(bytes_per_second: f64) -> String {
    if !bytes_per_second.is_finite() || bytes_per_second <= 0.0 {
        "-".to_string()
    } else {
        format!("{}/s", human_bytes(bytes_per_second as u64))
    }
}

pub fn human_duration(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        if secs == 0 {
            format!("{} ms", d.as_millis())
        } else {
            format!("{secs} s")
        }
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

/// Remove only interrupted-download sidecars from the model folder. Completed
/// `.gguf` files and unrelated files are left untouched.
pub fn clear_partial_files(dir: &Path) -> Result<usize, String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
    let mut removed = 0usize;
    for entry in entries {
        let entry = entry.map_err(|error| format!("cannot read download folder: {error}"))?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("part") {
            continue;
        }
        std::fs::remove_file(&path)
            .map_err(|error| format!("cannot remove {}: {error}", path.display()))?;
        removed += 1;
    }
    Ok(removed)
}

pub fn shorten(text: &str, max_chars: usize) -> String {
    if max_chars < 8 {
        return text.to_string();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let head: String = text.chars().take(max_chars / 2 - 1).collect();
    let tail: String = text
        .chars()
        .skip(count - (max_chars - max_chars / 2 - 1))
        .collect();
    format!("{head}…{tail}")
}

#[cfg(test)]
mod tests {
    use super::{
        clear_partial_files, looks_lora_name, looks_prism_ternary_name, looks_quantized_name,
        output_path, OutputMode,
    };
    use rustblock_core::Target;
    use std::path::Path;

    #[test]
    fn reblock_output_replaces_both_prism_suffixes() {
        let mode = OutputMode::NextToInput;
        let pq2 = output_path(Path::new("model-PQ2_0.gguf"), Target::Reblock, &mode);
        assert_eq!(pq2.file_name().unwrap(), "model-Q2_0.gguf");
        let ptq1 = output_path(Path::new("model-PTQ1_0.gguf"), Target::Reblock, &mode);
        assert_eq!(ptq1.file_name().unwrap(), "model-Q2_0.gguf");
    }

    #[test]
    fn recognizes_quantized_file_names_without_flagging_qwen() {
        assert!(looks_quantized_name("model-Q4_K_M.gguf"));
        assert!(looks_quantized_name("Qwen3-8B-Q8_0.gguf"));
        assert!(looks_quantized_name("model-IQ3_XS.gguf"));
        assert!(looks_quantized_name("model-TQ2_0.gguf"));
        assert!(looks_quantized_name("model-PTQ1_0.gguf"));
        assert!(looks_prism_ternary_name("model-PTQ1_0.gguf"));
        assert!(looks_prism_ternary_name("model-PQ2_0.gguf"));
        assert!(!looks_prism_ternary_name("model-Q4_K_M.gguf"));
        assert!(!looks_quantized_name("Qwen3-8B-F16.gguf"));
        assert!(!looks_quantized_name("virgin-model.gguf"));
    }

    #[test]
    fn recognizes_lora_adapter_file_names() {
        assert!(looks_lora_name("model-LoRA-F16.gguf"));
        assert!(looks_lora_name("adapter_model.gguf"));
        assert!(!looks_lora_name("model-Q4_K_M.gguf"));
    }

    #[test]
    fn clears_only_partial_downloads() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("model.gguf.part");
        let complete = dir.path().join("model.gguf");
        std::fs::write(&partial, b"partial").unwrap();
        std::fs::write(&complete, b"complete").unwrap();
        assert_eq!(clear_partial_files(dir.path()).unwrap(), 1);
        assert!(!partial.exists());
        assert!(complete.exists());
    }
}
