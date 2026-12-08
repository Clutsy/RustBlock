//! Lossless Prism ternary -> upstream Q2_0 reblocking.
//!
//! Both Prism formats store exactly the same ternary g128 weights: `PQ2_0`
//! keeps each trit in a 2-bit slot (34 bytes per 128-element block), while
//! `PTQ1_0` packs the trits densely in base 3 (28 bytes per block, 1.75 bpw).
//! Upstream `Q2_0` uses 64-element blocks of 18 bytes. Each 128-element block
//! is rewritten as two `Q2_0` blocks that share the original fp16 scale and
//! contain the same trits, so the represented values are bit-identical.
//!
//! Tensor offsets are recalculated because a source block is 34 or 28 bytes
//! while a Q2_0 block is 18 bytes. The GGUF header is copied verbatim and only
//! fixed-width fields are patched (tensor type, tensor offset, file_type), so
//! all metadata - including the `prism.hadamard.*` keys - is preserved.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use half::f16;
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::gguf::{align_up, patch_u32, patch_u64, Gguf, GgufError};
use crate::types::{TY_PQ2_0, TY_PTQ1_0, TY_Q2_0};

/// `LLAMA_FTYPE_MOSTLY_Q2_0` from llama.h (not the same namespace as GGML types).
pub const LLAMA_FTYPE_MOSTLY_Q2_0: u32 = 41;

const IO_BUF_SIZE: usize = 8 * 1024 * 1024;
const REBLOCK_CHUNK_BLOCKS: usize = IO_BUF_SIZE / 34;
const Q2_BLOCK: usize = 18;
const PQ2_BLOCK: usize = 34;
const PTQ1_BLOCK: usize = 28;
const TERNARY_BLOCK_ELEMS: usize = 128;

fn is_ternary_source(ty: u32) -> bool {
    ty == TY_PQ2_0 || ty == TY_PTQ1_0
}

fn source_block_bytes(ty: u32) -> Option<usize> {
    match ty {
        TY_PQ2_0 => Some(PQ2_BLOCK),
        TY_PTQ1_0 => Some(PTQ1_BLOCK),
        _ => None,
    }
}

#[derive(Debug, Error)]
pub enum ConvertError {
    #[error(transparent)]
    Gguf(#[from] GgufError),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("no PQ2_0 or PTQ1_0 tensors found in the input; nothing to convert")]
    NoPq2,
    #[error(
        "PTQ1_0 can only be reblocked losslessly to Q2_0 (target 'reblock'); \
         any other target would require lossy requantization"
    )]
    Ptq1,
    #[error("tensor '{name}' has unsupported type {ty}")]
    UnsupportedTensor { name: String, ty: u32 },
    #[error(
        "tensor '{name}' is already quantized as {from} and would be requantized to {to}; \
         requantization loses quality and needs explicit confirmation (--allow-requantize)"
    )]
    Requantize {
        name: String,
        from: &'static str,
        to: &'static str,
    },
    #[error("input and output refer to the same file")]
    SameFile,
    #[error("output file already exists (use --force to overwrite): {0}")]
    OutputExists(PathBuf),
    #[error("size overflow while planning the output layout")]
    Overflow,
    #[error("verification failed: {0}")]
    Verify(String),
    #[error("tensor codec failed: {0}")]
    Codec(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Only parse the output to make sure it is structurally readable.
    None,
    /// Also compare the patched header and the tensor table.
    Structure,
    /// Also decode every converted element and compare it bit-for-bit.
    Full,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvertOptions {
    pub force: bool,
    pub dry_run: bool,
    pub verify: VerifyMode,
    /// Requantizing an already-quantized source is refused by default. The UI
    /// asks for explicit confirmation; the CLI exposes `--allow-requantize`.
    pub allow_requantize: bool,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            force: false,
            dry_run: false,
            verify: VerifyMode::Structure,
            allow_requantize: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Rewriting tensor data.
    Converting,
    /// Re-reading and checking the written data.
    Verifying,
}

#[derive(Debug, Clone)]
pub struct Progress {
    pub phase: Phase,
    pub tensor_index: usize,
    pub tensor_name: String,
    pub tensors_total: usize,
    pub bytes_done: u64,
    pub bytes_total: u64,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub input: PathBuf,
    pub output: PathBuf,
    pub tensors_total: usize,
    pub tensors_ternary: usize,
    pub old_file_size: u64,
    pub new_file_size: u64,
    pub old_data_size: u64,
    pub new_data_size: u64,
    pub elapsed: Duration,
    pub dry_run: bool,
    pub verified: VerifyMode,
}

#[derive(Debug, Clone, Copy)]
struct Plan {
    index: usize,
    new_offset: u64,
    new_size: u64,
}

/// Converts Prism `PQ2_0`/`PTQ1_0` tensors in `input` into `Q2_0` in `output`,
/// copying every other tensor byte-for-byte.
///
/// The source file is opened read-only and never modified. The output is
/// written to a temporary file in the destination directory and atomically
/// renamed into place after verification.
pub fn convert(
    input: &Path,
    output: &Path,
    opts: ConvertOptions,
    mut on_progress: Option<&mut dyn FnMut(&Progress)>,
) -> Result<Report, ConvertError> {
    let started = Instant::now();
    let g = Gguf::open(input)?;

    let ternary_count = g.ternary_count();
    if ternary_count == 0 {
        return Err(ConvertError::NoPq2);
    }
    for t in &g.tensors {
        if t.size.is_none() {
            return Err(ConvertError::UnsupportedTensor {
                name: t.name.clone(),
                ty: t.ty,
            });
        }
    }

    let plans = plan_layout(&g)?;
    let old_data_size = g.file_len - g.data_start;
    let new_data_size = plans
        .iter()
        .map(|p| p.new_offset + p.new_size)
        .max()
        .unwrap_or(0);
    let new_file_size = g
        .data_start
        .checked_add(new_data_size)
        .ok_or(ConvertError::Overflow)?;

    if opts.dry_run {
        if opts.verify == VerifyMode::Full {
            emit_phase(
                &mut on_progress,
                &g,
                Phase::Verifying,
                0,
                sum_ternary_sizes(&g),
            );
            verify_source_full(&g, input, &mut on_progress)?;
        }
        return Ok(Report {
            input: input.to_path_buf(),
            output: output.to_path_buf(),
            tensors_total: g.tensors.len(),
            tensors_ternary: ternary_count,
            old_file_size: g.file_len,
            new_file_size,
            old_data_size,
            new_data_size,
            elapsed: started.elapsed(),
            dry_run: true,
            verified: opts.verify,
        });
    }

    if paths_same(input, output)? {
        return Err(ConvertError::SameFile);
    }
    if output.exists() && !opts.force {
        return Err(ConvertError::OutputExists(output.to_path_buf()));
    }

    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        fs::create_dir_all(parent)?;
    }

    let mut tmp = NamedTempFile::new_in(parent)?;
    let mut header = g.header.clone();

    for plan in &plans {
        let t = &g.tensors[plan.index];
        patch_u64(&mut header, t.offset_pos, plan.new_offset)?;
        if is_ternary_source(t.ty) {
            patch_u32(&mut header, t.type_pos, TY_Q2_0)?;
        }
    }
    if let Some(pos) = g.file_type_pos {
        patch_u32(&mut header, pos, LLAMA_FTYPE_MOSTLY_Q2_0)?;
    }

    tmp.write_all(&header)?;

    let mut src = File::open(input)?;
    let mut written: u64 = 0;

    for plan in &plans {
        if plan.new_offset < written {
            return Err(ConvertError::Verify(
                "internal error: tensor layout is not monotonic".into(),
            ));
        }
        write_zeros(&mut tmp, plan.new_offset - written)?;

        let t = &g.tensors[plan.index];
        src.seek(SeekFrom::Start(g.data_start + t.offset))?;
        let tensor_size = t.size.expect("checked above");

        if is_ternary_source(t.ty) {
            let block_bytes = source_block_bytes(t.ty).expect("ternary source has a block size");
            let blocks = tensor_size / block_bytes as u64;
            let mut remaining = blocks;
            let mut inbuf = vec![0u8; REBLOCK_CHUNK_BLOCKS * block_bytes];
            let mut outbuf = vec![0u8; REBLOCK_CHUNK_BLOCKS * 36];
            let mut done = plan.new_offset;

            while remaining > 0 {
                let n = remaining.min(REBLOCK_CHUNK_BLOCKS as u64) as usize;
                src.read_exact(&mut inbuf[..n * block_bytes])?;
                for i in 0..n {
                    let src_block = &inbuf[i * block_bytes..(i + 1) * block_bytes];
                    let dst_block = &mut outbuf[i * 36..(i + 1) * 36];
                    if t.ty == TY_PQ2_0 {
                        reblock_block(src_block, dst_block);
                    } else {
                        reblock_ptq1_block(src_block, dst_block);
                    }
                }
                tmp.write_all(&outbuf[..n * 36])?;
                remaining -= n as u64;
                done += (n * 36) as u64;
                emit_progress(
                    &mut on_progress,
                    plan,
                    &g,
                    Phase::Converting,
                    done,
                    new_data_size,
                );
            }
        } else {
            let mut remaining = tensor_size;
            let mut buf = vec![0u8; IO_BUF_SIZE];
            let mut done = plan.new_offset;
            while remaining > 0 {
                let n = remaining.min(IO_BUF_SIZE as u64) as usize;
                src.read_exact(&mut buf[..n])?;
                tmp.write_all(&buf[..n])?;
                remaining -= n as u64;
                done += n as u64;
                emit_progress(
                    &mut on_progress,
                    plan,
                    &g,
                    Phase::Converting,
                    done,
                    new_data_size,
                );
            }
        }

        written = plan.new_offset + plan.new_size;
    }

    tmp.flush()?;
    tmp.as_file().sync_all()?;

    let out_meta = tmp.as_file().metadata()?;
    if out_meta.len() != new_file_size {
        return Err(ConvertError::Verify(format!(
            "output size is {} bytes, expected {}",
            out_meta.len(),
            new_file_size
        )));
    }

    let g_out = Gguf::open(tmp.path())?;
    if opts.verify != VerifyMode::None {
        emit_phase(&mut on_progress, &g, Phase::Verifying, 0, new_data_size);
        verify_structure(&g, &g_out, &plans)?;
    }
    if opts.verify == VerifyMode::Full {
        verify_full(&g, &g_out, input, tmp.path(), &mut on_progress)?;
    }

    if output.exists() {
        if !opts.force {
            return Err(ConvertError::OutputExists(output.to_path_buf()));
        }
        fs::remove_file(output)?;
    }
    tmp.persist(output).map_err(|e| ConvertError::Io(e.error))?;

    Ok(Report {
        input: input.to_path_buf(),
        output: output.to_path_buf(),
        tensors_total: g.tensors.len(),
        tensors_ternary: ternary_count,
        old_file_size: g.file_len,
        new_file_size,
        old_data_size,
        new_data_size,
        elapsed: started.elapsed(),
        dry_run: false,
        verified: opts.verify,
    })
}

fn emit_progress(
    cb: &mut Option<&mut dyn FnMut(&Progress)>,
    plan: &Plan,
    g: &Gguf,
    phase: Phase,
    bytes_done: u64,
    bytes_total: u64,
) {
    emit(
        cb,
        phase,
        plan.index,
        &g.tensors[plan.index].name,
        g.tensors.len(),
        bytes_done,
        bytes_total,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit(
    cb: &mut Option<&mut dyn FnMut(&Progress)>,
    phase: Phase,
    tensor_index: usize,
    tensor_name: &str,
    tensors_total: usize,
    bytes_done: u64,
    bytes_total: u64,
) {
    if let Some(cb) = cb.as_mut() {
        cb(&Progress {
            phase,
            tensor_index,
            tensor_name: tensor_name.to_string(),
            tensors_total,
            bytes_done,
            bytes_total,
        });
    }
}

fn emit_phase(
    cb: &mut Option<&mut dyn FnMut(&Progress)>,
    g: &Gguf,
    phase: Phase,
    bytes_done: u64,
    bytes_total: u64,
) {
    emit(cb, phase, 0, "", g.tensors.len(), bytes_done, bytes_total);
}

fn sum_ternary_sizes(g: &Gguf) -> u64 {
    g.tensors
        .iter()
        .filter(|t| is_ternary_source(t.ty))
        .filter_map(|t| t.size)
        .fold(0u64, |acc, size| acc.saturating_add(size))
}

fn plan_layout(g: &Gguf) -> Result<Vec<Plan>, ConvertError> {
    let mut order: Vec<usize> = (0..g.tensors.len()).collect();
    order.sort_by_key(|&i| g.tensors[i].offset);

    let mut cursor: u64 = 0;
    let mut plans = Vec::with_capacity(order.len());

    for index in order {
        let t = &g.tensors[index];
        let size = t.size.ok_or_else(|| ConvertError::UnsupportedTensor {
            name: t.name.clone(),
            ty: t.ty,
        })?;

        let new_size = if let Some(block_bytes) = source_block_bytes(t.ty) {
            if size % block_bytes as u64 != 0 {
                return Err(ConvertError::Verify(format!(
                    "tensor '{}' has a {}-byte block size that does not divide its {}-byte payload",
                    t.name, block_bytes, size
                )));
            }
            (size / block_bytes as u64)
                .checked_mul(36)
                .ok_or(ConvertError::Overflow)?
        } else {
            size
        };

        let new_offset = align_up(cursor, g.alignment).ok_or(ConvertError::Overflow)?;
        cursor = new_offset
            .checked_add(new_size)
            .ok_or(ConvertError::Overflow)?;
        plans.push(Plan {
            index,
            new_offset,
            new_size,
        });
    }

    Ok(plans)
}

/// Rewrites one 34-byte PQ2_0 block into two 18-byte Q2_0 blocks.
fn reblock_block(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), 34);
    debug_assert_eq!(dst.len(), 36);
    // Block 1: same d, first 64 codes.
    dst[0..18].copy_from_slice(&src[0..18]);
    // Block 2: same d, second 64 codes.
    dst[18..20].copy_from_slice(&src[0..2]);
    dst[20..36].copy_from_slice(&src[18..34]);
}

/// Decode table for the base-3 trit packing: `TRIT[n][byte]` is the signed
/// trit stored at base-3 digit position `n` of `byte`.
fn ptq1_trit_table() -> &'static [[i8; 256]; 5] {
    static TABLE: OnceLock<[[i8; 256]; 5]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [[0i8; 256]; 5];
        let mut pow = 1u32;
        for row in &mut table {
            for (byte, slot) in row.iter_mut().enumerate() {
                // Mirrors dequantize_row_ptq1_0: the byte is multiplied by
                // 3^n modulo 256, then scaled by 3/256 and biased by -1.
                let q = (byte as u32 * pow) & 0xFF;
                *slot = (((q * 3) >> 8) as i32 - 1) as i8;
            }
            pow = (pow * 3) & 0xFF;
        }
        table
    })
}

/// Decodes the 128 trits of one PTQ1_0 block in logical element order.
///
/// The layout is the Prism base-3 packing, not a plain byte sequence: the
/// first 80 trits come from the first 16 `qs` bytes, the next 40 from the
/// remaining 8 `qs` bytes, and the final 8 from `qh`, each in digit-major
/// order. `d` is the last two bytes of the 28-byte block.
fn decode_ptq1_trits(src: &[u8], out: &mut [i8; TERNARY_BLOCK_ELEMS]) {
    debug_assert_eq!(src.len(), PTQ1_BLOCK);
    let table = ptq1_trit_table();
    let qs = &src[0..24];
    let qh = &src[24..26];

    for n in 0..5 {
        for m in 0..16 {
            out[n * 16 + m] = table[n][qs[m] as usize];
        }
    }
    for n in 0..5 {
        for m in 0..8 {
            out[80 + n * 8 + m] = table[n][qs[16 + m] as usize];
        }
    }
    for n in 0..4 {
        for h in 0..2 {
            out[120 + n * 2 + h] = table[n][qh[h] as usize];
        }
    }
}

/// Encodes 64 signed trits as one 18-byte Q2_0 block (`d: f16`, 16 code bytes,
/// four 2-bit codes per byte, code = trit + 1).
fn encode_q2_block(d: &[u8], trits: &[i8], dst: &mut [u8]) {
    debug_assert_eq!(d.len(), 2);
    debug_assert_eq!(trits.len(), 64);
    debug_assert_eq!(dst.len(), Q2_BLOCK);
    dst[0..2].copy_from_slice(d);
    dst[2..18].fill(0);
    for (j, &trit) in trits.iter().enumerate() {
        let code = (trit + 1) as u8;
        dst[2 + j / 4] |= code << ((j % 4) * 2);
    }
}

/// Rewrites one 28-byte PTQ1_0 block into two 18-byte Q2_0 blocks.
fn reblock_ptq1_block(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), PTQ1_BLOCK);
    debug_assert_eq!(dst.len(), 36);
    let mut trits = [0i8; TERNARY_BLOCK_ELEMS];
    decode_ptq1_trits(src, &mut trits);
    let d = &src[26..28];
    encode_q2_block(d, &trits[0..64], &mut dst[0..18]);
    encode_q2_block(d, &trits[64..128], &mut dst[18..36]);
}

fn write_zeros<W: Write>(w: &mut W, mut n: u64) -> io::Result<()> {
    const ZEROS: [u8; 8192] = [0u8; 8192];
    while n > 0 {
        let k = n.min(ZEROS.len() as u64) as usize;
        w.write_all(&ZEROS[..k])?;
        n -= k as u64;
    }
    Ok(())
}

fn paths_same(input: &Path, output: &Path) -> io::Result<bool> {
    let input = fs::canonicalize(input)?;
    if output.exists() {
        return Ok(input == fs::canonicalize(output)?);
    }

    let out_abs = if output.is_absolute() {
        output.to_path_buf()
    } else {
        std::env::current_dir()?.join(output)
    };
    let parent = out_abs.parent().unwrap_or_else(|| Path::new("."));
    let Some(name) = out_abs.file_name() else {
        return Ok(false);
    };
    let parent = fs::canonicalize(parent)?;
    Ok(input == parent.join(name))
}

fn decode_codes(src: &[u8], count: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= count);
    let d = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    for j in 0..count {
        let byte = src[2 + j / 4];
        let q = (byte >> ((j % 4) * 2)) & 0b11;
        out[j] = (q as i32 - 1) as f32 * d;
    }
}

fn decode_ptq1_values(src: &[u8], out: &mut [f32; TERNARY_BLOCK_ELEMS]) {
    let mut trits = [0i8; TERNARY_BLOCK_ELEMS];
    decode_ptq1_trits(src, &mut trits);
    let d = f16::from_bits(u16::from_le_bytes([src[26], src[27]])).to_f32();
    for (slot, &trit) in out.iter_mut().zip(trits.iter()) {
        *slot = trit as f32 * d;
    }
}

fn decode_ternary_block(ty: u32, src: &[u8], out: &mut [f32; TERNARY_BLOCK_ELEMS]) {
    match ty {
        TY_PQ2_0 => decode_codes(src, TERNARY_BLOCK_ELEMS, out),
        TY_PTQ1_0 => decode_ptq1_values(src, out),
        _ => unreachable!("not a ternary source type"),
    }
}

fn verify_structure(input: &Gguf, output: &Gguf, plans: &[Plan]) -> Result<(), ConvertError> {
    let mut expected = input.header.clone();
    for plan in plans {
        let t = &input.tensors[plan.index];
        patch_u64(&mut expected, t.offset_pos, plan.new_offset)?;
        if is_ternary_source(t.ty) {
            patch_u32(&mut expected, t.type_pos, TY_Q2_0)?;
        }
    }
    if let Some(pos) = input.file_type_pos {
        patch_u32(&mut expected, pos, LLAMA_FTYPE_MOSTLY_Q2_0)?;
    }
    if output.header != expected {
        return Err(ConvertError::Verify(
            "output header differs from the expected patched header".into(),
        ));
    }

    if output.version != input.version
        || output.alignment != input.alignment
        || output.data_start != input.data_start
        || output.tensors.len() != input.tensors.len()
    {
        return Err(ConvertError::Verify(
            "output GGUF parameters do not match the input".into(),
        ));
    }

    let mut by_index: Vec<Option<&Plan>> = vec![None; plans.len()];
    for p in plans {
        by_index[p.index] = Some(p);
    }

    for (i, t_in) in input.tensors.iter().enumerate() {
        let p = by_index[i].ok_or_else(|| {
            ConvertError::Verify(format!("missing layout plan for tensor '{}'", t_in.name))
        })?;
        let t_out = &output.tensors[i];
        if t_in.name != t_out.name || t_in.dims != t_out.dims {
            return Err(ConvertError::Verify(format!(
                "tensor name/shape mismatch at index {i}"
            )));
        }
        let expected_ty = if is_ternary_source(t_in.ty) {
            TY_Q2_0
        } else {
            t_in.ty
        };
        if t_out.ty != expected_ty {
            return Err(ConvertError::Verify(format!(
                "tensor '{}' has type {}, expected {}",
                t_in.name, t_out.ty, expected_ty
            )));
        }
        if t_out.offset != p.new_offset || t_out.size != Some(p.new_size) {
            return Err(ConvertError::Verify(format!(
                "tensor '{}' has wrong offset/size after conversion",
                t_in.name
            )));
        }
    }

    if output.ternary_count() != 0 {
        return Err(ConvertError::Verify(
            "output still contains PQ2_0/PTQ1_0 tensors".into(),
        ));
    }
    if input.file_type.is_some() && output.file_type != Some(LLAMA_FTYPE_MOSTLY_Q2_0) {
        return Err(ConvertError::Verify(format!(
            "output general.file_type is {:?}, expected {}",
            output.file_type, LLAMA_FTYPE_MOSTLY_Q2_0
        )));
    }
    if output.prism_metadata_signature() != input.prism_metadata_signature() {
        return Err(ConvertError::Verify(
            "prism.* metadata (Hadamard/MTP) was not preserved byte-for-byte".into(),
        ));
    }

    let last_end = plans
        .iter()
        .map(|p| p.new_offset + p.new_size)
        .max()
        .unwrap_or(0);
    if output.file_len != input.data_start + last_end {
        return Err(ConvertError::Verify(format!(
            "output file length is {} bytes, expected {}",
            output.file_len,
            input.data_start + last_end
        )));
    }

    Ok(())
}

fn verify_source_full(
    g: &Gguf,
    input: &Path,
    cb: &mut Option<&mut dyn FnMut(&Progress)>,
) -> Result<(), ConvertError> {
    let mut src = File::open(input)?;
    let mut inbuf = vec![0u8; REBLOCK_CHUNK_BLOCKS * PQ2_BLOCK];
    let total = sum_ternary_sizes(g);
    let mut done = 0u64;

    for (index, t) in g.tensors.iter().enumerate() {
        let Some(block_bytes) = source_block_bytes(t.ty) else {
            continue;
        };
        let blocks = t.size.expect("checked earlier") / block_bytes as u64;
        src.seek(SeekFrom::Start(g.data_start + t.offset))?;
        let mut remaining = blocks;
        while remaining > 0 {
            let n = remaining.min(REBLOCK_CHUNK_BLOCKS as u64) as usize;
            src.read_exact(&mut inbuf[..n * block_bytes])?;
            for i in 0..n {
                compare_reblocked_block(
                    &inbuf[i * block_bytes..(i + 1) * block_bytes],
                    t.ty,
                    &t.name,
                )?;
            }
            remaining -= n as u64;
            done += (n * block_bytes) as u64;
            emit(
                cb,
                Phase::Verifying,
                index,
                &t.name,
                g.tensors.len(),
                done,
                total,
            );
        }
    }
    Ok(())
}

fn compare_reblocked_block(src: &[u8], ty: u32, tensor: &str) -> Result<(), ConvertError> {
    let mut old = [0f32; TERNARY_BLOCK_ELEMS];
    decode_ternary_block(ty, src, &mut old);

    let mut dst = [0u8; 36];
    if ty == TY_PQ2_0 {
        reblock_block(src, &mut dst);
    } else {
        reblock_ptq1_block(src, &mut dst);
    }

    let mut first = [0f32; 64];
    decode_codes(&dst[0..18], 64, &mut first);
    let mut second = [0f32; 64];
    decode_codes(&dst[18..36], 64, &mut second);

    for j in 0..64 {
        if old[j].to_bits() != first[j].to_bits() {
            return Err(ConvertError::Verify(format!(
                "dry-run mismatch in tensor '{tensor}' at element {j}"
            )));
        }
        if old[64 + j].to_bits() != second[j].to_bits() {
            return Err(ConvertError::Verify(format!(
                "dry-run mismatch in tensor '{tensor}' at element {}",
                64 + j
            )));
        }
    }
    Ok(())
}

fn verify_full(
    g_in: &Gguf,
    g_out: &Gguf,
    in_path: &Path,
    out_path: &Path,
    cb: &mut Option<&mut dyn FnMut(&Progress)>,
) -> Result<(), ConvertError> {
    let mut src = File::open(in_path)?;
    let mut dst = File::open(out_path)?;

    let mut old_buf = vec![0u8; REBLOCK_CHUNK_BLOCKS * 34];
    let mut new_buf = vec![0u8; REBLOCK_CHUNK_BLOCKS * 36];
    let mut raw_a = vec![0u8; IO_BUF_SIZE];
    let mut raw_b = vec![0u8; IO_BUF_SIZE];
    let total = g_out
        .tensors
        .iter()
        .filter_map(|t| t.size)
        .fold(0u64, |acc, size| acc.saturating_add(size));
    let mut done = 0u64;

    for (i, t_in) in g_in.tensors.iter().enumerate() {
        let t_out = &g_out.tensors[i];
        if t_in.name != t_out.name {
            return Err(ConvertError::Verify(format!(
                "tensor order mismatch at index {i}"
            )));
        }

        src.seek(SeekFrom::Start(g_in.data_start + t_in.offset))?;
        dst.seek(SeekFrom::Start(g_out.data_start + t_out.offset))?;

        let size_in = t_in.size.expect("checked earlier");
        if let Some(block_bytes) = source_block_bytes(t_in.ty) {
            let blocks = size_in / block_bytes as u64;
            let mut remaining = blocks;
            let mut element_base: u64 = 0;
            while remaining > 0 {
                let n = remaining.min(REBLOCK_CHUNK_BLOCKS as u64) as usize;
                src.read_exact(&mut old_buf[..n * block_bytes])?;
                dst.read_exact(&mut new_buf[..n * 36])?;
                for b in 0..n {
                    compare_reblocked_pair(
                        &old_buf[b * block_bytes..(b + 1) * block_bytes],
                        &new_buf[b * 36..(b + 1) * 36],
                        t_in.ty,
                        &t_in.name,
                        element_base,
                    )?;
                    element_base += TERNARY_BLOCK_ELEMS as u64;
                }
                remaining -= n as u64;
                done += (n * 36) as u64;
                emit(
                    cb,
                    Phase::Verifying,
                    i,
                    &t_in.name,
                    g_in.tensors.len(),
                    done,
                    total,
                );
            }
        } else {
            let size_out = t_out.size.expect("checked earlier");
            if size_in != size_out {
                return Err(ConvertError::Verify(format!(
                    "tensor '{}' size changed unexpectedly",
                    t_in.name
                )));
            }
            let mut remaining = size_in;
            while remaining > 0 {
                let n = remaining.min(IO_BUF_SIZE as u64) as usize;
                src.read_exact(&mut raw_a[..n])?;
                dst.read_exact(&mut raw_b[..n])?;
                if raw_a[..n] != raw_b[..n] {
                    return Err(ConvertError::Verify(format!(
                        "raw tensor '{}' differs after conversion",
                        t_in.name
                    )));
                }
                remaining -= n as u64;
                done += n as u64;
                emit(
                    cb,
                    Phase::Verifying,
                    i,
                    &t_in.name,
                    g_in.tensors.len(),
                    done,
                    total,
                );
            }
        }
    }

    Ok(())
}

fn compare_reblocked_pair(
    old: &[u8],
    new: &[u8],
    ty: u32,
    tensor: &str,
    element_base: u64,
) -> Result<(), ConvertError> {
    let mut decoded_old = [0f32; TERNARY_BLOCK_ELEMS];
    decode_ternary_block(ty, old, &mut decoded_old);

    let mut decoded_first = [0f32; 64];
    decode_codes(&new[0..18], 64, &mut decoded_first);
    let mut decoded_second = [0f32; 64];
    decode_codes(&new[18..36], 64, &mut decoded_second);

    for j in 0..64 {
        if decoded_old[j].to_bits() != decoded_first[j].to_bits() {
            return Err(ConvertError::Verify(format!(
                "value mismatch in tensor '{tensor}' at element {}",
                element_base + j as u64
            )));
        }
        if decoded_old[64 + j].to_bits() != decoded_second[j].to_bits() {
            return Err(ConvertError::Verify(format!(
                "value mismatch in tensor '{tensor}' at element {}",
                element_base + 64 + j as u64
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn reblock_splits_codes_in_order() {
        let mut src = [0u8; 34];
        src[0] = 0x00;
        src[1] = 0x3c; // f16 1.0
        for (i, b) in src[2..].iter_mut().enumerate() {
            *b = i as u8;
        }
        let mut dst = [0u8; 36];
        reblock_block(&src, &mut dst);
        assert_eq!(&dst[0..2], &src[0..2]);
        assert_eq!(&dst[2..18], &src[2..18]);
        assert_eq!(&dst[18..20], &src[0..2]);
        assert_eq!(&dst[20..36], &src[18..34]);
    }

    fn encode_ptq1_block(trits: &[i8; TERNARY_BLOCK_ELEMS], d_bits: [u8; 2]) -> [u8; PTQ1_BLOCK] {
        let table = ptq1_trit_table();
        let find = |vals: &[i8]| -> u8 {
            (0..=255u8)
                .find(|&b| {
                    vals.iter()
                        .enumerate()
                        .all(|(n, &v)| table[n][b as usize] == v)
                })
                .expect("every 5-trit combination has a base-3 byte")
        };

        let mut out = [0u8; PTQ1_BLOCK];
        for m in 0..16 {
            out[m] = find(&[
                trits[m],
                trits[16 + m],
                trits[32 + m],
                trits[48 + m],
                trits[64 + m],
            ]);
        }
        for m in 0..8 {
            out[16 + m] = find(&[
                trits[80 + m],
                trits[88 + m],
                trits[96 + m],
                trits[104 + m],
                trits[112 + m],
            ]);
        }
        for h in 0..2 {
            out[24 + h] = find(&[
                trits[120 + h],
                trits[122 + h],
                trits[124 + h],
                trits[126 + h],
            ]);
        }
        out[26..28].copy_from_slice(&d_bits);
        out
    }

    #[test]
    fn reblock_ptq1_preserves_trits() {
        let mut trits = [0i8; TERNARY_BLOCK_ELEMS];
        for (i, trit) in trits.iter_mut().enumerate() {
            *trit = ((i * 7 + 1) % 3) as i8 - 1;
        }
        let src = encode_ptq1_block(&trits, 0x3c00u16.to_le_bytes());
        let mut dst = [0u8; 36];
        reblock_ptq1_block(&src, &mut dst);

        let mut first = [0f32; 64];
        decode_codes(&dst[0..18], 64, &mut first);
        let mut second = [0f32; 64];
        decode_codes(&dst[18..36], 64, &mut second);
        for j in 0..64 {
            assert_eq!(first[j].to_bits(), (trits[j] as f32).to_bits());
            assert_eq!(second[j].to_bits(), (trits[64 + j] as f32).to_bits());
        }
    }

    proptest! {
        #[test]
        fn reblock_preserves_decoded_values(
            d_bits in any::<u16>(),
            codes in proptest::collection::vec(any::<u8>(), 32),
        ) {
            let mut src = [0u8; 34];
            src[0..2].copy_from_slice(&d_bits.to_le_bytes());
            src[2..34].copy_from_slice(&codes);
            let mut dst = [0u8; 36];
            reblock_block(&src, &mut dst);

            let mut old = [0f32; 128];
            decode_codes(&src, 128, &mut old);
            let mut first = [0f32; 64];
            decode_codes(&dst[0..18], 64, &mut first);
            let mut second = [0f32; 64];
            decode_codes(&dst[18..36], 64, &mut second);

            for j in 0..64 {
                prop_assert_eq!(old[j].to_bits(), first[j].to_bits());
                prop_assert_eq!(old[64 + j].to_bits(), second[j].to_bits());
            }
        }
    }
}
