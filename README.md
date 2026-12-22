# RustBlock

<p align="center"><img src="docs/assets/rustblock-wordmark.png" width="420" alt="RustBlock wordmark"></p>

**The native Swiss Army knife for GGUF models.** Reblock Prism ternary files, convert floats, compress to quantized formats, verify and download from Hugging Face or ModelScope — from one steel-and-blocks desktop app. No Python, Node.js or terminal knowledge required.

RustBlock opens the source **read-only**, writes to a temporary file in the destination folder, verifies the result, and only then renames it into place. There is no telemetry and no upload of model data.

Conversion is **multicore and memory-bounded**: independent tensors run in parallel, and a single large tensor is split into codec-aligned spans that are decoded, quantized and re-encoded across all available cores without loading the whole model into RAM.

## What it can do

| Target | What it produces | Lossless? | Best for |
|---|---|---:|---|
| **Reblock** | Prism `PQ2_0`/`PTQ1_0` → standard `Q2_0` | **Yes** | Prism Ternary Bonsai files that stock llama.cpp / LM Studio cannot load |
| **F32** | 32-bit float | Yes, from float sources | Maximum compatibility and precision; very large |
| **F16** | 16-bit float | Yes, from F16 | The usual source for quantization; ~2 bytes per weight |
| **BF16** | bfloat16 | Yes, from float sources | Runtimes/training setups that prefer bfloat16 |
| **Q8_0** | 8-bit block quant | No, lossy | Near-original quality, much smaller than F16 |
| **Q5_0** | 5-bit block quant | No, lossy | Middle ground between Q8_0 and Q4_0 |
| **Q5_1** | 5-bit block quant with stored minimum | No, lossy | Older runtime compatibility |
| **Q4_0** | 4-bit block quant | No, lossy | Small and fast; classic legacy quant |
| **Q4_1** | 4-bit block quant with stored minimum | No, lossy | Slightly better than Q4_0 at a similar size |
| **Q2_K** | Mixed 2-bit K-quant preset | No, lossy | Very tight memory; noticeable quality loss |
| **Q3_K_S** | Uniform 3-bit K-quant | No, lossy | Compromise when Q4_K does not fit |
| **Q3_K_M** | Mixed 3-bit K-quant preset | No, lossy | Better quality than Q3_K_S at a slightly larger size |
| **Q4_K_S** | Uniform 4-bit K-quant | No, lossy | A uniform 4-bit baseline |
| **Q4_K_M** | Mixed 4-bit K-quant preset | No, lossy | The usual quality/size sweet spot |
| **Q5_K_S** | Uniform 5-bit K-quant | No, lossy | Better quality than Q4_K_S at a larger size |
| **Q5_K_M** | Mixed 5-bit K-quant preset | No, lossy | Better quality than Q4_K_M at a larger size |
| **Q6_K** | 6-bit K-quant | No, lossy | Near-F16 quality at a smaller size |
| **IQ4_NL** | 4-bit non-linear quant (32-value blocks) | No, lossy | Q4_0-sized non-linear quant that also works on shorter rows |
| **IQ4_XS** | 4-bit non-linear quant with sub-block scales | No, lossy | Smaller than Q4_K_S with similar quality; best with an importance matrix |
| **TQ1_0** | Ternary 1.69-bit | No, lossy | Tiny ternary models; experimental |
| **TQ2_0** | Ternary 2.06-bit | No, lossy | Tiny ternary models; experimental |
| **MXFP4** | 4-bit block float | No, lossy | Recent small/MoE runtimes; experimental |
| **NVFP4** | NVIDIA 4-bit block float | No, lossy | Recent NVIDIA runtimes; experimental |
| **Q1_0** | 1-bit | No, lossy | Extreme compression; experimental |

**Conversion is not compression.** Reblock is a lossless conversion: it changes the block layout and preserves every ternary value. F32, F16 and BF16 are precision conversions: they change the numeric representation, and F16/BF16 can round an F32 source. The Q* and TQ* targets are compression: they choose new, lower-precision weights and are intentionally lossy. The GUI labels the selected target as lossless conversion, precision conversion or lossy compression, and the start button follows that verb.

The K-quant targets use **llama.cpp-compatible mixed recipes**. `Q4_K_M` and `Q5_K_M` promote attention values and `ffn_down` on the first/last eighth and every third tensor, exactly like `llama-quantize`; `Q3_K_M` uses the early-layer bumps; `Q2_K` uses the GQA-aware value rule. Output and tied embeddings use `Q6_K`. The `_S` targets stay uniform like `llama-quantize`: only the output tensor (and a tied token embedding) moves to `Q6_K`, and `Q4_K_S` promotes the first four attention-value tensors to `Q5_K`. Norms, MoE routers, SSM/hybrid state tensors and other non-quantizable tensors keep their source type. This is a recipe engine, not an importance-matrix calibration. **IQ4_NL and IQ4_XS** are written natively with a fixed non-linear lookup table (finer near zero), and accept an importance matrix; IQ4_XS falls back to IQ4_NL when a row is not a multiple of 256. The lower-bit IQ1/IQ2/IQ3 grid formats can be read as sources, but they are not offered as targets.

Ternary, MXFP4, NVFP4 and Q1_0 are **real native targets**, not placeholders: the output is a valid GGUF that the matching runtime can load. They are extremely lossy on a dense model. TQ1_0/TQ2_0 are meant for models trained or distilled for ternary weights; MXFP4/NVFP4 need a recent runtime; Q1_0 is a last-resort size experiment. Use `Full` verification when you want RustBlock to decode the output again and compare it.

### Lossless reblocking

Prism ML publishes Ternary Bonsai GGUFs in two layouts:

| Format | Type id | Block | Bytes / block | Support |
|---|---:|---:|---:|---|
| `PQ2_0` | 142 | 128 elems | 34 | Prism fork only |
| `PTQ1_0` | 143 | 128 elems | 28 | Prism fork only |
| `Q2_0` | 42 | 64 elems | 18 | upstream llama.cpp / LM Studio |

Both Prism layouts store the same 128 ternary weights and one fp16 scale per block. `PQ2_0` keeps each trit in a 2-bit slot; `PTQ1_0` packs five trits into every byte in base 3 (1.75 bits per weight). RustBlock decodes either layout, splits each 128-value block into two 64-value blocks with the original scale, and writes them as standard `Q2_0`. Nothing is dequantized to float and nothing is requantized, so every represented value is **bit-identical**.

## GUI

![RustBlock Convert view](docs/gui.png)

![RustBlock Discover view](docs/gui-discover.png)

- **Convert** view: drag & drop one or many `.gguf` files, or browse with the native file picker. The right rail keeps the default format, destination, verification and the **Tools → Apply LoRA** action together.
- Choose any of the 24 targets with delayed hover descriptions. Every format is visible at once in a three-column grid — no collapsed “More formats” drawer. Hover a format for about half a second to see what it produces and whether it is a lossless conversion, a precision conversion or lossy compression. The grid is grouped under small labels: **Lossless reblock** (Q2_0, shown when a Prism file is queued), **Float**, **Legacy block**, **K-quant**, **Mixed K-quant** and **IQ / FP4 / 1-bit** (IQ4_NL, IQ4_XS, MXFP4, NVFP4, Q1_0); **TQ1_0/TQ2_0 have their own ternary section** with a separate warning because ternary is a different use case, not a normal requant. The Inspector block editor uses the same groups.
- **Selection drives the batch.** Every queue card has a checkbox, and the queue header has **Select all** with a live count of the checked files. The right rail holds the single **FORMAT** for the batch; the per-file target picker is gone. **Start conversion** and verification run only the checked files, and a mixed selection uses **Start batch** instead of claiming one operation.
- **Prism ternary cards have no target menu.** A `PQ2_0`/`PTQ1_0` source always reblocks to `Q2_0`; the card shows a blinking **Q2_0** badge instead of a dropdown, so the lossless target cannot be changed by mistake.
- Compact queue with live speed/ETA, per-file progress, **stop after the current file** and per-file removal.
- **Fit at a glance.** Each queued file shows a green/yellow/red RAM/VRAM verdict at 4096 tokens; hover for weights, KV cache and overhead. **Suggest a format** runs the budget planner on the largest queued model and keeps lossless Reblock for PQ2_0/PTQ1_0.
- Output next to each input or in a custom folder, with overwrite protection and duplicate-path checks.
- Choose `Off`, `Structure` or `Full` verification per batch; `Structure` is the default. Hover a mode for a short reminder of what it checks. The CLI exposes the same `--verify none|structure|full` levels for scripted checks.
- **Controls and scrolling.** Page-header buttons and modal footers share one height and padding, and every list uses a thin embedded steel scrollbar: the thumb reserves its own space, stays quiet at rest, brightens on hover and lights up while dragged. The top bar uses one line-icon set (swap arrows for Convert, magnifier for Discover, arrow-tray for Downloads, shield-check for Inspector, list rows for Log, gear for Settings, circle-question for Help) and thin window-control strokes. On Convert, **Add files** and **Discover models** use a blue outline and **Start conversion** and **Browse files** use a green fill, so the main actions stand out from the neutral Benchmark and Clear all buttons.
- **Discover** view: opens on the most downloaded GGUF repositories, then search Hugging Face, paste a full `huggingface.co/author/model` link, sort by downloads, likes or update time, and open a repository to see its downloadable GGUF files and sizes. A source switch adds **ModelScope**: it has no public search endpoint, so paste a `modelscope.cn/models/owner/name` link (or `owner/name`) and its files are listed through the official repository API. Every file row shows a fit verdict computed **before the download** from the published weight size plus 512 MiB of runtime overhead; the tooltip states that the KV cache is not included because it needs the model header.
- **Download list.** Every request enters a queue in the Discover rail; one transfer runs at a time so browsing stays responsive. Each card shows byte counts, percentage, smoothed speed, the source and repository, with **Pause/Resume**, Cancel, Dismiss and Clear finished. Pausing holds the range workers in place, so resuming continues from the same bytes instead of restarting the file. A finished file can be added to Convert, opened, inspected or deployed; automatic queueing can be turned off in Settings. Downloads are resumable `.part` files, and **Clean partials** removes interrupted ones.
- **No duplicate clicks.** While a file is queued, downloading or paused, its Discover row replaces **Get** with **Already downloading** (and LoRA adapters use **Get LoRA**). The request is also guarded in the app, so a second click cannot enqueue the same file twice.
- Files whose names indicate an existing quantization (`Q4_K_M`, `Q8_0`, `IQ…`, `TQ…`, `MXFP4`, …) are marked **already quantized** before download. They remain downloadable: the warning only explains that compressing them again compounds the loss. After conversion starts, the tensor types are checked as well; converting a quantized model to another quantized format requires a confirmation, because it compounds the loss.
- **Supported GGUF models and LoRA adapters can be downloaded.** Non-GGUF files are hidden; importance matrices and split shards are rejected. GGUF LoRA adapters are recognised by `general.type=adapter` and `adapter.type=lora` and offer **Apply LoRA** instead of entering the conversion queue. Vision projectors can be downloaded next to their model but never enter the conversion queue. The download function repeats the check before the network request, then re-opens the finished file. A malformed container is removed; a valid GGUF whose tensor types this build cannot convert is **kept with a warning**, because another runtime may still load it. Files already present are shown as cached and can be added to the queue with one click.
- **LoRA adapters.** Open **Tools → Apply LoRA** in the right rail of Convert, choose a GGUF adapter, a PEFT folder or a PEFT `.safetensors` file, select its base model and an output path, then merge with `llama-export-lora`. RustBlock checks both files first: the base must not be an adapter, the adapter must carry LoRA metadata, and the architectures must match. PEFT adapters are converted natively to a temporary GGUF adapter using `adapter_config.json` and the base model's tensor names and shapes; no Python, PEFT install or `convert_lora_to_gguf.py` is needed. DoRA, rsLoRA, rank/alpha patterns, `modules_to_save` and trained biases are rejected rather than merged incorrectly. The base and adapter stay read-only; the merged file is a new F16 GGUF (llama.cpp's export format), which can be quantized afterwards. Scale 1.0 applies the adapter at its trained strength. Install llama.cpp or set `LLAMA_EXPORT_LORA`.
- **Startup splash.** Startup opens in a small centered window (460×420), not a full-window overlay, with the animated mark from `crates/gui/assets/loading-screen.gif` on a transparent background. The bundled MP3 loops during this screen and stops when loading finishes; it can be disabled from **Settings → Startup**. After the minimum display time the window grows into the 1120×700 workspace and stays centered. Hardware detection runs off the UI thread; RAM comes from `GlobalMemoryStatusEx` on Windows instead of a PowerShell child, and every external tool is launched with `CREATE_NO_WINDOW`, so startup does not flash console windows. The workspace opens after the minimum display time even if an update check is still running in the background.
- **Built with iced 0.14** (Elm architecture, no retained widget tree): state, messages and effects are separate from rendering, and the view is a pure function of the state.
- **Frameless custom chrome.** The supplied wordmark image is the only branding in the title bar — no text lockup and no second logo. Minimize, maximize/restore and close are canvas-drawn controls inside the app; the maximize icon switches to a restore icon, closing while a job is running asks for confirmation, and the window can be dragged from the wordmark and resized from its eight-pixel edges and corners. Double-click the wordmark to maximize. A faint wordmark remains as the content backdrop.
- **Settings.** Persisted in `%APPDATA%\RustBlock\settings.json`: conversion confirmation, automatic queueing of finished downloads, the looped **Startup sound**, download folder, model source, Hugging Face endpoint (use `https://hf-mirror.com` when the Hub is blocked), the LM Studio, Jan and Prism/llama.cpp model folders, and the Inspector's recent models. Reset defaults is one click away.
- **Test in a runtime.** Any finished model can be registered in **Ollama** through a generated Modelfile and `ollama create`, or copied into the **LM Studio**, **Jan** or **Prism/llama.cpp** model folder; Jan also receives a `model.yml`. The dialog shows whether each target is actually available, copies run on a worker with progress and can be cancelled.
- **Inspector.** Open a local `.gguf` with the native picker or paste its path. The right pane has two tabs. **Report** leads with a static **SECURITY CHECK**: a verdict chip (NO RED FLAGS, REVIEW or DANGER) and the findings for dangerous chat-template code (Python sandbox escapes, PowerShell/cmd/curl, encoded blobs, hidden directives), executables, archives or command strings after the last tensor, non-zero header and tensor padding, GGUF/ZIP polyglots, high-entropy hidden data, and duplicate or ambiguous metadata and tensor names. The scan never executes the model, and a clean result is not proof that a model is safe. The same tab shows header facts, metadata, the tensor type histogram with byte sizes, a memory estimate and **METADATA CHECKS** — the same static checks as `rustblock meta --validate` (rope values and rotation pairs, context length, embedding and head counts, chat template syntax), with a PASS line or the list of problems. **Block** opens the per-block type editor for the selected tensor. The block list has `#`, name, type and size columns, and a failed read explains why instead of leaving the tab blank. Back and Forward walk the models opened in this session, and **RECENT MODELS** keeps the last eight inspected files (persisted in settings) as equal-width chips for one-click switching.
- The interface is deliberately minimal: dark graphite, neutral steel and square controls, with one action per view. The log panel is collapsed by default and opens with `Ctrl+L` or the Log button; it keeps the last 500 entries. `Esc` closes the topmost open layer: help, close/requantize confirmation, LoRA or deploy dialog, Settings, then the log.

Network access is used **only** when you search or download from a model source. Local conversion works offline.

### Multicore conversion

RustBlock uses every available logical core by default. Set `RUSTBLOCK_THREADS` to leave headroom for inference or to benchmark:

```bash
RUSTBLOCK_THREADS=8 rustblock convert model-f32.gguf model-q5_k.gguf --to q5_k
```

The worker batch has a bounded memory budget (about 768 MiB of estimated peak buffers), so concurrency does not scale RAM with model size. Encoding and positional writes run in the same parallel batch, and a single tensor is split into enough block-aligned spans to keep every worker busy. On the development machine, a 128 MiB single-tensor F32 → Q5_K conversion took about **0.36–0.40 s with 1 thread** and **0.09–0.10 s with 16 threads** (≈4×; measurements vary with disk cache and CPU).

### Hugging Face token

Public repositories work without a token. For gated or private repositories, set a read token before launching:

```bash
export HF_TOKEN=hf_...
# Windows PowerShell: $env:HF_TOKEN = "hf_..."
```

The token is read from the environment and is never written to disk by RustBlock.

## Download

Native builds for Windows, Linux and macOS are published on the
[GitHub Releases page](https://github.com/Clutsy/RustBlock/releases/latest):

- **RustBlock-Setup-x.y.z.exe** - per-user Windows installer in
  `%LOCALAPPDATA%\Programs\RustBlock`, with a Start Menu entry, optional desktop
  shortcut and silent updates. No administrator prompt.
- **RustBlock-x.y.z-portable.zip** - standalone Windows build: the
  `RustBlock.exe` GUI at the root and the CLI in `cli\rustblock.exe`; unpack
  anywhere. Settings still live in `%APPDATA%\RustBlock`.
- **RustBlock-x.y.z-linux-x86_64.tar.gz** - the `RustBlock` GUI and the
  `cli/rustblock` CLI for Linux x86_64 with X11 or Wayland. Unpack and run; no
  installer or root step.
- **RustBlock-x.y.z-macos-arm64.tar.gz** - Apple Silicon build of the GUI and the
  `cli/rustblock` CLI.
- **RustBlock-x.y.z-macos-x86_64.tar.gz** - Intel build of the GUI and the
  `cli/rustblock` CLI.
- **SHA256SUMS.txt** - checksums for every asset.

The installed Windows app checks GitHub Releases on launch. Settings -> **Updates**
shows the latest release, downloads the new installer and restarts into it. The
update is handed to the same per-user installer, so it does not ask for elevation.
Linux and macOS archives are plain builds with no background updater.

The macOS archives are ad-hoc signed but not notarized. If Gatekeeper blocks the
first launch, right-click the app and choose **Open**, or run
`xattr -d com.apple.quarantine RustBlock`.

## Install / build

Requires Rust **1.95+**.

Linux also needs the GUI development libraries at build time:

```bash
sudo apt install libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev \
  libgl1-mesa-dev libx11-dev libxcursor-dev libxrandr-dev libxi-dev
```

Then build the whole workspace:

```bash
cargo build --release
```

Binaries:

- CLI: `target/release/rustblock` (`rustblock.exe` on Windows)
- GUI: `target/release/rustblock-gui` (`RustBlock` after packaging)

Launch the GUI with one or more models:

```bash
cargo run -p rustblock-gui --release -- model-PQ2_0.gguf
```

### Windows installer

The Inno Setup definition lives in `packaging/windows/RustBlock.iss`. After a
native release build:

```powershell
iscc /DMyAppVersion=0.3.0 packaging\windows\RustBlock.iss
```

The installer is written to `dist/RustBlock-Setup-0.3.0.exe`. `site/` contains the
English showcase page; see `site/README.md` for preview and Vercel settings.

## Releases

Pushing a tag that starts with `v` runs `.github/workflows/release.yml`. A verify
job first checks that the tag matches the workspace version and runs fmt, clippy
and the workspace tests. Native runners then build `windows-latest`,
`ubuntu-latest`, `macos-15-intel` and `macos-15`; the publish job writes
`SHA256SUMS.txt`, reads the matching section of `CHANGELOG.md` and creates the
GitHub Release with every asset:

```bash
git tag v0.3.0
git push origin v0.3.0
```

Add the matching `[x.y.z]` section to `CHANGELOG.md` before tagging.

To compile without publishing, open **Actions -> Build -> Run workflow**. The same
four-platform matrix runs and every binary is attached to the workflow run as a
downloadable artifact. A `build-*` tag also triggers that workflow.

## CLI

Inspect a GGUF (metadata, tensor histogram, reblock and native-conversion eligibility):

```bash
rustblock inspect model.gguf
```

Verify without writing anything:

```bash
rustblock verify model.gguf            # full PQ2_0/PTQ1_0 check when applicable
rustblock verify model.gguf --quick    # structure only
```

Convert with the lossless default:

```bash
rustblock convert model-PTQ1_0.gguf model-Q2_0.gguf
```

Convert to another target:

```bash
rustblock convert model-F16.gguf model-Q4_K_M.gguf --to q4_k_m --verify structure
```

Merge a GGUF or PEFT LoRA adapter into its base model (needs `llama-export-lora`):

```bash
rustblock lora base.gguf adapter.gguf base-lora.gguf --scale 1.0
rustblock lora base.gguf path/to/peft-adapter/ base-lora.gguf --scale 1.0
```

`--to` accepts:

```text
reblock | f32 | f16 | bf16 | q8_0 | q5_0 | q5_1 | q4_0 | q4_1 |
q2_k | q3_k | q3_k_m | q3_k_s | q4_k | q4_k_m | q4_k_s |
q5_k | q5_k_m | q5_k_s | q6_k | iq4_nl | iq4_xs |
tq1_0 | tq2_0 | mxfp4 | nvfp4 | q1_0
```

`q3_k`, `q4_k` and `q5_k` are aliases for the mixed `_M` presets, matching llama.cpp. Use the explicit `_S` names for uniform output.

Per-tensor rules and the effective map:

```text
--tensor-type REGEX=TYPE       repeatable override, e.g. attn_v=q5_k
--tensor-type-file FILE        import REGEX=TYPE lines; # starts a comment
--dump-tensor-types FILE       write the effective map, importable again
--allow-requantize             permit already-quantized -> quantized output
```

An explicit override is applied before the preset, and the first matching rule wins. Shape-incompatible choices fall back like llama.cpp (for example `Q4_K` -> `Q5_0`, `IQ4_XS` -> `IQ4_NL` for short rows, and `Q6_K` -> `Q8_0`). Without `--allow-requantize`, converting an already-quantized source to a different quantized type is refused rather than done silently.

With `--imatrix FILE`, the top `--imatrix-percentile` (default 0.2) of tensors are promoted to a higher-precision type, and the per-channel importance weights are passed to the encoders that use them (Q4_0, Q4_1, Q5_0, Q5_1, Q2_K–Q6_K, IQ4_NL, IQ4_XS). The CLI reports how many tensors received weights; `--dump-imatrix-applied FILE` writes their names and `--json` includes `imatrix_weighted_tensors`.

Other options:

```text
--force             overwrite an existing output file
--dry-run           validate and estimate without writing
--verify <level>    none | structure | full   (default: structure)
--json              machine-readable output
```

`reblock` is the default so existing scripts keep working. It is valid for PQ2_0 and PTQ1_0 sources; other targets work from any GGUF whose tensor types the native codec supports.

Choose a target for a memory budget, or record/compare KL divergence with `llama-perplexity`:

```bash
rustblock budget model-F16.gguf --budget-gb 8 --context 4096
rustblock budget model-F16.gguf --budget-gb 8 --output model-Q4_K_M.gguf
rustblock kld model-Q4_K_M.gguf calibration.txt --base reference.kld
rustblock kld model-F16.gguf calibration.txt --record reference.kld
rustblock quality model-F16.gguf model-Q4_K_M.gguf --min-snr 25 --json
```

`quality` prints mean RMSE, SNR and cosine plus the lowest-SNR tensors; `--csv FILE` writes the per-tensor rows. `--min-snr DB` is the explicit quality gate: it passes when the SNR score (importance-weighted when `--imatrix` is given, otherwise the mean) reaches the threshold, adds `score_snr_db`, `min_snr_db` and `snr_ok` to `--json`, and exits non-zero otherwise. There is no hidden default.

Split/merge use a sidecar manifest and header so a split followed by merge is verified against the original SHA-256:

```bash
rustblock split model.gguf parts/ --max-size-mib 4096
rustblock merge parts/model-*.gguf restored.gguf
rustblock hash restored.gguf --expected <sha256>
rustblock meta model.gguf --validate
```

`meta --validate` compiles the Jinja chat template with minijinja (including block/expression syntax) and checks the rope/scaling parameters before a model is shipped, including that `rope.dimension_count` is a whole, even number (rotation pairs) and fits inside the attention head dimension. It does not execute the template with a real conversation or validate the rope pairs against a runtime.

To execute the template with an explicit JSON context (the same shape a runtime receives):

```bash
rustblock meta model.gguf --render-template context.json
rustblock meta model.gguf --render-template context.json --json
```

`context.json` must be a JSON object, for example `{"messages":[{"role":"user","content":"Hello"}],"add_generation_prompt":true}`. The rendered text is printed as-is unless `--json` is used. Rope-pair validation against a live runtime remains an external integration check.

Quantized Hugging Face checkpoints can be dequantized natively to BF16 safetensors before using the Python GGUF bridge. FP8 (`F8_E4M3`, `F8_E4M3FN`, `F8_E5M2`) and AutoAWQ 4-bit GEMM tensors are supported; AWQ matrices are transposed to the Hugging Face `[out_features, in_features]` layout, and the command does not invent model architecture metadata:

```bash
rustblock dequant-safetensors model.safetensors model-bf16.safetensors
rustblock from-safetensors model-dir/ model.gguf --native
rustblock from-safetensors model-dir/ model.gguf --script /path/to/convert_hf_to_gguf.py
```

`--native` converts LLaMA, Mistral, Mixtral, Qwen2 and Qwen3 checkpoints directly to an unquantized GGUF. It handles dense and MoE layouts (per-expert and Transformers 5 fused expert tensors), reads `tokenizer.json` (BPE) or SentencePiece `tokenizer.model`, applies the official `[PAD<id>]` vocabulary padding, and preserves Q/K/V biases. FP8 `F8_E4M3`/`F8_E4M3FN`/`F8_E5M2` and AutoAWQ 4-bit sources are dequantized during conversion. Plain weights are streamed one tensor at a time; 1-D tensors are written as F32 and matrices as F16 for runtime compatibility. Other Hugging Face architectures must use the Python bridge or fail explicitly.

Inspect or trim the model cache:

```bash
rustblock cache ~/Downloads/RustBlock --quota-gib 50 --dry-run --json
rustblock cache ~/Downloads/RustBlock --quota-gib 50
```

For headless download progress, `--events` emits one JSON object per line instead of a single final report:

```bash
rustblock download https://example/models/model.gguf model.gguf --events
rustblock download-many jobs.txt --events
```

Events are `start`, `progress`, `done`, `error` and, for a batch, `summary`; each batch event carries the job `index`. Batch progress is throttled to whole percentages so the stream stays bounded.

## Supported sources and limits

- GGUF **v3** files with `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, K-quants, IQ formats (read from any, write IQ4_NL/IQ4_XS), `Q2_0` and Prism `PQ2_0`/`PTQ1_0` tensors.
- Prism `PTQ1_0` is converted losslessly to `Q2_0`; other ternary targets still require a float source, because changing the ternary layout is not the same as requantizing it.
- Unknown tensor types are refused during conversion rather than guessed, but a downloaded model is not deleted just because this build cannot convert it.
- **Native safetensors → GGUF covers LLaMA, Mistral, Mixtral, Qwen2 and Qwen3 dense/MoE checkpoints with BPE or SentencePiece tokenizers, including direct FP8/AWQ sources.** It does not cover every Hugging Face architecture or every quantized layout; unsupported cases fail explicitly or use the Python bridge.
- LoRA merging supports **one adapter per run** (GGUF, PEFT directory or PEFT `.safetensors`) and requires the external `llama-export-lora` from llama.cpp. PEFT conversion is native and uses the base GGUF to validate every tensor name and shape; Python is not involved. DoRA, rsLoRA, rank/alpha patterns, `modules_to_save`, trained biases and non-linear targets are rejected explicitly. Quantized LoRA adapters are rejected by llama.cpp; keep adapters F16/F32.
- Quantization is inherently lossy. `Full` verification catches structural errors and gross numerical damage; it is not a mathematical proof of model quality.
- The GUI runs one conversion batch and one download transfer at a time. A stop request takes effect after the current file.
- Converted `Q2_0` reblocks need llama.cpp **b11555+** or LM Studio **2.56+**. Other targets need a runtime that supports the chosen GGUF type.
- No model weights are bundled.

## Validation

Validated on 2026-11-07 on the development machine (Windows, 8C/16T, 31.8 GB RAM, RTX 3060 12 GB) with the CPU build of llama.cpp b12176:

- Native conversion and loading: TinyLlama (SentencePiece), Qwen2.5-0.5B BF16, AWQ and FP8, and a tiny fused-expert Mixtral. Every GGUF loaded in llama.cpp; the real models generated coherent text. The tiny Mixtral is a random test checkpoint, so its text is not meaningful.
- Token IDs matched the Hugging Face tokenizers: TinyLlama `<s> The sky is blue` -> `[1, 450, 14744, 338, 7254]`; Qwen `The sky is blue` -> `[785, 12884, 374, 6303]`.
- FP8 E4M3FN: the first dequantized values matched PyTorch. After the decoder fix, only exponent 15 with a full mantissa is NaN and 448 remains finite. The converted Qwen FP8 model loads and generates coherent text.
- AWQ: the native packing and zero-point rules are covered by numeric unit tests; the converted Qwen AWQ model loads and generates coherent text. A full tensor-by-tensor comparison against AutoAWQ was not retained.
- Prism 2B PQ2_0 -> Q2_0: the reblocked file loaded in llama.cpp and generated the same prefix as the original file in the Prism fork.
- GUI: the initial 1120x700 window fits the 1366x768 work area; twelve primary/status color pairs pass WCAG AA (>= 4.5:1). Startup time was not re-measured after the iced port.

Validated on 2026-11-19 on Ubuntu 24.04 (2 vCPU) against the pinned CPU build llama.cpp **b12359** (commit b1b770d90):

- **Recipe parity:** the differential harness (`crates/core/tests/quantize_parity.rs`) passes for `Q2_K`, `Q3_K_S/M`, `Q4_K_S/M`, `Q5_K_S/M`, `Q6_K` and `Q8_0` on an eight-layer F16 fixture: the per-tensor type map is identical to `llama-quantize`. Header bytes, offsets and tensor payloads are not compared, so this is type-map parity, not a byte-identical claim.
- **Runtime:** stories15M converted F16 -> `Q4_K_M` (57 tensors, 93.11 MiB -> 19.32 MiB in 2.0 s) loads in `llama-cli` b12359 and generates coherent text.
- **Resumable download:** `stories15M.gguf` (98,357,920 B) was interrupted at 31% with `stories15M.part` on disk, then resumed (`resumed: true`, first progress at byte 31,377,790), finished at the full size with SHA-256 `61b50d45…f3704a`, identical to a clean download and to the Hub `x-linked-etag`.
- **Split/merge and metadata:** the same model was split into three 40 MiB shards and merged back; the result is byte-identical to the original (SHA-256 `61b50d45…f3704a`, confirmed by `hash --expected`). `meta --validate` passes on the file.

Checked on 2026-12-21 (Windows, Rust 1.100, pmetal-gguf 0.9):

- `cargo test --workspace` passes (core 54, advanced 14, end_to_end 8, transcode 17, GUI 36; the parity test stays ignored without llama-quantize).
- **IQ4_NL and IQ4_XS:** synthetic F32 fixtures convert with full verification (`IQ4_NL` 18 bytes per 32-value block, `IQ4_XS` 136 bytes per 256-value block); a 128-value row falls back to IQ4_NL and an unaligned row to F16. Type ids 20/23 and file types 25/30 are written as in llama.cpp. The `quantize_parity` job against llama.cpp was not run for IQ targets, so byte-level parity with `llama-quantize` for IQ4_NL/IQ4_XS is not claimed.
- **Importance weighting:** a synthetic 256-column matrix reaches the IQ4_XS encoder and is reported by `imatrix_weighted_tensors`; a weighted quality report exposes `weighted_snr_db`. Real imatrix fixtures remain an external gate.
- **Quality gate and rope checks:** `meets_snr` behaviour is unit-tested; `meta --validate` rejects odd and oversized rope dimension counts. Neither was compared with a live runtime.
- **Security scan:** synthetic GGUF fixtures cover a clean template, a Python sandbox escape with duplicate chat-template keys, an appended PE payload with PowerShell commands, non-zero tensor padding and a GGUF/ZIP polyglot. No known-malicious model from the Hub was downloaded or tested, and the scan was not compared with an antivirus or a runtime exploit test.
- The GUI was viewed in a running window on 22 December: Convert and Downloads headers, the embedded scrollbar, the Inspector Report tab showing a DANGER finding from a synthetic malicious chat template, and the Block tab. A second check with three synthetic queued files confirmed the redrawn top-bar icons, the blue/green Convert buttons, the hidden empty-queue Select all row and the removed bottom drop bar, and the Convert/Discover screenshots were refreshed from the running app. Scrollbar hover/drag states, button hover/pressed states and the tooltips were not checked by hand.

Not validated in this environment: 7B/70B runtime, the 10-model fit comparison, numerical MTP/Hadamard execution, a full tensor-by-tensor AWQ comparison, IQ targets loaded in a real llama.cpp runtime, and the 5-person usability study. These remain open in the roadmap; no large model artifacts are kept in the repository.

## Tests

```bash
cargo test --workspace
```

The `llama-quantize` differential parity test is ignored by default because it needs an external pinned build:

```bash
RUSTBLOCK_LLAMA_QUANTIZE=/path/to/llama-quantize \
    cargo test -p rustblock-core --test quantize_parity -- --ignored
```

It quantizes a synthetic F16 GGUF with representative tensor names and compares the per-tensor type map with llama.cpp. Without the variable it reports a skip; the pinned reference build is not bundled.

Coverage includes lossless PQ2_0/PTQ1_0 reblocking, exact F16 conversion, all target conversions (including IQ4_NL/IQ4_XS and their row fallbacks), imatrix-weighted quantization and applied-map reporting, explicit SNR thresholds, static rope-pair validation, the Q2_K/Q3_K_M/Q4_K_M/Q5_K_M recipes, regex and file overrides, MoE/SSM protection, tied embeddings, shape fallback, requantization opt-in, mixed-preset end-to-end metadata, pure ternary output, parallel large-tensor conversion, alignment preservation, source immutability on error, dry-run, overwrite protection, download gating/validation, local HTTP range/hash tests, projector handling, cache quota trimming, budget fallback (including no-hardware and no-fit cases), exact split/merge SHA-256, sliding/MLA/SSM fit estimation, fit-badge classification, Jinja compilation/metadata validation, chat-template rendering with a JSON context, JSON-lines batch download events, native dense/MoE safetensors-to-GGUF conversion, SentencePiece vocabularies, E4M3FN boundary values, native AWQ/FP8 dequantization, border keying of the supplied wordmark, and WCAG AA contrast for the GUI palette.

## Roadmap

The approved phases 2–8, their current implementation status, dependencies and acceptance criteria are tracked in [docs/roadmap.md](docs/roadmap.md). Phase 1 is complete. Phase 8's implementation is complete for its declared architecture scope and was exercised against real checkpoints; a full tensor-by-tensor AWQ comparison remains open, so the phase is still marked partial.

**Roadmap updated 2026-12-21.** The statuses, evidence and open gates are consolidated in [docs/roadmap.md](docs/roadmap.md): the open gates are in the “Open work (external gates)” section, the latest changes are in the header, and section 12 records the online research on what to add next. The 21 December changes include native **IQ4_NL/IQ4_XS** targets, importance weights passed to the quantizers with an applied-map report, the explicit `quality --min-snr` gate, static rope-pair checks in `meta --validate`, and the move to pmetal-gguf 0.9 (Rust 1.95+). Earlier review changes include: `metadata_set`/`prune` refuse input == output (no data loss), download falls back to a `Range` probe when a server rejects HEAD, CSV quality reports escape tensor names, the CLI `inspect` target count is corrected, and the GUI shows the output file name on completed jobs plus new help entries.

The GUI shows color-coded fit badges and uses the budget planner for the “Suggest a format” suggestion. On 2026-11-22 it was **rebuilt from scratch** on iced with a three-tab layout: Convert (queue manager with inline progress, a benchmark banner and job details), Discover (license display, richer cards, a queued download list, Hugging Face/ModelScope sources) and **Inspector** (facts, metadata and the tensor type histogram of a local GGUF). Settings, runtime deployment and the canvas-drawn window controls were added in the same pass, and the activity log has per-level filters. The remaining acceptance gates need external models, runtimes or user sessions: 7B/70B runtime, the 10-model fit comparison, real Ollama/LM Studio installation, numerical MTP/Hadamard execution, a tensor-by-tensor AWQ comparison and the 5-person usability study.

The CLI now also exposes `quality` (including `--min-snr`), `fit`, `split`, `merge`, `meta` (including `--render-template`), `prune`, `diff`, `hash`, `download` and `download-many` (with `--events`), `cache`, `install`, `quick-test`, `imatrix` and `from-safetensors`. GUI help/log, parameter popovers, fit badges, custom window controls and the `Ctrl+O`/`Ctrl+S`/`Ctrl+L`/`F1` shortcuts are available.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

RustBlock is an independent community tool. It is **not affiliated with, endorsed by, or sponsored by** Prism ML, Alibaba Cloud, Hugging Face, LM Studio or Ollama. “Bonsai” and “Ternary Bonsai” are products of Prism ML; Qwen is by Alibaba Cloud. All trademarks belong to their respective owners.
