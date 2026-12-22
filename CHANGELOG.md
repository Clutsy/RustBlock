# Changelog

All notable changes to RustBlock are recorded here. Tags use `vX.Y.Z`, and the
release workflow uses the matching `## [X.Y.Z]` section as the GitHub release
body.

## [Unreleased]

### Added

- **IQ4_NL and IQ4_XS targets.** The 4-bit non-linear formats are real native
  targets in the CLI (`--to iq4_nl|iq4_xs`, `--tensor-type ...=iq4_nl`), the
  GUI format grid and the Inspector block editor. IQ4_XS falls back to IQ4_NL
  when a row is not a multiple of 256. The lower-bit IQ1/IQ2/IQ3 grid formats
  remain read-only sources.
- **Weighted quantization.** `--imatrix` now passes per-channel importance
  weights to the encoders that use them (Q4_0, Q4_1, Q5_0, Q5_1, Q2_K–Q6_K,
  IQ4_NL, IQ4_XS), in addition to the top-percentile type promotion.
  `--dump-imatrix-applied FILE`, the printed tensor count and the JSON field
  `imatrix_weighted_tensors` report which tensors received weights.
- **Explicit SNR gate.** `rustblock quality --min-snr DB` evaluates the
  importance-weighted SNR (or the mean SNR) against an explicit threshold,
  prints PASS/FAIL, adds `score_snr_db`/`min_snr_db`/`snr_ok` to `--json` and
  exits non-zero below the threshold.
- **Static rope-pair validation.** `meta --validate` rejects a
  `rope.dimension_count` that is not a whole, even number or that exceeds the
  attention head dimension. The GUI Inspector shows the same static checks
  under METADATA CHECKS (PASS line or issue list).
- **Roadmap section 13.** Online research dated 22 December 2026 lists the
  missing features in priority order (bit-budget targeting with KL scoring,
  Q3_K_L and IQ3 mixes, FP8 E4M3 and PTQ1_0 source handling, Q2_0 block and
  Hadamard metadata checks, new GGUF metadata keys, scanner hardening, template
  and tokenizer engines, fit controls, Xet/safetensors updates, runtime
  hand-off and ecosystem tools).
- **Static GGUF security scan.** `rustblock_core::scan_security` inspects a
  model without executing it: chat templates for sandbox escapes and hidden
  shell commands (PowerShell, cmd, curl, base64 blobs, hidden directives),
  executables, archives or command strings after the last tensor, non-zero
  header and tensor padding, GGUF/ZIP polyglots, high-entropy hidden data, and
  duplicate or NUL metadata and tensor names. The Inspector Report tab shows
  the verdict (NO RED FLAGS / REVIEW / DANGER) and each finding. A clean
  result is a static check, not proof that the file is safe.

### Changed

- `pmetal-gguf` updated from 0.5 to 0.9; the workspace now requires Rust 1.95+.
  Q5_K uses the library encoder (the 0.5-specific workaround is removed) and
  decoder shapes follow the library's row-major convention.
- The target count is 24 in the CLI, GUI, README and showcase page.
- **GUI polish.** Format targets are grouped under small labels (Lossless
  reblock, Float, Legacy block, K-quant, Mixed K-quant, IQ / FP4 / 1-bit) in
  the Convert rail and the Inspector block editor. The Off/Structure/Full
  verification buttons show their hint on hover, `Esc` closes the topmost open
  layer, and the help modal now describes the single right-rail FORMAT, the
  IQ4 targets, the Inspector metadata checks and the security scan. Page
  header buttons and modal footers use one height and padding, and lists use a
  thin embedded scrollbar with hover and drag states. The Inspector adds
  Report/Block tabs, a SECURITY CHECK section, block-list column headers and
  equal-width recent-model chips. The top-bar icons were redrawn as one line
  set (Convert swap arrows, Discover magnifier, Downloads arrow-tray, Inspector
  shield-check, Log list rows, Settings gear, Help circle) with thin window
  control strokes; on Convert, Add files and Discover models use a blue outline
  and Start conversion and Browse files a green fill, both covered by the WCAG
  AA contrast test. Removed the duplicate bottom drop bar and the empty-queue
  Select all row.

### Checks

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`: core 54, advanced 14, end-to-end 8, transcode 17,
  GUI 36; the parity test is ignored because it needs `llama-quantize`.
- IQ4_NL/IQ4_XS are covered by synthetic full-verification tests. They were
  not run through `quantize_parity` against llama.cpp and not loaded in a live
  runtime. The security scan is covered by synthetic fixtures only (clean
  template, sandbox escape with duplicate template keys, appended PE payload
  with PowerShell commands, non-zero padding, GGUF/ZIP polyglot); it was not
  run against a known malicious Hub model, an antivirus or a runtime exploit.
  The GUI Inspector Report/Block tabs and SECURITY CHECK view were inspected in
  a running window on 22 December with a synthetic malicious GGUF; scrollbar
  hover/drag and tooltips were not checked by hand. The redrawn top-bar icons,
  blue/green Convert buttons, hidden empty-queue Select all row and removed
  drop bar were inspected in a running window with three synthetic queued
  files, and the README/site screenshots were refreshed. Unused
  `site/assets/Loading screen.gif` and the unused `TY_Q1_0` constant were
  removed.

## [0.3.0] - 2026-12-09

### Added

- **Queue selection.** Every Convert card has a checkbox, and the queue header
  has **Select all** with a live count. **Start conversion** and verification
  run only the checked files.
- **Pause and resume downloads.** A running transfer can be paused and resumed
  from the same byte, without restarting the file.
- **LoRA adapters.** Discover offers **Get LoRA** for GGUF adapters, and
  **Tools → Apply LoRA** merges a GGUF adapter or a PEFT folder into its base
  model. PEFT conversion is native and does not need Python.
- **Startup sound.** The bundled MP3 loops while the loading screen is visible.
  **Settings → Startup sound** turns it off or on.
- **Ternary badge.** Prism `PQ2_0`/`PTQ1_0` files show a blinking `Q2_0` badge
  instead of a format menu, because their only valid target is Reblock.
- **Release automation.** The release workflow checks the tag against the
  workspace version, runs the test and lint suite, and publishes this changelog
  with the platform assets.

### Changed

- The per-file target dropdown is gone. The single **FORMAT** in the right rail
  applies to the checked files; files that cannot use it keep their own default.
- Startup is a 460×420 centered window, not a full-window overlay. It grows into
  the 1120×700 workspace when loading finishes.
- The startup MP3 starts when the window opens, together with the loading
  animation, instead of during boot.

### Fixed

- The loading GIF no longer draws a black square around the animated mark.
- The loading screen is centered on the screen instead of opening at the top
  left.
- A Discover row shows **Already downloading** while its file is queued,
  downloading or paused, so Get cannot enqueue it twice.

### Checks

- `cargo fmt --all -- --check`
- `cargo test --workspace`: core 48, advanced 12, end-to-end 8, transcode 16,
  GUI 33; the parity test is ignored because it needs `llama-quantize`.
- `cargo clippy --workspace --all-targets -- -D warnings`
- The loading window, animation and audio were compiled and unit-tested but not
  inspected in a running window.
