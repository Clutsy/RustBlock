# Changelog

All notable changes to RustBlock are recorded here. Tags use `vX.Y.Z`, and the
release workflow uses the matching `## [X.Y.Z]` section as the GitHub release
body.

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
