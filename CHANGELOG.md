# Changelog

[![Commits since v0.2.0](https://img.shields.io/github/commits-since/imazen/zensally/v0.2.0)](https://github.com/imazen/zensally/compare/v0.2.0...main)

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the crates adhere to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- **`zensally-micro` SelfieSeg accuracy:** the squeeze-and-excitation gates now average large planes in blocks of 256 pixels. A single running `f32` sum over up to 16,384 pixels drifted, and the gates amplified it. Across 24 photos, the average matte error against an `f64` reference fell by 40% and the largest fell from 1.4e-4 to 8.9e-5.

### QUEUED BREAKING CHANGES

None.

### Changed

- **`zensally-micro` YuNet resize:** `preprocess_image_yunet_640_nhwc` now computes source positions exactly, keeps flat colors exact and gives the same bits on every SIMD tier. The largest error against an `f64` reference fell from 0.049 to 0.00004 on the 0–255 scale. Detections on WIDER FACE validation are unchanged in number, and boxes move by at most 0.0024 pixels. WASM SIMD128 resizing takes 31–41% less time under Wasmtime on x86-64.

## [0.2.0] - 2026-12-09

Initial crates.io release of **`zensally`** (`0.2.0`) and **`zensally-micro`** (`0.2.0`).

### Added

- **`zensally-micro` (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`, zero `tract-onnx` runtime dependency):**
  - Self-contained pure-Rust NHWC SIMD inference crate bundling the three v0.2 models (`microsalnet_v3ds_w24.onnx.gz`, `yunet_2023mar.onnx.gz`, `selfie_seg.onnx.gz`) with a zero-allocation `ScratchArena` (`F32` and `F16` ping-pong modes) and `archmage` + `magetypes` (`v4x`/`v4`/`v3`/`neon`/`wasm128`/`scalar`) dispatch.
  - **Pure-Rust `W24MicroModel`** (feature `w24`, default): executes `microsalnet_v3ds_w24` in NHWC with high-precision Cody-Waite + degree-7 Taylor `exp_hp`, transposed 2×2 stride-2 decoder convolutions with fused skip concat, 0 warm heap allocations, and `max_abs_diff <= 4.89e-6` vs `tract-onnx`.
  - **Pure-Rust YuNet executor** (`YuNetModel`, `YuNetMicroDetector`, `YuNetConfig`, feature `yunet`, default): executes all 106 nodes in NHWC SIMD with 0 warm heap allocations and `worst_abs <= 1.07e-5` vs `tract-onnx` across all 134,400 prediction-head outputs on real photos.
  - **Pure-Rust SelfieSeg executor** (`SelfieSegModel`, `SelfieSegMicro`, feature `selfie_seg`, default): executes all 136 nodes (including asymmetric TFLite SAME padding, 5×5 depthwise, HardSwish, 2× `half_pixel` bilinear resize, and guided SE decoder blocks) with 0 warm heap allocations and `mean_abs <= 5.28e-7` / `max_abs <= 3.00e-5` vs `tract-onnx`.
  - **Tract-free `CropAnalyzerV2`** (feature `analyzer_v2`, default) and **`MicroCropAnalyzer`**: run the full v0.2 (`stream_prep` → `W24MicroModel` + `SelfieSegMicro` + `YuNetMicroDetector` → `DualIntegralMap` / `CropMetadata`) and fast saliency-only pipelines directly in `zensally-micro` (and re-exported by `zensally-tract`).
  - **Cooperative cancellation, progress & memory budgeting**: `*_with_pulse` methods on `CropAnalyzerV2` and `MicroCropAnalyzer` accept `&dyn how_far::Pulse` with weighted stage reporting; `workspace_bytes()` reports reusable scratch RAM; unified `#[non_exhaustive] MicroError` wrapped in `whereat::At<MicroError>`.
- **`zensally` (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`):**
  - Public `stream_prep` module: fused single-pass strided/streaming NHWC downsample + OKLab chroma dispersion + 3×3 Sobel gradient + horizon continuity.
  - Public `sat_crop` module: `DualIntegralMap::from_crop_inputs`, `solve_crop_sat`, and `solve_crops_sat` ($O(1)$ arbitrary-aspect `Minimal`/`Maximal` crop solver with protected face landmark cores, interior salient-object bisection penalties, subject top-apex decapitation protection, and distant-subject Tile-on-Demand triggering). Optional `serde` support for `AxisMap`, `TargetToSrc`, `FaceLandmarkInput`, `SatCropMode`, and `SatCropConfig`.
  - True `#![cfg_attr(not(feature = "std"), no_std)]` (`no_std + alloc`) compilation across all modules and feature combinations.
  - `#[non_exhaustive]` `ImageRefError`, `MetadataError`, `SubjectKind`, `SatCropConfig`, and `TileConfig`, with `whereat::At` error location tracking on `ImageRef` and `CropMetadata` decoding.
  - On the frozen 741-photo corpus evaluation (8 aspect/mode cells per image, YuNet-landmark oracle), the v0.2 pipeline cut protected face cores in 25 cells vs the v0.1 stack's 379, raised primary-face retention to 92.9% from 85.7%, and improved Maximal-crop saliency concentration to 2.08 from 1.55.
- **Workspace crates & tooling (`publish = false`):**
  - `zensally-tract` (optional `tract-onnx 0.23.10` reference/legacy backend) and `zensally-zentract` (optional `zentract` plugin backend) remain in the workspace as `publish = false`.
  - Detached `tools/sat-crop-bench` (`eval_crop_v2`, `eval_corpus_v2`, `zenbench` suites), native CUDA/WebGPU/ORT reference probes (`docs/NATIVE_ORT.md`, `docs/SALIENCY_RUNTIMES.md`), and public-API snapshots under `docs/public-api/`.
  - `README.md`, generated `README.crates.md`, and zero-noise QA workflows (`codecov.yml`, `codeql.yml`, `scorecard.yml`).

### Changed

- Use native 128-bit (`f32x4` / `i32x4`) SIMD kernels on `NeonToken`, `Wasm128Token`, and `ScalarToken` across `zensally` (`preprocess`, `stream_prep`) and `zensally-micro` (`kernels`, `swiftformer`, `w24`, `yunet`, `selfie_seg`), reserving `f32x8` for `x86_64` (`v3`/`v4`/`v4x`).
- Migrate `zensally` and `zensally-micro` SIMD dispatch and math helpers to `#[attune]`, `magetypes` (`load_rgb_u8_t`, `min_fast`/`max_fast`/`to_i32_fast`, `scalar::{sqrt_f32, sqrt_f64, floor_f32}`), and `magemath` (`Powf` sRGB EOTF, `cbrtf`), using `archmage`/`magetypes` `0.9.33`, `magemath` `0.1.1`, `zenflate` `0.4.1`, `enough` `0.4.5`, `how-far` `0.1.0`, `whereat` `0.1.5`, and `serde` `1.0.230`.
- Workspace MSRV set to Rust `1.91` (`resolver = "3"`); benchmarks migrated to `zenbench`.
- CI covers `ubuntu-latest`, `ubuntu-24.04-arm`, `macos-latest` (ARM64), `windows-latest`, `windows-11-arm`, `i686` via `cross`, `clippy`, `rustfmt`, `MSRV`, and WIDER FACE validation.

### Fixed

- `zensally-tract`: fix MediaPipe BlazeFace `generate_anchors` for merged stride-16 NHWC heads (six anchors per cell before advancing `x`), with unit test.
- `solve_crop_sat`: store both the raw landmark band and padded landmark core in `FaceCellBox`, falling back to the raw band on narrow crops so expendable padding is trimmed rather than slicing eye/mouth features.
- `zensally-micro`: declare the `zensally` dependency directly with `default-features = false` for Rust 1.91 MSRV compatibility, and gate multi-tier permutation counts in `tier_parity_all_operators` to `x86_64`/`aarch64` (fixing `i686`).
- CI: key concurrency groups on `${{ github.ref }}` so consecutive pushes cancel superseded runs, pass `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined` on `i686`, and use `build-mode: none` for Rust CodeQL.
