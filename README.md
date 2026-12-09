# <img src="https://raw.githubusercontent.com/imazen/zensally/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zensally

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zensally/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zensally/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/MSRV-1.91-52525b?style=flat-square)](https://github.com/imazen/zensally/blob/main/Cargo.toml)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zensally-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zensally-light.svg">
    <img alt="Imazen-Supported zensally spec plate" src="https://www.imazen.io/badges/zensally.svg">
  </picture>
</a>

Pure-Rust face detection, neural saliency, person segmentation, and content-aware image cropping — `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, zero C/C++ dependencies, and zero general ONNX runtime required.

- **`zensally`** — runtime- and model-agnostic core: detection/saliency traits, SIMD preprocessing (`preprocess`, `stream_prep`), dual summed-area table crop solver (`sat_crop`), resolution-independent `CropMetadata` (RFC 8949 CBOR + JSON), NMS/decoding, and optional `zenlayout` / `zenpixels` bridges.
- **`zensally-micro`** — self-contained, zero-`tract` SIMD inference runtime with embedded compressed weights for the complete v0.2 smart-crop stack:
  - `W24MicroModel` (MicroSalNet v3ds-w24 general saliency + free `d3` semantic foreground matte)
  - `YuNetMicroDetector` (YuNet 2023mar face + 5-point facial landmarks)
  - `SelfieSegMicro` (MediaPipe Selfie Segmentation person matte)
  - `CropAnalyzerV2` (full v0.2 pipeline: saliency + matte + 5-point face landmarks) and `MicroCropAnalyzer` (fast saliency-only pipeline), both with cooperative cancellation and weighted progress via [`how-far`][how-far] and location-tracked errors via [`whereat`][whereat].

## Quick start (pure Rust, zero `tract`)

```toml
[dependencies]
zensally = "0.2"
zensally-micro = "0.2"
```

```rust
use zensally::{ImageRef, PixelFormat};
use zensally::sat_crop::SatCropMode;
use zensally_micro::{CropAnalyzerV2, MicroCropAnalyzer};

let img = ImageRef::new(&rgb, width, height, PixelFormat::Rgb)?;

// Full v0.2 pipeline: MicroSalNet v3ds-w24 + SelfieSeg + YuNet (+5-pt landmarks)
let mut full = CropAnalyzerV2::new()?;
// Or fast saliency-only path (W24 + free d3 bottleneck matte, no YuNet/SelfieSeg):
let mut fast = MicroCropAnalyzer::new()?;

// Solve many aspect ratios and zoom modes from a single analysis pass:
let crops = full.compute_crops(&img, &[
    ((1, 1),  SatCropMode::Minimal), ((1, 1),  SatCropMode::Maximal),
    ((16, 9), SatCropMode::Minimal), ((16, 9), SatCropMode::Maximal),
    ((9, 16), SatCropMode::Minimal), ((9, 16), SatCropMode::Maximal),
    ((3, 4),  SatCropMode::Minimal), ((3, 4),  SatCropMode::Maximal),
], &[]);

// Or serialize resolution-independent CropMetadata (CBOR / JSON) for ~30–50 µs
// future crop derivation with zero decoding and zero neural inference:
let meta = full.extract_metadata(&img, &[]);
let cbor_bytes = meta.to_cbor();
```

For cooperative cancellation and weighted stage progress, call `compute_crops_with_pulse` / `extract_metadata_with_pulse` with any `&dyn how_far::Pulse` (for example `&how_far::StopOnly::borrowed(&stop)`). Check `workspace_bytes()` to inspect reusable scratch memory upfront.

`SatCropMode::Minimal` keeps the subject visible at the largest crop; `SatCropMode::Maximal` zooms in tight while protecting face eye/mouth landmark cores and subject silhouettes.

## What `zensally` provides

| Module | Contents |
|--------|----------|
| (root) | [`FaceRect`], [`SaliencyMap`], [`AnalysisOutput`], [`ImageRef`], [`ImageRefError`], [`PixelFormat`], and the [`FaceDetector`] / [`SaliencyDetector`] traits |
| [`stream_prep`](https://docs.rs/zensally/latest/zensally/stream_prep/) | Fused single-pass strided NHWC downsample with simultaneous stride-8 classical energy (OKLab chroma dispersion + Sobel luma) and horizon extraction; zero heap inside the pass, `StreamingPrepSink` row-at-a-time variant, `fold_jpeg_dct_ac_energy` |
| [`sat_crop`](https://docs.rs/zensally/latest/zensally/sat_crop/) | Dual summed-area `DualIntegralMap` over fused saliency/matte/face-landmark/energy cues plus O(1)-per-candidate `solve_crop_sat` / `solve_crops_sat` at arbitrary aspect in `Minimal`/`Maximal` modes |
| [`metadata`](https://docs.rs/zensally/latest/zensally/metadata/) | Resolution-independent `CropMetadata` with zero-dependency RFC 8949 CBOR and RFC 8259 JSON serialization |
| [`preprocess`](https://docs.rs/zensally/latest/zensally/preprocess/) | SIMD bilinear resize to NCHW RGB f32 (`Letterbox`/`Stretch`, `CenterScale`/`UnitScale`/`MeanSubtract`) |
| [`nms`](https://docs.rs/zensally/latest/zensally/nms/) | IoU and greedy non-maximum suppression over raw detections |
| [`decode`](https://docs.rs/zensally/latest/zensally/decode/) | Turn raw model output tensors into typed results (`decode_ultraface`, `decode_microsalnet`) |
| [`bridge`](https://docs.rs/zensally/latest/zensally/bridge/) | `From` conversions and `build_smart_crop_input` into [zenlayout]'s solver (feature `zenlayout`) |

### Features

**`zensally`:**

| Feature | Default | Effect |
|---------|:-------:|--------|
| `std` | yes | Standard library support (`--no-default-features` is `no_std + alloc`) |
| `serde` | no | `Serialize` / `Deserialize` on result and metadata types |
| `zenlayout` | no | `bridge` module and `From` impls into `zenlayout::smart_crop` |
| `zenpixels` | no | Zero-copy strided conversions to/from `zenpixels::PixelSlice` |

**`zensally-micro`:**

| Feature | Default | Effect |
|---------|:-------:|--------|
| `std` | yes | Standard library support (`--no-default-features` is `no_std + alloc`) |
| `avx512` | yes | AVX-512 runtime dispatch tiers on `x86_64` |
| `w24` | yes | Embedded MicroSalNet v3ds-w24 + `MicroCropAnalyzer` |
| `yunet` | yes | Embedded YuNet 2023mar face + 5-point landmark detector |
| `selfie_seg` | yes | Embedded MediaPipe Selfie Segmentation person matte |
| `analyzer_v2` | yes | Complete tract-free `CropAnalyzerV2` (`w24 + yunet + selfie_seg`) |

### Bring your own runtime

If you run CUDA, Metal, CoreML, ONNX Runtime, or WebGPU for larger models or high-batch pipelines, use `zensally` directly: preprocess with `preprocess_nchw` or `stream_prep`, run your engine, and feed detections/heatmaps into `DualIntegralMap` or `CropMetadata`.

### Production Supply Chain

Both `zensally` and `zensally-micro` are `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, and depend exclusively on Imazen/Zen crates in their default production dependency graphs:

- **`zensally`:** [`archmage`], [`magetypes`], [`magemath`], [`whereat`] (optional: `serde`, [`zenlayout`], [`zenpixels`], `rgb`).
- **`zensally-micro`:** `zensally`, [`archmage`], [`magetypes`], [`whereat`], [`how-far`], [`zenflate`], [`enough`].

## Optional ONNX Backends (workspace / git)

For legacy v0.1 models (`UltraFaceDetector`, `MicroSalNet` v1, `ContentAnalyzer`), heavier offline references (`U2NetpDetector`), or arbitrary ONNX models:

| Crate | Inference | Notes |
|-------|-----------|-------|
| [`zensally-micro`](https://github.com/imazen/zensally/tree/main/crates/zensally-micro) | Pure-Rust NHWC SIMD (default, published) | Zero `tract`, zero C++, `#![forbid(unsafe_code)]`, `no_std + alloc`, zero warm heap allocs |
| [`zensally-tract`](https://github.com/imazen/zensally/tree/main/crates/zensally-tract) | [tract] (pure-Rust ONNX, workspace/git) | Adds `UltraFaceDetector`, `BlazeFaceDetector`, `MediaPipeBlazeFaceDetector`, `MicroSalNet` v1, `U2NetpDetector`; re-exports `zensally_micro::{CropAnalyzerV2, MicroCropAnalyzer}` |
| [`zensally-zentract`](https://github.com/imazen/zensally/tree/main/crates/zensally-zentract) | `zentract` dynamic plugin (workspace/git) | Loads ONNX through `libzentract_abi` without compiling `tract` |

<!-- crates.io:skip-start -->
## Evaluation

The `zensally-tract` crate and `tools/` directory ship evaluation and benchmark harnesses. Run them from a clone:

```sh
git clone https://github.com/imazen/zensally && cd zensally

# Parity vs tract-onnx (W24, YuNet 134,400 head outputs, SelfieSeg 65,536 matte pixels):
cargo test --release -p zensally-micro

# WIDER FACE recall validation:
bash scripts/download_wider_face.sh
cargo run --release -p zensally-tract --example wider_validate
```

See [docs/SALIENCY_RUNTIMES.md](https://github.com/imazen/zensally/blob/main/docs/SALIENCY_RUNTIMES.md), [docs/NATIVE_ORT.md](https://github.com/imazen/zensally/blob/main/docs/NATIVE_ORT.md), and [benchmarks/](https://github.com/imazen/zensally/tree/main/benchmarks) for recorded evaluations and hardware measurements. New comparative benchmarks should follow the [zen benchmarking conventions](https://github.com/imazen/zenbench) (no `-C target-cpu=native`, reproducible from the committed command).
<!-- crates.io:skip-end -->

## License & Support
**Imazen-Supported:** Tier 2 — Active Development · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zensally/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zensally/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

SPDX: `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. The embedded model weights originate from third-party projects (YuNet: OpenCV Zoo MIT; Selfie Segmentation: MediaPipe Apache-2.0; MicroSalNet v3ds-w24: trained for zensally) and carry their own upstream terms; review them before redistribution.

[tract]: https://github.com/sonos/tract
[`FaceRect`]: https://docs.rs/zensally/latest/zensally/struct.FaceRect.html
[`SaliencyMap`]: https://docs.rs/zensally/latest/zensally/struct.SaliencyMap.html
[`AnalysisOutput`]: https://docs.rs/zensally/latest/zensally/struct.AnalysisOutput.html
[`ImageRef`]: https://docs.rs/zensally/latest/zensally/struct.ImageRef.html
[`ImageRefError`]: https://docs.rs/zensally/latest/zensally/enum.ImageRefError.html
[`PixelFormat`]: https://docs.rs/zensally/latest/zensally/enum.PixelFormat.html
[`FaceDetector`]: https://docs.rs/zensally/latest/zensally/trait.FaceDetector.html
[`SaliencyDetector`]: https://docs.rs/zensally/latest/zensally/trait.SaliencyDetector.html

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · **zensally** · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
