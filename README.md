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

zensally is face detection and neural saliency for content-aware image cropping — find the faces and the parts of an image people actually look at, then crop to any aspect ratio without cutting off the subject. The `zensally` crate is the shared, pure-Rust core: the result types, the detector traits, model preprocessing, non-maximum suppression, output decoding, and a bridge into [zenlayout]'s smart-crop solver. Ready-to-run detectors with embedded ONNX models live in sibling backend crates that plug into those traits. Pure Rust, `#![forbid(unsafe_code)]`.

The default detector path runs entirely in Rust via [tract] — no ONNX Runtime, no C dependency, models small enough to embed in the binary.

The separate [native reduced ORT experiment](docs/NATIVE_ORT.md) tests embedded-model,
single-executable deployment without changing the Rust backend.

## Quick start

The full smart-crop flow: detect faces and saliency, then compute crops for several aspect ratios from one analysis.

```toml
[dependencies]
zensally = { version = "0.2", features = ["zenlayout"] }   # core toolkit + smart-crop bridge
# Batteries-included detectors with embedded models (workspace crate; consumed via git):
zensally-tract = { git = "https://github.com/imazen/zensally", features = ["analyzer"] }
zenlayout = { version = "0.2", features = ["smart-crop"] }  # crop geometry solver
```

```rust
use zensally::{ImageRef, PixelFormat};
use zensally_tract::ContentAnalyzer;          // UltraFace (faces) + MicroSalNet (saliency)

let mut analyzer = ContentAnalyzer::new()?;   // loads the embedded ONNX models
let img = ImageRef::new(&rgba, width, height, PixelFormat::Rgba)?;
let analysis = analyzer.analyze(&img);        // faces (percentage coords) + saliency heatmap
println!("found {} face(s)", analysis.faces.len());
```

```rust
use zensally::bridge::build_smart_crop_input;
use zenlayout::smart_crop::{AspectRatio, CropMode};

// Fold faces + saliency (and any manual focus regions) into one crop input:
let input = build_smart_crop_input(analysis, &[]);

// One crop per requested aspect ratio — Vec<Option<Rect>>:
let crops = input.compute_crops(width, height, &[
    (AspectRatio { w: 1,  h: 1  }, CropMode::Minimal),
    (AspectRatio { w: 16, h: 9  }, CropMode::Minimal),
    (AspectRatio { w: 9,  h: 16 }, CropMode::Minimal),
]);
```

Coordinates returned in [`FaceRect`](https://docs.rs/zensally/latest/zensally/struct.FaceRect.html) are percentages (0–100) of image dimensions, so they survive a later resize. `CropMode::Minimal` keeps the subject visible at the largest crop; `CropMode::Maximal` zooms in tight.

**v0.2 pipeline** — `MicroCropAnalyzer` (re-exported in `zensally-tract` under
`features = ["microsalnet"]`, or directly from `zensally-micro` with zero
`tract-onnx` dependency) runs `stream_prep` + the SIMD `W24MicroModel` (`~5.3 ms`
total for all 8 crops), while `CropAnalyzerV2` (`features = ["analyzer_v2"]`)
adds YuNet (+5-point landmarks) and SelfieSeg:

```rust
use zensally_tract::{CropAnalyzerV2, MicroCropAnalyzer};
use zensally::sat_crop::SatCropMode;

let mut fast = MicroCropAnalyzer::new()?;       // ~5.3 ms total, no tract-onnx inference
let mut full = CropAnalyzerV2::new()?;          // adds YuNet (+5kps) + SelfieSeg
let img = ImageRef::new(&rgb, width, height, PixelFormat::Rgb)?;

// 8 crops from a single detection+prep pass:
let crops = fast.compute_crops(&img, &[
    ((1, 1),  SatCropMode::Minimal), ((1, 1),  SatCropMode::Maximal),
    ((16, 9), SatCropMode::Minimal), ((16, 9), SatCropMode::Maximal),
    ((9, 16), SatCropMode::Minimal), ((9, 16), SatCropMode::Maximal),
    ((3, 4),  SatCropMode::Minimal), ((3, 4),  SatCropMode::Maximal),
], &[]);
```

## What `zensally` provides

The published `zensally` crate is codec-, runtime-, and model-agnostic. It owns everything around the neural network except the network itself:

| Module | Contents |
|--------|----------|
| (root) | [`FaceRect`], [`SaliencyMap`], [`AnalysisOutput`], [`ImageRef`], [`PixelFormat`], and the [`FaceDetector`] / [`SaliencyDetector`] traits |
| [`preprocess`](https://docs.rs/zensally/latest/zensally/preprocess/) | Bilinear resize to NCHW RGB f32 with `Letterbox`/`Stretch` modes and `CenterScale`/`UnitScale`/`MeanSubtract` normalization; returns `LetterboxInfo` for coordinate reversal |
| [`nms`](https://docs.rs/zensally/latest/zensally/nms/) | IoU and greedy non-maximum suppression over raw detections |
| [`decode`](https://docs.rs/zensally/latest/zensally/decode/) | Turn raw model output tensors into typed results (`decode_ultraface`, `decode_microsalnet`) |
| [`bridge`](https://docs.rs/zensally/latest/zensally/bridge/) | `From` conversions and `build_smart_crop_input` into [zenlayout]'s solver (feature `zenlayout`) |
| [`stream_prep`](https://docs.rs/zensally/latest/zensally/stream_prep/) | Fused single-pass strided NHWC downsample with simultaneous stride-8 classical energy (OKLab chroma dispersion + Sobel luma) and horizon extraction; zero heap inside the pass, `StreamingPrepSink` row-at-a-time variant, `fold_jpeg_dct_ac_energy` |
| [`sat_crop`](https://docs.rs/zensally/latest/zensally/sat_crop/) | Dual summed-area `DualIntegralMap` over fused saliency/matte/face-landmark/energy cues plus O(1)-per-candidate `solve_crop_sat` / `solve_crops_sat` at arbitrary aspect in `Minimal`/`Maximal` modes — exact source-pixel `CropRect`s that dodge face-core and silhouette cuts |

Serializable records — [`DetectionSummary`], [`SmartCropResult`], [`WhitespaceCropResult`], [`FocusRegion`], [`CropRect`] — derive `serde` traits under the `serde` feature, handy for logs, UI overlays, and debugging.

### Features

| Feature | Default | Effect |
|---------|:-------:|--------|
| `std` | yes | Standard library support |
| `serde` | no | `Serialize` / `Deserialize` on the result types |
| `zenlayout` | no | The `bridge` module and `From` impls into `zenlayout::smart_crop` |

### Bring your own runtime

If you already run ONNX (or any other inference engine), use the core directly: preprocess into the model's input tensor, run your network, decode the outputs. No backend crate required.

```rust
use zensally::{ImageRef, PixelFormat};
use zensally::preprocess::{preprocess_nchw, ResizeMode, Normalization};
use zensally::decode::decode_ultraface;

// 1. Build the model's NCHW RGB f32 input (UltraFace RFB-320 is 320x240):
let mut input = vec![0.0f32; 3 * 320 * 240];
let lb = preprocess_nchw(
    &rgba, width, height, PixelFormat::Rgba,
    320, 240, ResizeMode::Letterbox, Normalization::CenterScale,
    &mut input,
);

// 2. Run `input` through your ONNX runtime → `scores`, `boxes` output slices.

// 3. Decode to FaceRects (letterbox reversed, NMS applied):
let faces = decode_ultraface(
    &scores, &boxes, 320.0, 240.0, &lb,
    width as f32, height as f32,
    0.7,   // score threshold
    0.3,   // NMS IoU threshold
);
```

Or implement [`FaceDetector`] / [`SaliencyDetector`] over your engine and feed the results straight into the `bridge`.

## Backends

Two crates implement the traits with embedded models so you don't have to wire up inference yourself:

| Crate | Inference | Notes |
|-------|-----------|-------|
| [`zensally-tract`](https://github.com/imazen/zensally/tree/main/crates/zensally-tract) | [tract] (pure-Rust ONNX, compiled in) | Models embedded as gzip'd bytes; no C dependency; `#![forbid(unsafe_code)]` |
| [`zensally-zentract`](https://github.com/imazen/zensally/tree/main/crates/zensally-zentract) | [zentract] plugin (loaded at runtime) | Skips compiling tract; loads ONNX through `libzentract_abi` instead |

`zensally-tract` uses published runtime dependencies (tract-onnx 0.23.10 and
zenflate 0.4.1). The backend itself is consumed from this repository until
released. `zensally-zentract` still uses a pinned git dependency for its plugin API.

### Detectors (`zensally-tract` feature flags)

| Detector | Feature | Task |
|----------|---------|------|
| [`UltraFaceDetector`](https://github.com/imazen/zensally/blob/main/crates/zensally-tract/src/ultraface.rs) | `ultraface` *(default)* | Faces — UltraFace RFB-320, ~1 MB model, the recommended general-purpose detector |
| [`MicroSalNet`](https://github.com/imazen/zensally/blob/main/crates/zensally-tract/src/microsalnet.rs) | `microsalnet` | Saliency — compact MobileNetV3-style encoder/decoder |
| [`ContentAnalyzer`](https://github.com/imazen/zensally/blob/main/crates/zensally-tract/src/analyzer.rs) | `analyzer` | Faces + saliency in one pass (UltraFace + MicroSalNet) |
| `BlazeFaceDetector` | `blazeface320` | Faces — BlazeFace-320 (heavier RetinaFace-style) |
| `MediaPipeBlazeFaceDetector` | `mediapipe` | Faces — MediaPipe BlazeFace |
| `YuNetDetector` | `yunet` | Faces — YuNet (anchor-free); `detect_with_landmarks` also returns the 5-point landmarks |
| `MicroSalNetV3` | `microsalnet` | Saliency — distilled v3ds-w24 model backed by `zensally_micro::W24MicroModel` |
| `MicroCropAnalyzer` | `microsalnet` | Fast v0.2 pipeline (`~5.3 ms`, zero `tract-onnx` inference) — `stream_prep` + `W24MicroModel` (`saliency` + `d3` matte) → `DualIntegralMap` → `compute_crop`/`compute_crops` |
| `CropAnalyzerV2` | `analyzer_v2` | Full v0.2 pipeline — YuNet+kps + `W24MicroModel` + SelfieSeg → `DualIntegralMap` → `compute_crop`/`compute_crops` |
| `U2NetpDetector` | `u2netp` | Saliency — U²-Netp |
| `SelfieSeg` | `selfie_seg` | Person segmentation matte |

`zensally-zentract` exposes the same `UltraFaceDetector` / `MicroSalNet` / `ContentAnalyzer` surface through the `ultraface`, `microsalnet`, and `analyzer` features.

`MicroSalNet::new()` loads the original v1 model; `MicroSalNetV3::new()`
loads the v3ds-w24 model selected by the v0.2 pipeline. See the
[saliency and runtime assessment](https://github.com/imazen/zensally/blob/main/docs/SALIENCY_RUNTIMES.md)
for the recorded quality results, model sizes and dependency costs.

<!-- crates.io:skip-start -->
## Evaluation

The `zensally-tract` crate ships evaluation and benchmark examples. They depend on test corpora and are not part of the published package; run them from a clone:

```sh
git clone https://github.com/imazen/zensally && cd zensally

# WIDER FACE recall validation (downloads the dataset; also a CI job on main):
bash scripts/download_wider_face.sh
cargo run --release -p zensally-tract --example wider_validate

# Crop / saliency evaluation harnesses:
cargo run --release -p zensally-tract --features analyzer  --example eval_crop
cargo run --release -p zensally-tract --features microsalnet --example eval_microsalnet
```

No benchmark numbers are quoted here — measure on your own hardware and corpus. New comparative benchmarks should follow the [zen benchmarking conventions](https://github.com/imazen/zenbench) (no `-C target-cpu=native`, reproducible from the committed command).
<!-- crates.io:skip-end -->

## License & Support
**Imazen-Supported:** Tier 2 — Active Development · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

Dual-licensed under a [commercial permissive license](https://github.com/imazen/zensally/blob/main/LICENSE-COMMERCIAL) or [AGPL-3.0](https://github.com/imazen/zensally/blob/main/LICENSE-AGPL3):

- **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL-3.0:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

Dual-licensed, your choice of either:

- **[AGPL-3.0-only](https://github.com/imazen/zensally/blob/main/LICENSE-AGPL3)** — for open-source use, or
- **[Imazen Commercial License](https://github.com/imazen/zensally/blob/main/LICENSE-COMMERCIAL)** — for use in closed-source or proprietary products.

SPDX: `AGPL-3.0-only OR LicenseRef-Imazen-Commercial`. The embedded model weights originate from third-party projects and carry their own upstream terms; review them before redistribution.

[tract]: https://github.com/sonos/tract
[`FaceRect`]: https://docs.rs/zensally/latest/zensally/struct.FaceRect.html
[`SaliencyMap`]: https://docs.rs/zensally/latest/zensally/struct.SaliencyMap.html
[`AnalysisOutput`]: https://docs.rs/zensally/latest/zensally/struct.AnalysisOutput.html
[`ImageRef`]: https://docs.rs/zensally/latest/zensally/struct.ImageRef.html
[`PixelFormat`]: https://docs.rs/zensally/latest/zensally/enum.PixelFormat.html
[`FaceDetector`]: https://docs.rs/zensally/latest/zensally/trait.FaceDetector.html
[`SaliencyDetector`]: https://docs.rs/zensally/latest/zensally/trait.SaliencyDetector.html
[`DetectionSummary`]: https://docs.rs/zensally/latest/zensally/struct.DetectionSummary.html
[`SmartCropResult`]: https://docs.rs/zensally/latest/zensally/struct.SmartCropResult.html
[`WhitespaceCropResult`]: https://docs.rs/zensally/latest/zensally/struct.WhitespaceCropResult.html
[`FocusRegion`]: https://docs.rs/zensally/latest/zensally/struct.FocusRegion.html
[`CropRect`]: https://docs.rs/zensally/latest/zensally/struct.CropRect.html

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
