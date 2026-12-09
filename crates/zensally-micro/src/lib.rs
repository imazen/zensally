//! `zensally-micro` — pure-Rust SIMD micro-neural-network inference for `zensally`.
//!
//! Zero `tract-onnx`, zero C/C++ dependencies, `#![forbid(unsafe_code)]`,
//! `#![no_std] + alloc` (`std` is a default feature), and zero heap allocations
//! per warm forward pass:
//!
//! - [`W24MicroModel`] & [`MicroCropAnalyzer`] (feature `w24`): MicroSalNet v3ds-w24
//!   general saliency + `d3` semantic foreground matte (~3.3 ms AVX2, ~5.3 ms e2e).
//! - [`YuNetModel`] & [`YuNetMicroDetector`] (feature `yunet`): YuNet 2023mar
//!   face + 5-point facial landmark detector.
//! - [`SelfieSegModel`] & [`SelfieSegMicro`] (feature `selfie_seg`): MediaPipe
//!   Selfie Segmentation person matte.
//! - [`CropAnalyzerV2`] (feature `analyzer_v2`, default): complete tract-free v0.2
//!   pipeline combining fused `stream_prep`, `W24MicroModel`, `SelfieSegMicro`,
//!   `YuNetMicroDetector`, and `DualIntegralMap` crop solving, with cooperative
//!   cancellation and progress via [`how_far::Pulse`].

#![no_std]
#![forbid(unsafe_code)]
// Kernel signatures take shape as scalars on purpose (constants visible at the
// call site); indexed loops over fixed arrays are the pattern LLVM vectorises.
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

whereat::define_at_crate_info!();

#[cfg(all(feature = "w24", feature = "yunet", feature = "selfie_seg"))]
pub mod analyzer;
pub mod arena;
pub mod error;
pub mod kernels;
#[cfg(any(feature = "yunet", feature = "selfie_seg"))]
mod onnx_lite;
#[cfg(any(feature = "w24", feature = "selfie_seg"))]
mod prep256;
#[cfg(feature = "selfie_seg")]
pub mod selfie_seg;
#[doc(hidden)]
pub mod swiftformer;
#[cfg(feature = "w24")]
pub mod w24;
#[cfg(feature = "w24")]
#[rustfmt::skip]
pub mod w24_plan;
#[cfg(feature = "yunet")]
pub mod yunet;

#[cfg(all(feature = "w24", feature = "yunet", feature = "selfie_seg"))]
pub use analyzer::CropAnalyzerV2;
pub use arena::{BufId, ScratchArena, StorageMode};
pub use error::MicroError;
pub use how_far::Pulse;
pub use kernels::{
    Activation, FpnDemoWeights, Peak, bilinear_upsample2x_add_nhwc, centernet_peaks_3x3,
    conv_transpose2x2_s2_cat_nhwc, conv_transpose2x2_s2_nhwc, conv1x1_head_sigmoid_nhwc,
    conv3x3_s2_nhwc, depthwise_conv3x3_nhwc, fpn_demo_forward, pack_depthwise_w,
    pack_depthwise5x5_w, pack_pointwise_w, pack_stem_w, pack_tconv_w, pointwise_conv1x1_nhwc,
    pointwise_conv1x1_residual_nhwc, se_gate_nhwc,
};
#[cfg(any(feature = "w24", feature = "selfie_seg"))]
pub use prep256::{downsample_512x384_to_256x256_nhwc, preprocess_image_256x256_nhwc};
#[cfg(feature = "selfie_seg")]
pub use selfie_seg::{
    SELFIE_SEG_SIZE, SelfieSegError, SelfieSegMicro, SelfieSegModel, SelfieSegWorkspace,
};
#[cfg(feature = "w24")]
pub use w24::{
    MicroCropAnalyzer, W24CropFeatures, W24Error, W24MicroModel, W24Stride8Features, W24Workspace,
};
pub use whereat::At;
#[cfg(feature = "yunet")]
pub use yunet::{
    YUNET_INPUT_SIZE, YuNetConfig, YuNetError, YuNetMicroDetector, YuNetModel, YuNetRawOutputs,
    YuNetWorkspace, preprocess_image_yunet_640_nhwc,
};
