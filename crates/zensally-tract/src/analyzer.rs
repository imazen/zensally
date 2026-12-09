#![forbid(unsafe_code)]

//! High-level content analyzers.
//!
//! [`ContentAnalyzer`] (v0.1): UltraFace + MicroSalNet (via `tract-onnx`),
//! feeding `zenlayout::smart_crop::SmartCropInput` via `zensally::bridge`.
//!
//! [`CropAnalyzerV2`] (v0.2, re-exported from `zensally-micro`):
//! YuNet + 5-point landmarks, MicroSalNet v3ds-w24, and SelfieSeg fused by
//! `zensally::stream_prep` + `zensally::sat_crop` into a reusable
//! `DualIntegralMap` — running 100% in pure Rust via `zensally-micro` with
//! zero `tract-onnx` inference.
//!
//! [`MicroCropAnalyzer`] (v0.2 fast path, re-exported from `zensally-micro`):
//! `stream_prep` + `W24MicroModel` (`saliency` + `d3` semantic foreground
//! matte) + `DualIntegralMap` + `solve_crop_sat` with zero `tract-onnx`
//! inference.

#[cfg(all(feature = "yunet", feature = "microsalnet", feature = "selfie_seg"))]
pub use zensally_micro::CropAnalyzerV2;
pub use zensally_micro::MicroCropAnalyzer;

#[cfg(feature = "ultraface")]
use zensally::{AnalysisOutput, FaceDetector, ImageRef, SaliencyDetector};

#[cfg(feature = "ultraface")]
use crate::microsalnet::MicroSalNet;
#[cfg(feature = "ultraface")]
use crate::ultraface::UltraFaceDetector;

/// High-level content analyzer — UltraFace + MicroSalNet.
///
/// Runs face detection and saliency in sequence (~28ms total).
/// Use [`AnalysisOutput`] with `zensally::bridge::build_smart_crop_input()`
/// for content-aware cropping at multiple aspect ratios.
#[cfg(feature = "ultraface")]
pub struct ContentAnalyzer {
    face_det: UltraFaceDetector,
    sal_det: MicroSalNet,
}

#[cfg(feature = "ultraface")]
impl ContentAnalyzer {
    /// Create a new analyzer, loading both UltraFace and MicroSalNet models.
    pub fn new() -> Result<Self, anyhow::Error> {
        let face_det = UltraFaceDetector::new()?;
        let sal_det = MicroSalNet::new()?;
        Ok(Self { face_det, sal_det })
    }

    /// Run face detection + saliency on one image. ~28ms.
    pub fn analyze(&mut self, image: &ImageRef<'_>) -> AnalysisOutput {
        let faces = self.face_det.detect(image);
        let saliency = Some(self.sal_det.saliency_map(image));
        AnalysisOutput { faces, saliency }
    }
}
