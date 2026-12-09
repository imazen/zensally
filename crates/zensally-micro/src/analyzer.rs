//! Complete tract-free v0.2 crop analyzer ([`CropAnalyzerV2`]).
//!
//! Combines [`W24MicroModel`] (general saliency), [`SelfieSegMicro`] (person
//! segmentation matte), and [`YuNetMicroDetector`] (faces + 5-point landmarks)
//! over fused [`zensally::stream_prep`] and [`zensally::sat_crop`] in pure
//! safe Rust (`#![no_std]`, `#![forbid(unsafe_code)]`, zero `tract-onnx`).

use alloc::vec;
use alloc::vec::Vec;
use how_far::{PhaseSpec, Pulse, Stages, Total, prelude::*};
use whereat::{At, at};
use zensally::preprocess::{Normalization, ResizeMode};
use zensally::sat_crop::{
    CropInputSources, DualIntegralMap, SatCropConfig, SatCropMode, TargetToSrc, solve_crop_sat,
    solve_crops_sat,
};
use zensally::stream_prep::{self, PrepOutputs};
use zensally::{CropMetadata, CropRect, FocusRegion, ImageRef, SaliencyMap};

use crate::error::MicroError;
use crate::prep256::downsample_512x384_to_256x256_nhwc;
use crate::selfie_seg::{SELFIE_SEG_SIZE, SelfieSegMicro};
use crate::w24::{W24MicroModel, W24Workspace};
use crate::yunet::{YuNetConfig, YuNetMicroDetector};

const TARGET_W: usize = 512;
const TARGET_H: usize = 384;
const GRID_W: usize = TARGET_W / 8;
const GRID_H: usize = TARGET_H / 8;

/// Complete pure-Rust, tract-free v0.2 crop analyzer.
///
/// Runs fused `stream_prep` (`512×384` NHWC + classical energy + horizon),
/// `W24MicroModel` (`128×128` saliency), `SelfieSegMicro` (`256×256` person
/// matte, reusing the downsampled `256×256` NHWC buffer), and
/// `YuNetMicroDetector` (faces + 5-point landmarks), fusing all cues into a
/// reusable [`DualIntegralMap`] or serializable [`CropMetadata`].
///
/// Use [`Self::compute_crops`] / [`Self::extract_metadata`] for one-shot calls,
/// or the `*_with_pulse` variants for cooperative cancellation and weighted
/// progress via [`how_far::Pulse`].
pub struct CropAnalyzerV2 {
    face_det: YuNetMicroDetector,
    sal_model: W24MicroModel,
    sal_ws: W24Workspace,
    seg_det: SelfieSegMicro,
    nhwc: Vec<f32>,
    nhwc_256: Vec<f32>,
    sal_out: SaliencyMap,
    matte_out: SaliencyMap,
    classical: Vec<f32>,
    horizon: Vec<f32>,
    scratch: Vec<f32>,
    prep_cfg: zensally::preprocess::PreprocessConfig,
}

impl CropAnalyzerV2 {
    /// Load the embedded YuNet, MicroSalNet v3ds-w24, and SelfieSeg models and
    /// pre-allocate all reusable preprocessing and inference workspaces.
    pub fn new() -> Result<Self, At<MicroError>> {
        Self::with_face_config(YuNetConfig::default())
    }

    /// Load all three embedded models with a custom [`YuNetConfig`].
    pub fn with_face_config(face_config: YuNetConfig) -> Result<Self, At<MicroError>> {
        let face_det = YuNetMicroDetector::with_config(face_config)?;
        let sal_model = W24MicroModel::new()?;
        let seg_det = SelfieSegMicro::new()?;
        Ok(Self {
            face_det,
            sal_model,
            sal_ws: W24Workspace::new(),
            seg_det,
            nhwc: vec![0.0; 3 * TARGET_W * TARGET_H],
            nhwc_256: vec![0.0; 3 * 256 * 256],
            sal_out: SaliencyMap {
                data: vec![0.0; 128 * 128],
                width: 128,
                height: 128,
            },
            matte_out: SaliencyMap {
                data: vec![0.0; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE],
                width: SELFIE_SEG_SIZE as u32,
                height: SELFIE_SEG_SIZE as u32,
            },
            classical: vec![0.0; GRID_W * GRID_H],
            horizon: vec![0.0; GRID_H],
            scratch: vec![0.0; stream_prep::prep_scratch_len(TARGET_W, GRID_W, GRID_H)],
            prep_cfg: zensally::preprocess::PreprocessConfig {
                target_w: TARGET_W,
                target_h: TARGET_H,
                mode: ResizeMode::Stretch,
                norm: Normalization::UnitScale,
            },
        })
    }

    /// Reusable scratch and feature-map buffer footprint in bytes (excluding
    /// packed model weights). Useful for memory budgeting.
    #[must_use]
    pub fn workspace_bytes(&self) -> usize {
        self.sal_ws.byte_footprint()
            + self.seg_det.workspace_bytes()
            + self.face_det.workspace_bytes()
            + (self.nhwc.len()
                + self.nhwc_256.len()
                + self.sal_out.data.len()
                + self.matte_out.data.len()
                + self.classical.len()
                + self.horizon.len()
                + self.scratch.len())
                * 4
    }

    /// Update the YuNet face-detector configuration without reloading weights.
    pub fn set_face_config(&mut self, config: YuNetConfig) {
        self.face_det.set_config(config);
    }

    fn run_pipeline_with_pulse(
        &mut self,
        image: &ImageRef<'_>,
        pulse: &dyn Pulse,
    ) -> Result<Vec<zensally::sat_crop::FaceLandmarkInput>, At<MicroError>> {
        let (mut stages, [prep_key, sal_key, seg_key, face_key]) = Stages::define(
            pulse,
            [
                PhaseSpec::new("stream_prep", 1, Total::Exact(1)),
                PhaseSpec::new("saliency_w24", 3, Total::Exact(1)),
                PhaseSpec::new("selfie_seg", 2, Total::Exact(1)),
                PhaseSpec::new("yunet_faces", 4, Total::Exact(1)),
            ],
        );

        let prep_phase = stages.begin(prep_key);
        let prep_res: Result<(), how_far::StopReason> = (|| {
            prep_phase.check()?;
            let mut outputs = PrepOutputs {
                output_nhwc: &mut self.nhwc,
                classical_energy: &mut self.classical,
                horizon_profile: &mut self.horizon,
                scratch: &mut self.scratch,
            };
            stream_prep::preprocess_nhwc_strided(
                image.pixels,
                image.width,
                image.height,
                image.stride,
                image.format,
                &self.prep_cfg,
                &mut outputs,
            );
            downsample_512x384_to_256x256_nhwc(&self.nhwc, &mut self.nhwc_256);
            prep_phase.step(1)?;
            Ok(())
        })();
        prep_res
            .finish_phase(prep_phase)
            .map_err(|r| at!(MicroError::from(r)))?;

        let sal_phase = stages.begin(sal_key);
        let sal_res: Result<(), how_far::StopReason> = (|| {
            sal_phase.check()?;
            self.sal_model
                .forward_nhwc(&self.nhwc_256, &mut self.sal_ws, &mut self.sal_out.data);
            sal_phase.step(1)?;
            Ok(())
        })();
        sal_res
            .finish_phase(sal_phase)
            .map_err(|r| at!(MicroError::from(r)))?;

        let seg_phase = stages.begin(seg_key);
        let seg_res: Result<(), how_far::StopReason> = (|| {
            seg_phase.check()?;
            self.seg_det
                .forward_from_nhwc_256_into(&self.nhwc_256, &mut self.matte_out.data);
            seg_phase.step(1)?;
            Ok(())
        })();
        seg_res
            .finish_phase(seg_phase)
            .map_err(|r| at!(MicroError::from(r)))?;

        let face_phase = stages.begin(face_key);
        let face_res: Result<Vec<zensally::sat_crop::FaceLandmarkInput>, how_far::StopReason> =
            (|| {
                face_phase.check()?;
                let faces = self.face_det.detect_with_landmarks(image);
                face_phase.step(1)?;
                Ok(faces)
            })();
        let faces = face_res
            .finish_phase(face_phase)
            .map_err(|r| at!(MicroError::from(r)))?;

        stages
            .complete(Ok::<_, how_far::StopReason>(faces))
            .map_err(|r| at!(MicroError::from(r)))
    }

    /// Run detection and fused preprocessing with cooperative cancellation and
    /// progress reporting, building a reusable [`DualIntegralMap`].
    pub fn build_integral_map_with_pulse(
        &mut self,
        image: &ImageRef<'_>,
        manual_focus: &[FocusRegion],
        pulse: &dyn Pulse,
    ) -> Result<(DualIntegralMap, TargetToSrc), At<MicroError>> {
        let faces = self.run_pipeline_with_pulse(image, pulse)?;
        let to_src =
            TargetToSrc::stretch(image.width, image.height, TARGET_W as u32, TARGET_H as u32);
        let sources = CropInputSources {
            saliency: Some(&self.sal_out),
            matte: Some(&self.matte_out),
            faces: &faces,
            manual_focus,
            classical_energy: Some(&self.classical),
            horizon_profile: Some(&self.horizon),
        };
        Ok((
            DualIntegralMap::from_crop_inputs(&sources, GRID_W, GRID_H, &to_src, 0.25),
            to_src,
        ))
    }

    /// Run detection and fused preprocessing, building a reusable
    /// [`DualIntegralMap`] and its grid-to-source mapping.
    pub fn build_integral_map(
        &mut self,
        image: &ImageRef<'_>,
        manual_focus: &[FocusRegion],
    ) -> (DualIntegralMap, TargetToSrc) {
        self.build_integral_map_with_pulse(image, manual_focus, &how_far::NoPulse)
            .expect("NoPulse never cancels")
    }

    /// Run detection and preprocessing with cooperative cancellation and return
    /// resolution-independent [`CropMetadata`] for later crop derivation.
    pub fn extract_metadata_with_pulse(
        &mut self,
        image: &ImageRef<'_>,
        manual_focus: &[FocusRegion],
        pulse: &dyn Pulse,
    ) -> Result<CropMetadata, At<MicroError>> {
        let faces = self.run_pipeline_with_pulse(image, pulse)?;
        let to_src =
            TargetToSrc::stretch(image.width, image.height, TARGET_W as u32, TARGET_H as u32);
        let sources = CropInputSources {
            saliency: Some(&self.sal_out),
            matte: Some(&self.matte_out),
            faces: &faces,
            manual_focus,
            classical_energy: Some(&self.classical),
            horizon_profile: Some(&self.horizon),
        };
        Ok(CropMetadata::from_crop_inputs(
            &sources,
            GRID_W,
            GRID_H,
            &to_src,
            0.25,
            Some("zensally-micro/0.2.0"),
        ))
    }

    /// Run detection and preprocessing once, returning serializable
    /// [`CropMetadata`] (CBOR or JSON) for ~30–50 µs future crop derivation.
    pub fn extract_metadata(
        &mut self,
        image: &ImageRef<'_>,
        manual_focus: &[FocusRegion],
    ) -> CropMetadata {
        self.extract_metadata_with_pulse(image, manual_focus, &how_far::NoPulse)
            .expect("NoPulse never cancels")
    }

    /// Analyze the image with cooperative cancellation and solve one
    /// `(aspect, mode)` crop.
    pub fn compute_crop_with_pulse(
        &mut self,
        image: &ImageRef<'_>,
        target_aspect: (u32, u32),
        mode: SatCropMode,
        manual_focus: &[FocusRegion],
        pulse: &dyn Pulse,
    ) -> Result<Option<CropRect>, At<MicroError>> {
        let (map, to_src) = self.build_integral_map_with_pulse(image, manual_focus, pulse)?;
        Ok(solve_crop_sat(
            &map,
            &to_src,
            target_aspect,
            mode,
            &SatCropConfig::default(),
        ))
    }

    /// Analyze the image and solve one `(aspect, mode)` crop.
    pub fn compute_crop(
        &mut self,
        image: &ImageRef<'_>,
        target_aspect: (u32, u32),
        mode: SatCropMode,
        manual_focus: &[FocusRegion],
    ) -> Option<CropRect> {
        let (map, to_src) = self.build_integral_map(image, manual_focus);
        solve_crop_sat(
            &map,
            &to_src,
            target_aspect,
            mode,
            &SatCropConfig::default(),
        )
    }

    /// Analyze the image once with cooperative cancellation, then solve every
    /// `(aspect, mode)` request against the shared integral map.
    pub fn compute_crops_with_pulse(
        &mut self,
        image: &ImageRef<'_>,
        requests: &[((u32, u32), SatCropMode)],
        manual_focus: &[FocusRegion],
        pulse: &dyn Pulse,
    ) -> Result<Vec<Option<CropRect>>, At<MicroError>> {
        let (map, to_src) = self.build_integral_map_with_pulse(image, manual_focus, pulse)?;
        Ok(solve_crops_sat(
            &map,
            &to_src,
            requests,
            &SatCropConfig::default(),
        ))
    }

    /// Analyze the image once, then solve every `(aspect, mode)` request
    /// against the shared integral map. Results land in request order.
    pub fn compute_crops(
        &mut self,
        image: &ImageRef<'_>,
        requests: &[((u32, u32), SatCropMode)],
        manual_focus: &[FocusRegion],
    ) -> Vec<Option<CropRect>> {
        let (map, to_src) = self.build_integral_map(image, manual_focus);
        solve_crops_sat(&map, &to_src, requests, &SatCropConfig::default())
    }
}
