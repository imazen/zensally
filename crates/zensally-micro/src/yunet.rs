//! Fixed-graph NHWC SIMD executor for YuNet (`yunet_2023mar.onnx.gz`).
//!
//! Runs the complete 106-node YuNet face + 5-point landmark detector in pure
//! safe Rust (`#![no_std]`, `#![forbid(unsafe_code)]`) over `archmage` +
//! `magetypes` NHWC kernels with zero heap allocations on warm forward passes.
//!
//! Input: `640×640×3` NHWC BGR float32 in `[0, 255]` (letterboxed).
//! Outputs: stride 8 (`80×80`), 16 (`40×40`), and 32 (`20×20`) `cls`, `obj`,
//! `bbox` (4 ch), and `kps` (10 ch = 5 landmarks) tensors, plus decoded
//! [`zensally::FaceRect`] / [`zensally::sat_crop::FaceLandmarkInput`] results.

use alloc::vec;
use alloc::vec::Vec;
use archmage::prelude::*;
use whereat::{At, at};
use zensally::sat_crop::FaceLandmarkInput;
use zensally::{FaceDetector, FaceRect, ImageRef, PixelFormat};

use crate::error::MicroError;
use crate::kernels::{
    self, Activation, conv3x3_s2_nhwc, depthwise_conv3x3_nhwc, depthwise_conv3x3_small_nhwc,
    maxpool2x2_s2_nhwc, nearest_upsample2x_add_nhwc, pointwise_conv1x1_nhwc,
};
use crate::onnx_lite::{OnnxInitializers, decompress_onnx_gz, oi_to_io};

/// Embedded gzip-compressed YuNet 2023mar ONNX model (198 KB).
const MODEL_GZ: &[u8] = include_bytes!("../models/yunet_2023mar.onnx.gz");

/// Fixed model input width and height.
pub const YUNET_INPUT_SIZE: usize = 640;

const STRIDES: [usize; 3] = [8, 16, 32];
const LEVEL_CELLS: [usize; 3] = [80 * 80, 40 * 40, 20 * 20];

/// Load/validation error alias for [`YuNetModel::new`].
pub type YuNetError = MicroError;

/// Configuration for [`YuNetMicroDetector`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct YuNetConfig {
    /// Minimum score (`sqrt(cls * obj)`) to keep a detection (default `0.5`).
    pub score_threshold: f32,
    /// IoU threshold for non-maximum suppression (default `0.3`).
    pub nms_iou_threshold: f32,
}

impl Default for YuNetConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.5,
            nms_iou_threshold: 0.3,
        }
    }
}

impl YuNetConfig {
    /// Create a default configuration (`score_threshold = 0.5`, `nms_iou_threshold = 0.3`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the minimum face detection score threshold in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = threshold;
        self
    }

    /// Set the NMS IoU suppression threshold in `[0.0, 1.0]`.
    #[must_use]
    pub fn with_nms_iou_threshold(mut self, iou: f32) -> Self {
        self.nms_iou_threshold = iou;
        self
    }
}

/// Depthwise-separable conv block: `1x1 PW (Identity)` -> `3x3 DW (ReLU)`.
struct PwDw {
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
}

/// One detection head branch (`1x1 PW (Identity)` -> `3x3 small DW`).
struct HeadBranch {
    pw_w: Vec<f32>,
    pw_b: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
}

/// Packed weights for YuNet 2023mar in NHWC kernel layouts.
pub struct YuNetModel {
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    m0_2: PwDw,
    m1_1: PwDw,
    m1_2: PwDw,
    m2_1: PwDw,
    m2_2: PwDw,
    m3_1: PwDw,
    m3_2: PwDw,
    m4_1: PwDw,
    m4_2: PwDw,
    m5_1: PwDw,
    m5_2: PwDw,
    lat2: PwDw,
    lat1: PwDw,
    lat0: PwDw,
    cls: [HeadBranch; 3],
    obj: [HeadBranch; 3],
    bbox: [HeadBranch; 3],
    kps: [HeadBranch; 3],
}

/// Pre-allocated scratch buffers for zero-allocation warm [`YuNetModel::forward_nhwc`].
pub struct YuNetWorkspace {
    a: Vec<f32>,
    b: Vec<f32>,
    c3: Vec<f32>,
    c4: Vec<f32>,
    p5: Vec<f32>,
    p4: Vec<f32>,
    p3: Vec<f32>,
    head_tmp: Vec<f32>,
}

impl YuNetWorkspace {
    /// Allocate all reusable scratch buffers for `640×640` YuNet inference.
    #[must_use]
    pub fn new() -> Self {
        Self {
            a: vec![0.0; 320 * 320 * 16], // also fits 160*160*64 == 1,638,400
            b: vec![0.0; 320 * 320 * 16],
            c3: vec![0.0; 80 * 80 * 64],
            c4: vec![0.0; 40 * 40 * 64],
            p5: vec![0.0; 20 * 20 * 64],
            p4: vec![0.0; 40 * 40 * 64],
            p3: vec![0.0; 80 * 80 * 64],
            head_tmp: vec![0.0; 80 * 80 * 10],
        }
    }

    /// Total scratch memory held by this workspace in bytes.
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        (self.a.len()
            + self.b.len()
            + self.c3.len()
            + self.c4.len()
            + self.p5.len()
            + self.p4.len()
            + self.p3.len()
            + self.head_tmp.len())
            * 4
    }
}

impl Default for YuNetWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Raw outputs of all 12 YuNet prediction heads (strides 8, 16, 32).
pub struct YuNetRawOutputs {
    /// Classification probabilities (`[80*80]`, `[40*40]`, `[20*20]`), sigmoided.
    pub cls: [Vec<f32>; 3],
    /// Objectness probabilities (`[80*80]`, `[40*40]`, `[20*20]`), sigmoided.
    pub obj: [Vec<f32>; 3],
    /// Bounding box offsets (`[80*80*4]`, `[40*40*4]`, `[20*20*4]`).
    pub bbox: [Vec<f32>; 3],
    /// 5-point landmark offsets (`[80*80*10]`, `[40*40*10]`, `[20*20*10]`).
    pub kps: [Vec<f32>; 3],
}

impl YuNetRawOutputs {
    /// Allocate output buffers for all 12 heads (134,400 f32s total).
    #[must_use]
    pub fn new() -> Self {
        Self {
            cls: [
                vec![0.0; LEVEL_CELLS[0]],
                vec![0.0; LEVEL_CELLS[1]],
                vec![0.0; LEVEL_CELLS[2]],
            ],
            obj: [
                vec![0.0; LEVEL_CELLS[0]],
                vec![0.0; LEVEL_CELLS[1]],
                vec![0.0; LEVEL_CELLS[2]],
            ],
            bbox: [
                vec![0.0; LEVEL_CELLS[0] * 4],
                vec![0.0; LEVEL_CELLS[1] * 4],
                vec![0.0; LEVEL_CELLS[2] * 4],
            ],
            kps: [
                vec![0.0; LEVEL_CELLS[0] * 10],
                vec![0.0; LEVEL_CELLS[1] * 10],
                vec![0.0; LEVEL_CELLS[2] * 10],
            ],
        }
    }
}

impl Default for YuNetRawOutputs {
    fn default() -> Self {
        Self::new()
    }
}

fn load_pwdw(
    inits: &OnnxInitializers<'_>,
    pw_w_name: &str,
    pw_b_name: &str,
    dw_w_name: &str,
    dw_b_name: &str,
    in_c: usize,
    out_c: usize,
) -> Result<PwDw, At<MicroError>> {
    let pw_w_raw = inits
        .get_shaped(pw_w_name, &[out_c, in_c, 1, 1])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let pw_b = inits
        .get_shaped(pw_b_name, &[out_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let dw_w_raw = inits
        .get_shaped(dw_w_name, &[out_c, 1, 3, 3])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let dw_b = inits
        .get_shaped(dw_b_name, &[out_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(PwDw {
        pw_w: kernels::pack_pointwise_w(&oi_to_io(pw_w_raw, in_c, out_c), in_c, out_c),
        pw_b,
        dw_w: kernels::pack_depthwise_w(dw_w_raw, out_c),
        dw_b,
    })
}

fn load_head(
    inits: &OnnxInitializers<'_>,
    kind: &str,
    lvl: usize,
    out_c: usize,
) -> Result<HeadBranch, At<MicroError>> {
    let pw_w_name = alloc::format!("bbox_head.multi_level_{kind}.{lvl}.conv1.weight");
    let pw_b_name = alloc::format!("bbox_head.multi_level_{kind}.{lvl}.conv1.bias");
    let dw_w_name = alloc::format!("bbox_head.multi_level_{kind}.{lvl}.conv2.weight");
    let dw_b_name = alloc::format!("bbox_head.multi_level_{kind}.{lvl}.conv2.bias");
    let pw_w_raw = inits
        .get_shaped(&pw_w_name, &[out_c, 64, 1, 1])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let pw_b = inits
        .get_shaped(&pw_b_name, &[out_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let dw_w = inits
        .get_shaped(&dw_w_name, &[out_c, 1, 3, 3])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let dw_b = inits
        .get_shaped(&dw_b_name, &[out_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(HeadBranch {
        pw_w: kernels::pack_pointwise_w(&oi_to_io(pw_w_raw, 64, out_c), 64, out_c),
        pw_b,
        dw_w,
        dw_b,
    })
}

impl YuNetModel {
    /// Decompress the embedded YuNet 2023mar ONNX model and pack all weights
    /// into NHWC SIMD layouts.
    pub fn new() -> Result<Self, At<MicroError>> {
        let bytes = decompress_onnx_gz(MODEL_GZ).map_err(|e| at!(MicroError::Decompress(e)))?;
        Self::from_onnx_bytes(&bytes)
    }

    /// Load YuNet 2023mar from uncompressed ONNX bytes.
    pub fn from_onnx_bytes(onnx_bytes: &[u8]) -> Result<Self, At<MicroError>> {
        let inits = OnnxInitializers::parse(onnx_bytes).map_err(|e| at!(MicroError::Model(e)))?;

        let stem_w_raw = inits
            .get_shaped("420", &[16, 3, 3, 3])
            .map_err(|e| at!(MicroError::Model(e)))?;
        let stem_b = inits
            .get_shaped("421", &[16])
            .map_err(|e| at!(MicroError::Model(e)))?
            .to_vec();

        let m0_2 = load_pwdw(
            &inits,
            "backbone.model0.conv2.conv1.weight",
            "backbone.model0.conv2.conv1.bias",
            "423",
            "424",
            16,
            16,
        )?;
        let m1_1 = load_pwdw(
            &inits,
            "backbone.model1.conv1.conv1.weight",
            "backbone.model1.conv1.conv1.bias",
            "426",
            "427",
            16,
            16,
        )?;
        let m1_2 = load_pwdw(
            &inits,
            "backbone.model1.conv2.conv1.weight",
            "backbone.model1.conv2.conv1.bias",
            "429",
            "430",
            16,
            32,
        )?;
        let m2_1 = load_pwdw(
            &inits,
            "backbone.model2.conv1.conv1.weight",
            "backbone.model2.conv1.conv1.bias",
            "432",
            "433",
            32,
            32,
        )?;
        let m2_2 = load_pwdw(
            &inits,
            "backbone.model2.conv2.conv1.weight",
            "backbone.model2.conv2.conv1.bias",
            "435",
            "436",
            32,
            64,
        )?;
        let m3_1 = load_pwdw(
            &inits,
            "backbone.model3.conv1.conv1.weight",
            "backbone.model3.conv1.conv1.bias",
            "438",
            "439",
            64,
            64,
        )?;
        let m3_2 = load_pwdw(
            &inits,
            "backbone.model3.conv2.conv1.weight",
            "backbone.model3.conv2.conv1.bias",
            "441",
            "442",
            64,
            64,
        )?;
        let m4_1 = load_pwdw(
            &inits,
            "backbone.model4.conv1.conv1.weight",
            "backbone.model4.conv1.conv1.bias",
            "444",
            "445",
            64,
            64,
        )?;
        let m4_2 = load_pwdw(
            &inits,
            "backbone.model4.conv2.conv1.weight",
            "backbone.model4.conv2.conv1.bias",
            "447",
            "448",
            64,
            64,
        )?;
        let m5_1 = load_pwdw(
            &inits,
            "backbone.model5.conv1.conv1.weight",
            "backbone.model5.conv1.conv1.bias",
            "450",
            "451",
            64,
            64,
        )?;
        let m5_2 = load_pwdw(
            &inits,
            "backbone.model5.conv2.conv1.weight",
            "backbone.model5.conv2.conv1.bias",
            "453",
            "454",
            64,
            64,
        )?;

        let lat2 = load_pwdw(
            &inits,
            "neck.lateral_convs.2.conv1.weight",
            "neck.lateral_convs.2.conv1.bias",
            "456",
            "457",
            64,
            64,
        )?;
        let lat1 = load_pwdw(
            &inits,
            "neck.lateral_convs.1.conv1.weight",
            "neck.lateral_convs.1.conv1.bias",
            "459",
            "460",
            64,
            64,
        )?;
        let lat0 = load_pwdw(
            &inits,
            "neck.lateral_convs.0.conv1.weight",
            "neck.lateral_convs.0.conv1.bias",
            "462",
            "463",
            64,
            64,
        )?;

        let cls = [
            load_head(&inits, "cls", 0, 1)?,
            load_head(&inits, "cls", 1, 1)?,
            load_head(&inits, "cls", 2, 1)?,
        ];
        let obj = [
            load_head(&inits, "obj", 0, 1)?,
            load_head(&inits, "obj", 1, 1)?,
            load_head(&inits, "obj", 2, 1)?,
        ];
        let bbox = [
            load_head(&inits, "bbox", 0, 4)?,
            load_head(&inits, "bbox", 1, 4)?,
            load_head(&inits, "bbox", 2, 4)?,
        ];
        let kps = [
            load_head(&inits, "kps", 0, 10)?,
            load_head(&inits, "kps", 1, 10)?,
            load_head(&inits, "kps", 2, 10)?,
        ];

        Ok(Self {
            stem_w: kernels::pack_stem_w(stem_w_raw, 16),
            stem_b,
            m0_2,
            m1_1,
            m1_2,
            m2_1,
            m2_2,
            m3_1,
            m3_2,
            m4_1,
            m4_2,
            m5_1,
            m5_2,
            lat2,
            lat1,
            lat0,
            cls,
            obj,
            bbox,
            kps,
        })
    }

    /// Run a full warm forward pass on a `640×640×3` NHWC BGR `[0, 255]` input.
    /// Zero heap allocations occur during this call.
    pub fn forward_nhwc(
        &self,
        input_640x640x3_bgr: &[f32],
        ws: &mut YuNetWorkspace,
        out: &mut YuNetRawOutputs,
    ) {
        assert!(input_640x640x3_bgr.len() >= YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3);
        let YuNetWorkspace {
            a,
            b,
            c3,
            c4,
            p5,
            p4,
            p3,
            head_tmp,
        } = ws;
        use Activation::{Identity, ReLU, Sigmoid};

        // Helper closure: pw(src -> tmp) -> dw(tmp -> dst)
        #[inline(always)]
        fn run_pwdw<const IC: usize, const OC: usize>(
            blk: &PwDw,
            src: &[f32],
            w: usize,
            h: usize,
            tmp: &mut [f32],
            dst: &mut [f32],
        ) {
            pointwise_conv1x1_nhwc::<IC, OC>(src, w * h, &blk.pw_w, &blk.pw_b, Identity, tmp);
            depthwise_conv3x3_nhwc::<OC, 1, 1>(tmp, w, h, &blk.dw_w, &blk.dw_b, ReLU, dst);
        }

        // Stem: 640x640x3 -> 320x320x16 (a)
        conv3x3_s2_nhwc::<16>(
            input_640x640x3_bgr,
            640,
            640,
            &self.stem_w,
            &self.stem_b,
            ReLU,
            a,
        );

        // model0.conv2: 320x320x16 (a -> b -> a)
        // Use b for pw out, then dw back into a.
        pointwise_conv1x1_nhwc::<16, 16>(
            a,
            320 * 320,
            &self.m0_2.pw_w,
            &self.m0_2.pw_b,
            Identity,
            b,
        );
        depthwise_conv3x3_nhwc::<16, 1, 1>(b, 320, 320, &self.m0_2.dw_w, &self.m0_2.dw_b, ReLU, a);

        // MaxPool 320x320x16 -> 160x160x16 (a -> b)
        maxpool2x2_s2_nhwc::<16>(a, 320, 320, b);

        // model1.conv1: 16->16 @ 160x160 (b -> a -> b)
        pointwise_conv1x1_nhwc::<16, 16>(
            b,
            160 * 160,
            &self.m1_1.pw_w,
            &self.m1_1.pw_b,
            Identity,
            a,
        );
        depthwise_conv3x3_nhwc::<16, 1, 1>(a, 160, 160, &self.m1_1.dw_w, &self.m1_1.dw_b, ReLU, b);
        // model1.conv2: 16->32 @ 160x160 (b -> a -> b)
        pointwise_conv1x1_nhwc::<16, 32>(
            b,
            160 * 160,
            &self.m1_2.pw_w,
            &self.m1_2.pw_b,
            Identity,
            a,
        );
        depthwise_conv3x3_nhwc::<32, 1, 1>(a, 160, 160, &self.m1_2.dw_w, &self.m1_2.dw_b, ReLU, b);
        // model2.conv1: 32->32 @ 160x160 (b -> a -> b)
        pointwise_conv1x1_nhwc::<32, 32>(
            b,
            160 * 160,
            &self.m2_1.pw_w,
            &self.m2_1.pw_b,
            Identity,
            a,
        );
        depthwise_conv3x3_nhwc::<32, 1, 1>(a, 160, 160, &self.m2_1.dw_w, &self.m2_1.dw_b, ReLU, b);
        // model2.conv2: 32->64 @ 160x160 (b -> a -> b)
        pointwise_conv1x1_nhwc::<32, 64>(
            b,
            160 * 160,
            &self.m2_2.pw_w,
            &self.m2_2.pw_b,
            Identity,
            a,
        );
        depthwise_conv3x3_nhwc::<64, 1, 1>(a, 160, 160, &self.m2_2.dw_w, &self.m2_2.dw_b, ReLU, b);

        // MaxPool 160x160x64 -> 80x80x64 (b -> a)
        maxpool2x2_s2_nhwc::<64>(b, 160, 160, a);

        // model3: 64->64 @ 80x80 -> c3
        pointwise_conv1x1_nhwc::<64, 64>(a, 80 * 80, &self.m3_1.pw_w, &self.m3_1.pw_b, Identity, b);
        depthwise_conv3x3_nhwc::<64, 1, 1>(b, 80, 80, &self.m3_1.dw_w, &self.m3_1.dw_b, ReLU, a);
        run_pwdw::<64, 64>(&self.m3_2, a, 80, 80, b, c3);

        // MaxPool 80x80x64 -> 40x40x64 (c3 -> a)
        maxpool2x2_s2_nhwc::<64>(c3, 80, 80, a);

        // model4: 64->64 @ 40x40 -> c4
        pointwise_conv1x1_nhwc::<64, 64>(a, 40 * 40, &self.m4_1.pw_w, &self.m4_1.pw_b, Identity, b);
        depthwise_conv3x3_nhwc::<64, 1, 1>(b, 40, 40, &self.m4_1.dw_w, &self.m4_1.dw_b, ReLU, a);
        run_pwdw::<64, 64>(&self.m4_2, a, 40, 40, b, c4);

        // MaxPool 40x40x64 -> 20x20x64 (c4 -> a)
        maxpool2x2_s2_nhwc::<64>(c4, 40, 40, a);

        // model5: 64->64 @ 20x20 -> a
        pointwise_conv1x1_nhwc::<64, 64>(a, 20 * 20, &self.m5_1.pw_w, &self.m5_1.pw_b, Identity, b);
        depthwise_conv3x3_nhwc::<64, 1, 1>(b, 20, 20, &self.m5_1.dw_w, &self.m5_1.dw_b, ReLU, a);
        pointwise_conv1x1_nhwc::<64, 64>(a, 20 * 20, &self.m5_2.pw_w, &self.m5_2.pw_b, Identity, b);
        depthwise_conv3x3_nhwc::<64, 1, 1>(b, 20, 20, &self.m5_2.dw_w, &self.m5_2.dw_b, ReLU, a);

        // Neck TFPN:
        // lat2: 20x20x64 -> p5
        run_pwdw::<64, 64>(&self.lat2, a, 20, 20, b, p5);
        // up2x(p5) + c4 -> a (40x40x64), lat1 -> p4
        nearest_upsample2x_add_nhwc::<64>(p5, 20, 20, c4, a);
        run_pwdw::<64, 64>(&self.lat1, a, 40, 40, b, p4);
        // up2x(p4) + c3 -> a (80x80x64), lat0 -> p3
        nearest_upsample2x_add_nhwc::<64>(p4, 40, 40, c3, a);
        run_pwdw::<64, 64>(&self.lat0, a, 80, 80, b, p3);

        // Detection heads for levels 0 (p3 80x80), 1 (p4 40x40), 2 (p5 20x20)
        let feats: [&[f32]; 3] = [p3, p4, p5];
        let dims: [(usize, usize); 3] = [(80, 80), (40, 40), (20, 20)];
        for lvl in 0..3 {
            let (fw, fh) = dims[lvl];
            let npix = fw * fh;
            let feat = feats[lvl];

            // cls (1ch, Sigmoid)
            let h_cls = &self.cls[lvl];
            pointwise_conv1x1_nhwc::<64, 1>(
                feat,
                npix,
                &h_cls.pw_w,
                &h_cls.pw_b,
                Identity,
                head_tmp,
            );
            depthwise_conv3x3_small_nhwc::<1>(
                head_tmp,
                fw,
                fh,
                &h_cls.dw_w,
                &h_cls.dw_b,
                Sigmoid,
                &mut out.cls[lvl],
            );

            // obj (1ch, Sigmoid)
            let h_obj = &self.obj[lvl];
            pointwise_conv1x1_nhwc::<64, 1>(
                feat,
                npix,
                &h_obj.pw_w,
                &h_obj.pw_b,
                Identity,
                head_tmp,
            );
            depthwise_conv3x3_small_nhwc::<1>(
                head_tmp,
                fw,
                fh,
                &h_obj.dw_w,
                &h_obj.dw_b,
                Sigmoid,
                &mut out.obj[lvl],
            );

            // bbox (4ch, Identity)
            let h_bbox = &self.bbox[lvl];
            pointwise_conv1x1_nhwc::<64, 4>(
                feat,
                npix,
                &h_bbox.pw_w,
                &h_bbox.pw_b,
                Identity,
                head_tmp,
            );
            depthwise_conv3x3_small_nhwc::<4>(
                head_tmp,
                fw,
                fh,
                &h_bbox.dw_w,
                &h_bbox.dw_b,
                Identity,
                &mut out.bbox[lvl],
            );

            // kps (10ch, Identity)
            let h_kps = &self.kps[lvl];
            pointwise_conv1x1_nhwc::<64, 10>(
                feat,
                npix,
                &h_kps.pw_w,
                &h_kps.pw_b,
                Identity,
                head_tmp,
            );
            depthwise_conv3x3_small_nhwc::<10>(
                head_tmp,
                fw,
                fh,
                &h_kps.dw_w,
                &h_kps.dw_b,
                Identity,
                &mut out.kps[lvl],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// SIMD letterbox preprocessing: ImageRef -> 640x640x3 NHWC BGR [0, 255]
// ---------------------------------------------------------------------------

fn rounded_usize(value: f32) -> usize {
    let integer = value as usize;
    integer.saturating_add(usize::from(value - integer as f32 >= 0.5))
}

#[inline(always)]
fn load_rgb3_packed(row: &[u8], o: usize) -> i32 {
    if o + 4 <= row.len() {
        i32::from_le_bytes(row[o..o + 4].try_into().unwrap())
    } else {
        (row[o] as i32) | ((row[o + 1] as i32) << 8) | ((row[o + 2] as i32) << 16)
    }
}

macro_rules! define_yunet_prep {
    ($modname:ident, $vec:ident, $ivec:ident, $bnd:ident, $w:expr, $w3:expr, $lanes:expr) => {
        mod $modname {
            use super::load_rgb3_packed;
            use magetypes::simd::backends::$bnd as Backend;
            use magetypes::simd::generic::{$ivec as I, $vec as V};

            const W: usize = $w;
            const W3: usize = $w3;

            #[inline(always)]
            fn unpack_3_f32<T: Backend>(packed: I<T>, mask_ff: I<T>) -> (V<T>, V<T>, V<T>) {
                let c0 = (packed & mask_ff).to_f32();
                let c1 = (packed.shr_logical_const::<8>() & mask_ff).to_f32();
                let c2 = (packed.shr_logical_const::<16>() & mask_ff).to_f32();
                (c0, c1, c2)
            }

            #[inline(always)]
            #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
            pub(crate) fn preprocess_bgr_row<T: Backend>(
                token: T,
                row0: &[u8],
                row1: &[u8],
                bpp: usize,
                is_bgra: bool,
                max_x: usize,
                resized_w: usize,
                x_ratio: f32,
                fy: f32,
                dst_row: &mut [f32],
            ) {
                let one = V::<T>::splat_t(token, 1.0);
                let zero_v = V::<T>::zero_t(token);
                let lanes = V::<T>::from_array_t(token, $lanes);
                let x_ratio_v = V::<T>::splat_t(token, x_ratio);
                let fy_v = V::<T>::splat_t(token, fy);
                let fy_inv_v = one - fy_v;
                let max_x_i32 = I::<T>::splat_t(token, max_x as i32);
                let mask_ff = I::<T>::splat_t(token, 0xff);

                let mut dx = 0usize;
                while dx + W <= resized_w {
                    let xfv =
                        ((V::<T>::splat_t(token, dx as f32) + lanes) * x_ratio_v).max_fast(zero_v);
                    let x0_i32 = xfv.to_i32_fast();
                    let fx = xfv - x0_i32.to_f32();
                    let fx_inv = one - fx;

                    let x0_clamped = x0_i32.min(max_x_i32);
                    let x0_a = x0_clamped.to_array();
                    let x1_a = (x0_clamped + I::<T>::splat_t(token, 1))
                        .min(max_x_i32)
                        .to_array();

                    let w00 = fx_inv * fy_inv_v;
                    let w10 = fx * fy_inv_v;
                    let w01 = fx_inv * fy_v;
                    let w11 = fx * fy_v;

                    let mut p00 = [0i32; W];
                    let mut p10 = [0i32; W];
                    let mut p01 = [0i32; W];
                    let mut p11 = [0i32; W];

                    if bpp == 4 {
                        for k in 0..W {
                            let o0 = x0_a[k] as usize * 4;
                            let o1 = x1_a[k] as usize * 4;
                            p00[k] = i32::from_le_bytes(row0[o0..o0 + 4].try_into().unwrap());
                            p10[k] = i32::from_le_bytes(row0[o1..o1 + 4].try_into().unwrap());
                            p01[k] = i32::from_le_bytes(row1[o0..o0 + 4].try_into().unwrap());
                            p11[k] = i32::from_le_bytes(row1[o1..o1 + 4].try_into().unwrap());
                        }
                    } else {
                        for k in 0..W {
                            let o0 = x0_a[k] as usize * bpp;
                            let o1 = x1_a[k] as usize * bpp;
                            p00[k] = load_rgb3_packed(row0, o0);
                            p10[k] = load_rgb3_packed(row0, o1);
                            p01[k] = load_rgb3_packed(row1, o0);
                            p11[k] = load_rgb3_packed(row1, o1);
                        }
                    }

                    let (c0_00, c1_00, c2_00) =
                        unpack_3_f32(I::<T>::from_array_t(token, p00), mask_ff);
                    let (c0_10, c1_10, c2_10) =
                        unpack_3_f32(I::<T>::from_array_t(token, p10), mask_ff);
                    let (c0_01, c1_01, c2_01) =
                        unpack_3_f32(I::<T>::from_array_t(token, p01), mask_ff);
                    let (c0_11, c1_11, c2_11) =
                        unpack_3_f32(I::<T>::from_array_t(token, p11), mask_ff);

                    let c0 = c0_00.mul_add_relaxed(
                        w00,
                        c0_10.mul_add_relaxed(w10, c0_01.mul_add_relaxed(w01, c0_11 * w11)),
                    );
                    let c1 = c1_00.mul_add_relaxed(
                        w00,
                        c1_10.mul_add_relaxed(w10, c1_01.mul_add_relaxed(w01, c1_11 * w11)),
                    );
                    let c2 = c2_00.mul_add_relaxed(
                        w00,
                        c2_10.mul_add_relaxed(w10, c2_01.mul_add_relaxed(w01, c2_11 * w11)),
                    );

                    // Output BGR order: if input is BGRA, (c0,c1,c2) is already (B,G,R).
                    // If input is RGB/RGBA, (c2,c1,c0) is (B,G,R).
                    let [b, g, r] = if is_bgra { [c0, c1, c2] } else { [c2, c1, c0] };
                    let [v0, v1, v2] = V::<T>::interleave_3ch([b, g, r]);
                    let dst: &mut [f32; W3] =
                        (&mut dst_row[dx * 3..dx * 3 + W3]).try_into().unwrap();
                    let (d0, rest) = dst.split_at_mut(W);
                    let (d1, d2) = rest.split_at_mut(W);
                    v0.store(d0.try_into().unwrap());
                    v1.store(d1.try_into().unwrap());
                    v2.store(d2.try_into().unwrap());

                    dx += W;
                }

                // Scalar tail
                let (b_idx, g_idx, r_idx) = if is_bgra { (0, 1, 2) } else { (2, 1, 0) };
                let fy_inv = 1.0 - fy;
                while dx < resized_w {
                    let xf = dx as f32 * x_ratio;
                    let x0 = (xf as usize).min(max_x);
                    let x1 = (x0 + 1).min(max_x);
                    let fx = xf - x0 as f32;
                    let fx_inv = 1.0 - fx;
                    let w00 = fx_inv * fy_inv;
                    let w10 = fx * fy_inv;
                    let w01 = fx_inv * fy;
                    let w11 = fx * fy;
                    let o0 = x0 * bpp;
                    let o1 = x1 * bpp;
                    let b = row0[o0 + b_idx] as f32 * w00
                        + row0[o1 + b_idx] as f32 * w10
                        + row1[o0 + b_idx] as f32 * w01
                        + row1[o1 + b_idx] as f32 * w11;
                    let g = row0[o0 + g_idx] as f32 * w00
                        + row0[o1 + g_idx] as f32 * w10
                        + row1[o0 + g_idx] as f32 * w01
                        + row1[o1 + g_idx] as f32 * w11;
                    let r = row0[o0 + r_idx] as f32 * w00
                        + row0[o1 + r_idx] as f32 * w10
                        + row1[o0 + r_idx] as f32 * w01
                        + row1[o1 + r_idx] as f32 * w11;
                    dst_row[dx * 3] = b;
                    dst_row[dx * 3 + 1] = g;
                    dst_row[dx * 3 + 2] = r;
                    dx += 1;
                }
            }
        }
    };
}

define_yunet_prep!(
    prep4,
    f32x4,
    i32x4,
    F32x4Convert,
    4,
    12,
    [0.0, 1.0, 2.0, 3.0]
);
#[cfg(target_arch = "x86_64")]
define_yunet_prep!(
    prep8,
    f32x8,
    i32x8,
    F32x8Convert,
    8,
    24,
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
);

mod sealed_prep {
    use super::*;

    pub(crate) trait YuNetPrepTier: Copy {
        #[allow(clippy::too_many_arguments)]
        fn preprocess_bgr_row(
            self,
            row0: &[u8],
            row1: &[u8],
            bpp: usize,
            is_bgra: bool,
            max_x: usize,
            resized_w: usize,
            x_ratio: f32,
            fy: f32,
            dst_row: &mut [f32],
        );
    }

    macro_rules! impl_tier {
        ($mod:ident, $tok:ty $(, #[cfg($meta:meta)])?) => {
            $(#[cfg($meta)])?
            impl YuNetPrepTier for $tok {
                #[inline(always)]
                fn preprocess_bgr_row(
                    self,
                    row0: &[u8],
                    row1: &[u8],
                    bpp: usize,
                    is_bgra: bool,
                    max_x: usize,
                    resized_w: usize,
                    x_ratio: f32,
                    fy: f32,
                    dst_row: &mut [f32],
                ) {
                    $mod::preprocess_bgr_row(
                        self, row0, row1, bpp, is_bgra, max_x, resized_w, x_ratio, fy, dst_row,
                    );
                }
            }
        };
    }

    impl_tier!(prep4, ScalarToken);
    impl_tier!(prep8, X64V3Token, #[cfg(target_arch = "x86_64")]);
    impl_tier!(prep4, NeonToken, #[cfg(target_arch = "aarch64")]);
    impl_tier!(prep4, Wasm128Token, #[cfg(target_arch = "wasm32")]);
    impl_tier!(
        prep8,
        X64V4Token,
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    );
    impl_tier!(
        prep8,
        X64V4xToken,
        #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    );
}

#[attune(_*_t, +v4x(cfg(avx512)), +v4(cfg(avx512)))]
#[allow(clippy::too_many_arguments)]
fn preprocess_yunet_impl(
    token: Token,
    pixels: &[u8],
    src_stride: usize,
    packed: usize,
    max_x: usize,
    max_y: usize,
    bpp: usize,
    is_bgra: bool,
    resized_w: usize,
    resized_h: usize,
    pad_left: usize,
    pad_top: usize,
    x_ratio: f32,
    y_ratio: f32,
    dst_640x640x3: &mut [f32],
) {
    const DST_ROW: usize = YUNET_INPUT_SIZE * 3;
    for dst_y in 0..resized_h {
        let src_yf = dst_y as f32 * y_ratio;
        let y0 = (src_yf as usize).min(max_y);
        let y1 = (y0 + 1).min(max_y);
        let fy = src_yf - y0 as f32;
        let row0 = &pixels[y0 * src_stride..y0 * src_stride + packed];
        let row1 = &pixels[y1 * src_stride..y1 * src_stride + packed];
        let out_y = dst_y + pad_top;
        let dst_row = &mut dst_640x640x3
            [out_y * DST_ROW + pad_left * 3..out_y * DST_ROW + (pad_left + resized_w) * 3];
        <Token as sealed_prep::YuNetPrepTier>::preprocess_bgr_row(
            token, row0, row1, bpp, is_bgra, max_x, resized_w, x_ratio, fy, dst_row,
        );
    }
}

/// Letterbox-resize `image` into a `640×640×3` NHWC BGR `[0, 255]` buffer.
/// Returns `(pad_left, pad_top, ratio)` for coordinate reversal.
pub fn preprocess_image_yunet_640_nhwc(
    image: &ImageRef<'_>,
    dst_640x640x3: &mut [f32],
) -> (f32, f32, f32) {
    let total = YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3;
    assert!(
        dst_640x640x3.len() >= total,
        "preprocess_image_yunet_640_nhwc: buffer too small"
    );
    dst_640x640x3[..total].fill(0.0);
    if image.width == 0 || image.height == 0 {
        return (0.0, 0.0, 1.0);
    }

    let ratio = (YUNET_INPUT_SIZE as f32 / image.width as f32)
        .min(YUNET_INPUT_SIZE as f32 / image.height as f32);
    let resized_w = rounded_usize(image.width as f32 * ratio).min(YUNET_INPUT_SIZE);
    let resized_h = rounded_usize(image.height as f32 * ratio).min(YUNET_INPUT_SIZE);
    let pad_left = (YUNET_INPUT_SIZE - resized_w) / 2;
    let pad_top = (YUNET_INPUT_SIZE - resized_h) / 2;
    if resized_w == 0 || resized_h == 0 {
        return (pad_left as f32, pad_top as f32, ratio);
    }

    let bpp = image.format.bytes_per_pixel();
    let is_bgra = matches!(image.format, PixelFormat::Bgra);
    let max_x = image.width as usize - 1;
    let max_y = image.height as usize - 1;
    let x_ratio = if resized_w > 1 {
        max_x as f32 / (resized_w as f32 - 1.0)
    } else {
        0.0
    };
    let y_ratio = if resized_h > 1 {
        max_y as f32 / (resized_h as f32 - 1.0)
    } else {
        0.0
    };
    let packed = image.width as usize * bpp;

    attuned!(
        preprocess_yunet_impl(
            image.pixels,
            image.stride,
            packed,
            max_x,
            max_y,
            bpp,
            is_bgra,
            resized_w,
            resized_h,
            pad_left,
            pad_top,
            x_ratio,
            y_ratio,
            dst_640x640x3,
        ),
        [
            v4x_t(cfg(avx512)),
            v4_t(cfg(avx512)),
            v3_t,
            neon_t,
            wasm128_t,
            scalar_t
        ]
    );

    (pad_left as f32, pad_top as f32, ratio)
}

// ---------------------------------------------------------------------------
// Post-processing (decode + NMS) and high-level FaceDetector wrapper
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawDetection {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    confidence: f32,
    kps: [[f32; 2]; 5],
}

fn iou(a: &RawDetection, b: &RawDetection) -> f32 {
    let left = a.x.max(b.x);
    let top = a.y.max(b.y);
    let right = (a.x + a.width).min(b.x + b.width);
    let bottom = (a.y + a.height).min(b.y + b.height);
    let inter = (right - left).max(0.0) * (bottom - top).max(0.0);
    let union = a.width * a.height + b.width * b.height - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn nms(mut detections: Vec<RawDetection>, iou_threshold: f32) -> Vec<RawDetection> {
    detections.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let mut keep = Vec::new();
    let mut suppressed = vec![false; detections.len()];
    for i in 0..detections.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(detections[i].clone());
        for j in (i + 1)..detections.len() {
            if !suppressed[j] && iou(&detections[i], &detections[j]) >= iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    keep
}

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(not(feature = "std"))]
    {
        kernels::exp_hp_scalar(x)
    }
}

/// Pure-Rust, zero-`tract` YuNet face + 5-point landmark detector backed by
/// [`YuNetModel`].
pub struct YuNetMicroDetector {
    model: YuNetModel,
    ws: YuNetWorkspace,
    outputs: YuNetRawOutputs,
    nhwc_buf: Vec<f32>,
    config: YuNetConfig,
}

impl YuNetMicroDetector {
    /// Create a new detector with default thresholds (`score=0.5`, `nms_iou=0.3`).
    pub fn new() -> Result<Self, At<MicroError>> {
        Self::with_config(YuNetConfig::default())
    }

    /// Create a new detector with custom score/NMS thresholds.
    pub fn with_config(config: YuNetConfig) -> Result<Self, At<MicroError>> {
        Ok(Self {
            model: YuNetModel::new()?,
            ws: YuNetWorkspace::new(),
            outputs: YuNetRawOutputs::new(),
            nhwc_buf: vec![0.0; YUNET_INPUT_SIZE * YUNET_INPUT_SIZE * 3],
            config,
        })
    }

    /// Reusable scratch and preprocessing buffer footprint in bytes.
    #[must_use]
    pub fn workspace_bytes(&self) -> usize {
        self.ws.byte_footprint() + self.nhwc_buf.len() * 4 + 134_400 * 4
    }

    /// Update the detector configuration.
    pub fn set_config(&mut self, config: YuNetConfig) {
        self.config = config;
    }

    fn detect_raw(&mut self, image: &ImageRef<'_>) -> Vec<RawDetection> {
        if image.width == 0 || image.height == 0 {
            return Vec::new();
        }
        let (pad_left, pad_top, ratio) = preprocess_image_yunet_640_nhwc(image, &mut self.nhwc_buf);
        self.model
            .forward_nhwc(&self.nhwc_buf, &mut self.ws, &mut self.outputs);

        let threshold = self.config.score_threshold;
        let mut detections = Vec::new();

        for (lvl, &stride) in STRIDES.iter().enumerate() {
            let cols = YUNET_INPUT_SIZE / stride;
            let rows = YUNET_INPUT_SIZE / stride;
            let cls = &self.outputs.cls[lvl];
            let obj = &self.outputs.obj[lvl];
            let bbox = &self.outputs.bbox[lvl];
            let kps = &self.outputs.kps[lvl];

            for row in 0..rows {
                for col in 0..cols {
                    let idx = row * cols + col;
                    let cls_score = cls[idx].clamp(0.0, 1.0);
                    let obj_score = obj[idx].clamp(0.0, 1.0);
                    let score = magetypes::scalar::sqrt_f32(cls_score * obj_score);
                    if score < threshold {
                        continue;
                    }

                    let bi = idx * 4;
                    let cx = (col as f32 + bbox[bi]) * stride as f32;
                    let cy = (row as f32 + bbox[bi + 1]) * stride as f32;
                    let w = exp_f32(bbox[bi + 2]) * stride as f32;
                    let h = exp_f32(bbox[bi + 3]) * stride as f32;

                    let x = (cx - w * 0.5 - pad_left) / ratio;
                    let y = (cy - h * 0.5 - pad_top) / ratio;
                    let width = w / ratio;
                    let height = h / ratio;

                    let mut kp = [[0.0f32; 2]; 5];
                    for (k, p) in kp.iter_mut().enumerate() {
                        let kx = (col as f32 + kps[idx * 10 + 2 * k]) * stride as f32;
                        let ky = (row as f32 + kps[idx * 10 + 2 * k + 1]) * stride as f32;
                        *p = [(kx - pad_left) / ratio, (ky - pad_top) / ratio];
                    }

                    detections.push(RawDetection {
                        x,
                        y,
                        width,
                        height,
                        confidence: score,
                        kps: kp,
                    });
                }
            }
        }

        nms(detections, self.config.nms_iou_threshold)
    }

    /// Detect faces along with their 5-point facial landmarks (`[right_eye,
    /// left_eye, nose_tip, right_mouth, left_mouth]`) as percentage coordinates
    /// ready for [`zensally::sat_crop::DualIntegralMap`].
    pub fn detect_with_landmarks(&mut self, image: &ImageRef<'_>) -> Vec<FaceLandmarkInput> {
        let img_w = image.width as f32;
        let img_h = image.height as f32;
        self.detect_raw(image)
            .into_iter()
            .map(|d| FaceLandmarkInput {
                rect: FaceRect {
                    x1: (d.x / img_w * 100.0).clamp(0.0, 100.0),
                    y1: (d.y / img_h * 100.0).clamp(0.0, 100.0),
                    x2: ((d.x + d.width) / img_w * 100.0).clamp(0.0, 100.0),
                    y2: ((d.y + d.height) / img_h * 100.0).clamp(0.0, 100.0),
                    confidence: d.confidence,
                },
                landmarks: Some(d.kps.map(|p| [p[0] / img_w * 100.0, p[1] / img_h * 100.0])),
            })
            .collect()
    }
}

impl FaceDetector for YuNetMicroDetector {
    fn detect(&mut self, image: &ImageRef<'_>) -> Vec<FaceRect> {
        let img_w = image.width as f32;
        let img_h = image.height as f32;
        self.detect_raw(image)
            .into_iter()
            .map(|d| FaceRect {
                x1: (d.x / img_w * 100.0).clamp(0.0, 100.0),
                y1: (d.y / img_h * 100.0).clamp(0.0, 100.0),
                x2: ((d.x + d.width) / img_w * 100.0).clamp(0.0, 100.0),
                y2: ((d.y + d.height) / img_h * 100.0).clamp(0.0, 100.0),
                confidence: d.confidence,
            })
            .collect()
    }
}
