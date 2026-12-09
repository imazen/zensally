//! Fixed-graph NHWC SIMD executor for MediaPipe Selfie Segmentation
//! (`selfie_seg.onnx.gz`).
//!
//! Runs the complete 136-node MobileNetV3 person-segmentation network in pure
//! safe Rust (`#![no_std]`, `#![forbid(unsafe_code)]`) over `archmage` +
//! `magetypes` NHWC kernels with zero heap allocations on warm forward passes.
//!
//! Input: `256×256×3` NHWC RGB float32 in `[0, 1]` (stretched).
//! Output: `256×256` alpha matte in `[0, 1]`.

use alloc::vec;
use alloc::vec::Vec;
use whereat::{At, at};
use zensally::{ImageRef, SaliencyDetector, SaliencyMap};

use crate::error::MicroError;
use crate::kernels::{
    self, Activation, bilinear_upsample2x_half_pixel_nhwc, conv_transpose2x2_s2_nhwc,
    conv3x3_s2_pad01_nhwc, depthwise_conv3x3_nhwc, depthwise_conv3x3_pad01_s2_nhwc,
    depthwise_conv3x3_s1_residual_nhwc, depthwise_conv5x5_nhwc, pointwise_conv1x1_nhwc,
    pointwise_conv1x1_residual_nhwc, se_gate_guided_add_nhwc, se_gate_nhwc,
};
use crate::onnx_lite::{OnnxInitializers, decompress_onnx_gz, oi_to_io};
use crate::prep256::preprocess_image_256x256_nhwc;

/// Embedded gzip-compressed MediaPipe Selfie Segmentation ONNX model (259 KB).
const MODEL_GZ: &[u8] = include_bytes!("../models/selfie_seg.onnx.gz");

/// Fixed input and output spatial size (`256×256`).
pub const SELFIE_SEG_SIZE: usize = 256;

/// Load/validation error alias for [`SelfieSegModel::new`].
pub type SelfieSegError = MicroError;

struct Pw {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Dw {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Se {
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

/// Inverted residual with 5x5 depthwise + SE (MobileNetV3 blocks 1..4 & conv6).
struct Ir5Se {
    pw1: Pw,
    dw: Dw,
    se: Se,
    pw2: Pw,
}

/// Guided-SE decoder block (`final_block{1,2,3}`).
struct FinalBlock {
    conv1: Pw,
    se: Se,
    conv4: Pw,
    conv5: Dw,
}

/// Packed weights for MediaPipe Selfie Segmentation in NHWC kernel layouts.
pub struct SelfieSegModel {
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    // Stage 1: conv2_1, conv2_2 (s2 pad01), SE(conv3_1, conv3_2), conv3_3
    c2_1: Pw,
    c2_2: Dw,
    se3: Se,
    c3_3: Pw,
    // Stage 2a: conv4_1, conv4_2 (s2 pad01), conv4_3
    c4_1: Pw,
    c4_2: Dw,
    c4_3: Pw,
    // Stage 2b (residual): conv5_1, conv5_2 (s1), conv5_3
    c5_1: Pw,
    c5_2: Dw,
    c5_3: Pw,
    // Stage 3: conv6/sub_block1 (s2 5x5 pad12), block1..4 (s1 5x5 pad22, residual)
    c6: Ir5Se,
    b1: Ir5Se,
    b2: Ir5Se,
    b3: Ir5Se,
    b4: Ir5Se,
    // Bottleneck global context gate: conv7 (32->128 ReLU) * sigmoid(conv8(mean))
    c7: Pw,
    c8_w: Vec<f32>, // [128][32] raw
    c8_b: Vec<f32>,
    // Decoder stages
    fb1: FinalBlock,
    fb2: FinalBlock,
    fb3: FinalBlock,
    // Output ConvTranspose 16->1 2x2 s2 + Sigmoid
    up_w: Vec<f32>,
    up_b: [f32; 1],
}

/// Pre-allocated scratch buffers for zero-allocation warm [`SelfieSegModel::forward_nhwc`].
pub struct SelfieSegWorkspace {
    s0: Vec<f32>,
    s1: Vec<f32>,
    s2: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    r1: Vec<f32>,
    r2: Vec<f32>,
}

impl SelfieSegWorkspace {
    /// Allocate all reusable scratch buffers for `256×256` SelfieSeg inference.
    #[must_use]
    pub fn new() -> Self {
        Self {
            s0: vec![0.0; 128 * 128 * 16],
            s1: vec![0.0; 64 * 64 * 16],
            s2: vec![0.0; 32 * 32 * 24],
            a: vec![0.0; 64 * 64 * 72], // 294,912 >= 128*128*16 (262,144) & 32*32*128 (131,072)
            b: vec![0.0; 128 * 128 * 16],
            c: vec![0.0; 128 * 128 * 16],
            r1: vec![0.0; 32 * 32 * 24],
            r2: vec![0.0; 16 * 16 * 32],
        }
    }

    /// Total scratch memory held by this workspace in bytes.
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        (self.s0.len()
            + self.s1.len()
            + self.s2.len()
            + self.a.len()
            + self.b.len()
            + self.c.len()
            + self.r1.len()
            + self.r2.len())
            * 4
    }
}

impl Default for SelfieSegWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

fn load_pw(
    inits: &OnnxInitializers<'_>,
    pfx: &str,
    in_c: usize,
    out_c: usize,
) -> Result<Pw, At<MicroError>> {
    let w_raw = inits
        .get_shaped(&alloc::format!("{pfx}.weight"), &[out_c, in_c, 1, 1])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let b = inits
        .get_shaped(&alloc::format!("{pfx}.bias"), &[out_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(Pw {
        w: kernels::pack_pointwise_w(&oi_to_io(w_raw, in_c, out_c), in_c, out_c),
        b,
    })
}

fn load_dw3(inits: &OnnxInitializers<'_>, pfx: &str, c: usize) -> Result<Dw, At<MicroError>> {
    let w_raw = inits
        .get_shaped(&alloc::format!("{pfx}.weight"), &[c, 1, 3, 3])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let b = inits
        .get_shaped(&alloc::format!("{pfx}.bias"), &[c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(Dw {
        w: kernels::pack_depthwise_w(w_raw, c),
        b,
    })
}

fn load_dw5(inits: &OnnxInitializers<'_>, pfx: &str, c: usize) -> Result<Dw, At<MicroError>> {
    let w_raw = inits
        .get_shaped(&alloc::format!("{pfx}.weight"), &[c, 1, 5, 5])
        .map_err(|e| at!(MicroError::Model(e)))?;
    let b = inits
        .get_shaped(&alloc::format!("{pfx}.bias"), &[c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(Dw {
        w: kernels::pack_depthwise5x5_w(w_raw, c),
        b,
    })
}

fn load_se(
    inits: &OnnxInitializers<'_>,
    fc1_pfx: &str,
    fc2_pfx: &str,
    c: usize,
    mid_c: usize,
) -> Result<Se, At<MicroError>> {
    let fc1_w = inits
        .get_shaped(&alloc::format!("{fc1_pfx}.weight"), &[mid_c, c, 1, 1])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let fc1_b = inits
        .get_shaped(&alloc::format!("{fc1_pfx}.bias"), &[mid_c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let fc2_w = inits
        .get_shaped(&alloc::format!("{fc2_pfx}.weight"), &[c, mid_c, 1, 1])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    let fc2_b = inits
        .get_shaped(&alloc::format!("{fc2_pfx}.bias"), &[c])
        .map_err(|e| at!(MicroError::Model(e)))?
        .to_vec();
    Ok(Se {
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
    })
}

fn load_ir5_block(
    inits: &OnnxInitializers<'_>,
    blk: &str,
    in_c: usize,
    exp_c: usize,
    se_mid: usize,
    out_c: usize,
) -> Result<Ir5Se, At<MicroError>> {
    Ok(Ir5Se {
        pw1: load_pw(inits, &alloc::format!("{blk}.conv1"), in_c, exp_c)?,
        dw: load_dw5(inits, &alloc::format!("{blk}.conv2"), exp_c)?,
        se: load_se(
            inits,
            &alloc::format!("{blk}.sub_block.conv1"),
            &alloc::format!("{blk}.sub_block.conv2"),
            exp_c,
            se_mid,
        )?,
        pw2: load_pw(
            inits,
            &alloc::format!("{blk}.sub_block.conv3"),
            exp_c,
            out_c,
        )?,
    })
}

fn load_final_block(
    inits: &OnnxInitializers<'_>,
    blk: &str,
    in_c: usize,
    out_c: usize,
) -> Result<FinalBlock, At<MicroError>> {
    Ok(FinalBlock {
        conv1: load_pw(inits, &alloc::format!("{blk}.conv1"), in_c, out_c)?,
        se: load_se(
            inits,
            &alloc::format!("{blk}.conv2"),
            &alloc::format!("{blk}.conv3"),
            out_c,
            out_c,
        )?,
        conv4: load_pw(inits, &alloc::format!("{blk}.conv4"), out_c, out_c)?,
        conv5: load_dw3(inits, &alloc::format!("{blk}.conv5"), out_c)?,
    })
}

impl SelfieSegModel {
    /// Decompress the embedded SelfieSeg ONNX model and pack all weights into
    /// NHWC SIMD layouts.
    pub fn new() -> Result<Self, At<MicroError>> {
        let bytes = decompress_onnx_gz(MODEL_GZ).map_err(|e| at!(MicroError::Decompress(e)))?;
        Self::from_onnx_bytes(&bytes)
    }

    /// Load SelfieSeg from uncompressed ONNX bytes.
    pub fn from_onnx_bytes(onnx_bytes: &[u8]) -> Result<Self, At<MicroError>> {
        let inits = OnnxInitializers::parse(onnx_bytes).map_err(|e| at!(MicroError::Model(e)))?;

        let stem_w_raw = inits
            .get_shaped("conv1.weight", &[16, 3, 3, 3])
            .map_err(|e| at!(MicroError::Model(e)))?;
        let stem_b = inits
            .get_shaped("conv1.bias", &[16])
            .map_err(|e| at!(MicroError::Model(e)))?
            .to_vec();

        let c2_1 = load_pw(&inits, "conv2_1", 16, 16)?;
        let c2_2 = load_dw3(&inits, "conv2_2", 16)?;
        let se3 = load_se(&inits, "conv3_1", "conv3_2", 16, 8)?;
        let c3_3 = load_pw(&inits, "conv3_3", 16, 16)?;

        let c4_1 = load_pw(&inits, "conv4_1", 16, 72)?;
        let c4_2 = load_dw3(&inits, "conv4_2", 72)?;
        let c4_3 = load_pw(&inits, "conv4_3", 72, 24)?;

        let c5_1 = load_pw(&inits, "conv5_1", 24, 88)?;
        let c5_2 = load_dw3(&inits, "conv5_2", 88)?;
        let c5_3 = load_pw(&inits, "conv5_3", 88, 24)?;

        let c6 = Ir5Se {
            pw1: load_pw(&inits, "conv6_1", 24, 96)?,
            dw: load_dw5(&inits, "conv6_2", 96)?,
            se: load_se(&inits, "sub_block1.conv1", "sub_block1.conv2", 96, 24)?,
            pw2: load_pw(&inits, "sub_block1.conv3", 96, 32)?,
        };
        let b1 = load_ir5_block(&inits, "block1", 32, 128, 32, 32)?;
        let b2 = load_ir5_block(&inits, "block2", 32, 128, 32, 32)?;
        let b3 = load_ir5_block(&inits, "block3", 32, 96, 24, 32)?;
        let b4 = load_ir5_block(&inits, "block4", 32, 96, 24, 32)?;

        let c7 = load_pw(&inits, "conv7", 32, 128)?;
        let c8_w = inits
            .get_shaped("conv8.weight", &[128, 32, 1, 1])
            .map_err(|e| at!(MicroError::Model(e)))?
            .to_vec();
        let c8_b = inits
            .get_shaped("conv8.bias", &[128])
            .map_err(|e| at!(MicroError::Model(e)))?
            .to_vec();

        let fb1 = load_final_block(&inits, "final_block1", 128, 24)?;
        let fb2 = load_final_block(&inits, "final_block2", 24, 16)?;
        let fb3 = load_final_block(&inits, "final_block3", 16, 16)?;

        let up_w_raw = inits
            .get_shaped("conv_transpose.weight", &[16, 1, 2, 2])
            .map_err(|e| at!(MicroError::Model(e)))?;
        let up_b_raw = inits
            .get_shaped("conv_transpose.bias", &[1])
            .map_err(|e| at!(MicroError::Model(e)))?;

        Ok(Self {
            stem_w: kernels::pack_stem_w(stem_w_raw, 16),
            stem_b,
            c2_1,
            c2_2,
            se3,
            c3_3,
            c4_1,
            c4_2,
            c4_3,
            c5_1,
            c5_2,
            c5_3,
            c6,
            b1,
            b2,
            b3,
            b4,
            c7,
            c8_w,
            c8_b,
            fb1,
            fb2,
            fb3,
            up_w: kernels::pack_tconv_w(up_w_raw, 16, 1),
            up_b: [up_b_raw[0]],
        })
    }

    /// Run a full warm forward pass: NHWC `256×256×3` RGB `[0, 1]` ->
    /// `256×256` alpha matte in `[0, 1]`. Zero heap allocations on a warm `ws`.
    pub fn forward_nhwc(
        &self,
        input_256x256x3: &[f32],
        ws: &mut SelfieSegWorkspace,
        out_256x256: &mut [f32],
    ) {
        assert!(
            input_256x256x3.len() >= SELFIE_SEG_SIZE * SELFIE_SEG_SIZE * 3
                && out_256x256.len() >= SELFIE_SEG_SIZE * SELFIE_SEG_SIZE
        );
        let SelfieSegWorkspace {
            s0,
            s1,
            s2,
            a,
            b,
            c,
            r1,
            r2,
        } = ws;
        use Activation::{HardSwish, Identity, ReLU, Sigmoid};

        // Stem: conv1 3->16 s2 pad=[0,0,1,1] + HardSwish -> s0 (128x128x16)
        conv3x3_s2_pad01_nhwc::<16>(
            input_256x256x3,
            256,
            256,
            &self.stem_w,
            &self.stem_b,
            HardSwish,
            s0,
        );

        // Stage 1: conv2_1 (16->16 ReLU) -> conv2_2 (dw 3x3 s2 pad01 ReLU) -> SE(16,8) -> conv3_3 (16->16 Id) -> s1 (64x64x16)
        pointwise_conv1x1_nhwc::<16, 16>(s0, 128 * 128, &self.c2_1.w, &self.c2_1.b, ReLU, a);
        depthwise_conv3x3_pad01_s2_nhwc::<16>(a, 128, 128, &self.c2_2.w, &self.c2_2.b, ReLU, b);
        se_gate_nhwc::<16, 8>(
            b,
            64,
            64,
            &self.se3.fc1_w,
            &self.se3.fc1_b,
            &self.se3.fc2_w,
            &self.se3.fc2_b,
            c,
        );
        pointwise_conv1x1_nhwc::<16, 16>(c, 64 * 64, &self.c3_3.w, &self.c3_3.b, Identity, s1);

        // Stage 2a: conv4_1 (16->72 ReLU) -> conv4_2 (dw 3x3 s2 pad01 ReLU) -> conv4_3 (72->24 Id) -> r1 (32x32x24)
        pointwise_conv1x1_nhwc::<16, 72>(s1, 64 * 64, &self.c4_1.w, &self.c4_1.b, ReLU, a);
        depthwise_conv3x3_pad01_s2_nhwc::<72>(a, 64, 64, &self.c4_2.w, &self.c4_2.b, ReLU, b);
        pointwise_conv1x1_nhwc::<72, 24>(b, 32 * 32, &self.c4_3.w, &self.c4_3.b, Identity, r1);

        // Stage 2b (residual): conv5_1 (24->88 ReLU) -> conv5_2 (dw 3x3 s1 pad11 ReLU) -> conv5_3 (88->24 + r1) -> s2 (32x32x24)
        pointwise_conv1x1_nhwc::<24, 88>(r1, 32 * 32, &self.c5_1.w, &self.c5_1.b, ReLU, a);
        depthwise_conv3x3_nhwc::<88, 1, 1>(a, 32, 32, &self.c5_2.w, &self.c5_2.b, ReLU, b);
        pointwise_conv1x1_residual_nhwc::<88, 24>(
            b,
            32 * 32,
            &self.c5_3.w,
            &self.c5_3.b,
            r1,
            Identity,
            s2,
        );

        // Stage 3 entry: conv6 (24->96 HSwish -> dw5x5 s2 pad12 HSwish -> SE(96,24) -> 96->32 Id) -> r1 (16x16x32)
        pointwise_conv1x1_nhwc::<24, 96>(s2, 32 * 32, &self.c6.pw1.w, &self.c6.pw1.b, HardSwish, a);
        depthwise_conv5x5_nhwc::<96, 2, 1>(a, 32, 32, &self.c6.dw.w, &self.c6.dw.b, HardSwish, b);
        se_gate_nhwc::<96, 24>(
            b,
            16,
            16,
            &self.c6.se.fc1_w,
            &self.c6.se.fc1_b,
            &self.c6.se.fc2_w,
            &self.c6.se.fc2_b,
            c,
        );
        pointwise_conv1x1_nhwc::<96, 32>(c, 16 * 16, &self.c6.pw2.w, &self.c6.pw2.b, Identity, r1);

        // block1 (32->128->32, SE 32, res r1 -> r2)
        pointwise_conv1x1_nhwc::<32, 128>(
            r1,
            16 * 16,
            &self.b1.pw1.w,
            &self.b1.pw1.b,
            HardSwish,
            a,
        );
        depthwise_conv5x5_nhwc::<128, 1, 2>(a, 16, 16, &self.b1.dw.w, &self.b1.dw.b, HardSwish, b);
        se_gate_nhwc::<128, 32>(
            b,
            16,
            16,
            &self.b1.se.fc1_w,
            &self.b1.se.fc1_b,
            &self.b1.se.fc2_w,
            &self.b1.se.fc2_b,
            c,
        );
        pointwise_conv1x1_residual_nhwc::<128, 32>(
            c,
            16 * 16,
            &self.b1.pw2.w,
            &self.b1.pw2.b,
            r1,
            Identity,
            r2,
        );

        // block2 (32->128->32, SE 32, res r2 -> r1)
        pointwise_conv1x1_nhwc::<32, 128>(
            r2,
            16 * 16,
            &self.b2.pw1.w,
            &self.b2.pw1.b,
            HardSwish,
            a,
        );
        depthwise_conv5x5_nhwc::<128, 1, 2>(a, 16, 16, &self.b2.dw.w, &self.b2.dw.b, HardSwish, b);
        se_gate_nhwc::<128, 32>(
            b,
            16,
            16,
            &self.b2.se.fc1_w,
            &self.b2.se.fc1_b,
            &self.b2.se.fc2_w,
            &self.b2.se.fc2_b,
            c,
        );
        pointwise_conv1x1_residual_nhwc::<128, 32>(
            c,
            16 * 16,
            &self.b2.pw2.w,
            &self.b2.pw2.b,
            r2,
            Identity,
            r1,
        );

        // block3 (32->96->32, SE 24, res r1 -> r2)
        pointwise_conv1x1_nhwc::<32, 96>(r1, 16 * 16, &self.b3.pw1.w, &self.b3.pw1.b, HardSwish, a);
        depthwise_conv5x5_nhwc::<96, 1, 2>(a, 16, 16, &self.b3.dw.w, &self.b3.dw.b, HardSwish, b);
        se_gate_nhwc::<96, 24>(
            b,
            16,
            16,
            &self.b3.se.fc1_w,
            &self.b3.se.fc1_b,
            &self.b3.se.fc2_w,
            &self.b3.se.fc2_b,
            c,
        );
        pointwise_conv1x1_residual_nhwc::<96, 32>(
            c,
            16 * 16,
            &self.b3.pw2.w,
            &self.b3.pw2.b,
            r1,
            Identity,
            r2,
        );

        // block4 (32->96->32, SE 24, res r2 -> r1)
        pointwise_conv1x1_nhwc::<32, 96>(r2, 16 * 16, &self.b4.pw1.w, &self.b4.pw1.b, HardSwish, a);
        depthwise_conv5x5_nhwc::<96, 1, 2>(a, 16, 16, &self.b4.dw.w, &self.b4.dw.b, HardSwish, b);
        se_gate_nhwc::<96, 24>(
            b,
            16,
            16,
            &self.b4.se.fc1_w,
            &self.b4.se.fc1_b,
            &self.b4.se.fc2_w,
            &self.b4.se.fc2_b,
            c,
        );
        pointwise_conv1x1_residual_nhwc::<96, 32>(
            c,
            16 * 16,
            &self.b4.pw2.w,
            &self.b4.pw2.b,
            r2,
            Identity,
            r1,
        );

        // Bottleneck context gate: a = relu(conv7(r1)) (16x16x128), gate = sigmoid(conv8(mean(r1)))
        pointwise_conv1x1_nhwc::<32, 128>(r1, 16 * 16, &self.c7.w, &self.c7.b, ReLU, a);
        let mut mean32 = [0.0f32; 32];
        for px in 0..16 * 16 {
            let base = px * 32;
            for ch in 0..32 {
                mean32[ch] += r1[base + ch];
            }
        }
        for m in &mut mean32 {
            *m *= 1.0 / 256.0;
        }
        let mut gate128 = [0.0f32; 128];
        for oc in 0..128 {
            let mut acc = self.c8_b[oc];
            let row = &self.c8_w[oc * 32..(oc + 1) * 32];
            for ic in 0..32 {
                acc += mean32[ic] * row[ic];
            }
            gate128[oc] = Sigmoid.scalar(acc);
        }
        for px in 0..16 * 16 {
            let base = px * 128;
            for ch in 0..128 {
                a[base + ch] *= gate128[ch];
            }
        }

        // final_block1: 16x16x128 -> up2x -> 32x32x128 (b) -> conv1(128->24) (c)
        //               -> guided SE with s2 -> (a) -> conv4(24->24 ReLU) (b) -> dw3+res (c)
        bilinear_upsample2x_half_pixel_nhwc::<128>(a, 16, 16, b);
        pointwise_conv1x1_nhwc::<128, 24>(
            b,
            32 * 32,
            &self.fb1.conv1.w,
            &self.fb1.conv1.b,
            Identity,
            c,
        );
        se_gate_guided_add_nhwc::<24, 24>(
            c,
            s2,
            32,
            32,
            &self.fb1.se.fc1_w,
            &self.fb1.se.fc1_b,
            &self.fb1.se.fc2_w,
            &self.fb1.se.fc2_b,
            a,
        );
        pointwise_conv1x1_nhwc::<24, 24>(a, 32 * 32, &self.fb1.conv4.w, &self.fb1.conv4.b, ReLU, b);
        depthwise_conv3x3_s1_residual_nhwc::<24>(
            b,
            32,
            32,
            &self.fb1.conv5.w,
            &self.fb1.conv5.b,
            ReLU,
            c,
        );

        // final_block2: 32x32x24 (c) -> up2x -> 64x64x24 (b) -> conv1(24->16) (a)
        //               -> guided SE with s1 -> (c) -> conv4(16->16 ReLU) (b) -> dw3+res (a)
        bilinear_upsample2x_half_pixel_nhwc::<24>(c, 32, 32, b);
        pointwise_conv1x1_nhwc::<24, 16>(
            b,
            64 * 64,
            &self.fb2.conv1.w,
            &self.fb2.conv1.b,
            Identity,
            a,
        );
        se_gate_guided_add_nhwc::<16, 16>(
            a,
            s1,
            64,
            64,
            &self.fb2.se.fc1_w,
            &self.fb2.se.fc1_b,
            &self.fb2.se.fc2_w,
            &self.fb2.se.fc2_b,
            c,
        );
        pointwise_conv1x1_nhwc::<16, 16>(c, 64 * 64, &self.fb2.conv4.w, &self.fb2.conv4.b, ReLU, b);
        depthwise_conv3x3_s1_residual_nhwc::<16>(
            b,
            64,
            64,
            &self.fb2.conv5.w,
            &self.fb2.conv5.b,
            ReLU,
            a,
        );

        // final_block3: 64x64x16 (a) -> up2x -> 128x128x16 (b) -> conv1(16->16) (c)
        //               -> guided SE with s0 -> (a) -> conv4(16->16 ReLU) (b) -> dw3+res (c)
        bilinear_upsample2x_half_pixel_nhwc::<16>(a, 64, 64, b);
        pointwise_conv1x1_nhwc::<16, 16>(
            b,
            128 * 128,
            &self.fb3.conv1.w,
            &self.fb3.conv1.b,
            Identity,
            c,
        );
        se_gate_guided_add_nhwc::<16, 16>(
            c,
            s0,
            128,
            128,
            &self.fb3.se.fc1_w,
            &self.fb3.se.fc1_b,
            &self.fb3.se.fc2_w,
            &self.fb3.se.fc2_b,
            a,
        );
        pointwise_conv1x1_nhwc::<16, 16>(
            a,
            128 * 128,
            &self.fb3.conv4.w,
            &self.fb3.conv4.b,
            ReLU,
            b,
        );
        depthwise_conv3x3_s1_residual_nhwc::<16>(
            b,
            128,
            128,
            &self.fb3.conv5.w,
            &self.fb3.conv5.b,
            ReLU,
            c,
        );

        // Final ConvTranspose 16->1, 2x2 stride 2 + Sigmoid -> 256x256
        conv_transpose2x2_s2_nhwc::<16, 1>(
            c,
            128,
            128,
            &self.up_w,
            &self.up_b,
            Sigmoid,
            out_256x256,
        );
    }
}

/// Pure-Rust, zero-`tract` MediaPipe Selfie Segmentation person matte detector
/// backed by [`SelfieSegModel`].
pub struct SelfieSegMicro {
    model: SelfieSegModel,
    ws: SelfieSegWorkspace,
    nhwc_buf: Vec<f32>,
}

impl SelfieSegMicro {
    /// Load the embedded SelfieSeg model and allocate reusable workspaces.
    pub fn new() -> Result<Self, At<MicroError>> {
        Ok(Self {
            model: SelfieSegModel::new()?,
            ws: SelfieSegWorkspace::new(),
            nhwc_buf: vec![0.0; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE * 3],
        })
    }

    /// Reusable scratch and preprocessing buffer footprint in bytes.
    #[must_use]
    pub fn workspace_bytes(&self) -> usize {
        self.ws.byte_footprint() + self.nhwc_buf.len() * 4
    }

    /// Run directly on a caller-prepared `256×256×3` NHWC RGB `[0, 1]` buffer
    /// (for example the downsampled buffer already prepared for `W24MicroModel`),
    /// writing the `256×256` alpha matte in `[0, 1]` into `out_256x256`.
    pub fn forward_from_nhwc_256_into(&mut self, nhwc_256: &[f32], out_256x256: &mut [f32]) {
        self.model.forward_nhwc(nhwc_256, &mut self.ws, out_256x256);
    }
}

impl SaliencyDetector for SelfieSegMicro {
    fn saliency_map(&mut self, image: &ImageRef<'_>) -> SaliencyMap {
        preprocess_image_256x256_nhwc(image, &mut self.nhwc_buf);
        let mut data = vec![0.0f32; SELFIE_SEG_SIZE * SELFIE_SEG_SIZE];
        self.model
            .forward_nhwc(&self.nhwc_buf, &mut self.ws, &mut data);
        SaliencyMap {
            data,
            width: SELFIE_SEG_SIZE as u32,
            height: SELFIE_SEG_SIZE as u32,
        }
    }
}
